//! ONNX external initializers share files. Decode bounded ranges into final
//! weight buffers without keeping a second, file-sized byte allocation alive.
use super::*;
use std::{
    collections::hash_map::Entry,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Component, Path},
};

#[derive(Default)]
pub(super) struct Files {
    opened: HashMap<String, File>,
}

// The file offset can be unaligned. Read directly into aligned storage
// for the final FP32 or INT64 tensor and handle ONNX byte order in place.
fn values<T: bytemuck::Pod>(mut source: impl Read, len: usize) -> Result<Vec<T>> {
    let mut dst = bytemuck::allocation::try_zeroed_vec(len)
        .map_err(|_| anyhow::anyhow!("could not allocate external initializer"))?;
    let bytes = bytemuck::cast_slice_mut(&mut dst);
    source.read_exact(bytes)?;
    #[cfg(target_endian = "big")]
    for x in bytes.chunks_exact_mut(size_of::<T>()) {
        x.reverse();
    }
    Ok(dst)
}

/// Only the rows addressed by a direct input Gather are needed on the device.
/// Keep the table in host storage, separate from activation and weight slots.
pub(super) struct Table {
    pub(super) rows: usize,
    pub(super) width: usize,
    #[cfg(windows)]
    view: memmap2::Mmap,
    #[cfg(windows)]
    _lock: File,
    #[cfg(not(windows))]
    values: Vec<f32>,
}

impl Table {
    fn new(file: &mut File, start: u64, rows: usize, width: usize) -> Result<Self> {
        #[cfg(windows)]
        {
            // SAFETY: this is a regular file opened with FILE_SHARE_READ only.
            // Retaining its handle denies writers and truncation for the entire
            // lifetime of the mapping. The range was checked before mapping.
            let view = unsafe {
                memmap2::MmapOptions::new()
                    .offset(start)
                    .len(rows * width * 4)
                    .map(&*file)?
            };
            Ok(Self {
                rows,
                width,
                view,
                _lock: file.try_clone()?,
            })
        }
        #[cfg(not(windows))]
        {
            file.seek(SeekFrom::Start(start))?;
            let values = values(file, rows * width)?;
            Ok(Self {
                rows,
                width,
                values,
            })
        }
    }

    pub(super) fn copy(&self, index: usize, dst: &mut [f32]) {
        let start = index * self.width;
        #[cfg(windows)]
        for (out, &bits) in dst
            .iter_mut()
            .zip(self.view[start * 4..][..self.width * 4].as_chunks::<4>().0)
        {
            *out = f32::from_le_bytes(bits);
        }
        #[cfg(not(windows))]
        dst.copy_from_slice(&self.values[start..][..self.width]);
    }
}

impl Files {
    pub(super) fn resolve(
        &mut self,
        t: &mut Tensor,
        directory: Option<&Path>,
        lookup: bool,
    ) -> Result<Option<Table>> {
        if t.location == 0 && t.external.is_empty() {
            return Ok(None);
        }
        ensure!(
            t.location == 1
                && t.raw.is_empty()
                && t.floats.is_empty()
                && t.ints.is_empty()
                && t.int32_data.is_empty(),
            "expected one source for external tensor data"
        );
        let directory = directory.context("external weights require commit_from_file")?;
        let mut attrs = HashMap::new();
        for entry in &t.external {
            ensure!(
                attrs
                    .insert(entry.key.as_str(), entry.value.as_str())
                    .is_none(),
                "duplicate external data field"
            );
        }
        let name = *attrs
            .get("location")
            .context("missing external weight filename")?;
        let path = Path::new(name);
        ensure!(
            !name.is_empty()
                && path
                    .components()
                    .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "expected an external file relative to the model directory"
        );
        let start = attrs.get("offset").unwrap_or(&"0").parse::<u64>()?;
        let len = size(&dims(&t.dims)?)?;
        let bytes = len as u64
            * match t.dtype {
                1 => 4,
                7 => 8,
                9 => 1,
                other => bail!("unsupported external tensor type {other}"),
            };
        let file = match self.opened.entry(name.to_string()) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let root = directory.canonicalize()?;
                let full = root.join(path).canonicalize()?;
                ensure!(
                    full.starts_with(root) && full.is_file(),
                    "external weight file outside model directory"
                );
                let mut options = File::options();
                options.read(true);
                #[cfg(windows)]
                {
                    use std::os::windows::fs::OpenOptionsExt;
                    options.share_mode(1); // FILE_SHARE_READ
                }
                e.insert(options.open(full)?)
            }
        };
        let end = file.metadata()?.len();
        let length = match attrs.get("length") {
            Some(n) => n.parse::<u64>()?,
            None => end.saturating_sub(start),
        };
        ensure!(
            bytes == length && start.checked_add(bytes).is_some_and(|n| n <= end),
            "invalid external weight range"
        );
        if lookup {
            return Ok(Some(Table::new(
                file,
                start,
                t.dims[0] as usize,
                t.dims[1] as usize,
            )?));
        }
        file.seek(SeekFrom::Start(start))?;
        match t.dtype {
            1 => t.floats = values(file, len)?,
            7 => t.ints = values(file, len)?,
            9 => t.raw = values::<u8>(file, len)?.into(),
            _ => unreachable!(),
        }
        Ok(None)
    }
}

#[test]
fn external_words_preserve_bits_and_reject_short_or_oversized_reads() {
    let bits = [0x80000000_u32, 0x7fc01234, 1];
    let bytes: Vec<_> = bits.into_iter().flat_map(u32::to_le_bytes).collect();
    let data: Vec<f32> = values(bytes.as_slice(), bits.len()).unwrap();
    assert!(data.into_iter().map(f32::to_bits).eq(bits));
    assert_eq!(
        values::<i64>(&i64::MIN.to_le_bytes()[..], 1).unwrap(),
        [i64::MIN]
    );
    assert!(values::<i64>(bytes.as_slice(), 2).is_err());
    assert!(values::<f32>(bytes.as_slice(), usize::MAX).is_err());
}
