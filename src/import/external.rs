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
    scratch: Vec<u8>,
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
            let mut values = Vec::with_capacity(rows * width);
            let mut buffer = vec![0u8; 1 << 20];
            while values.len() < rows * width {
                let n = ((rows * width - values.len()) * 4).min(buffer.len());
                file.read_exact(&mut buffer[..n])?;
                values.extend(
                    buffer[..n]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes),
                );
            }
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
            t.location == 1 && t.raw.is_empty() && t.floats.is_empty() && t.ints.is_empty(),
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
        let mut remaining = usize::try_from(bytes)?;
        if t.dtype == 1 {
            t.floats.try_reserve_exact(len)?
        } else {
            t.ints.try_reserve_exact(len)?
        }
        if self.scratch.is_empty() {
            self.scratch.resize(1 << 20, 0);
        }
        while remaining > 0 {
            let count = remaining.min(self.scratch.len());
            let buf = &mut self.scratch[..count];
            file.read_exact(buf)?;
            if t.dtype == 1 {
                t.floats.extend(
                    buf.as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes),
                );
            } else {
                t.ints.extend(
                    buf.as_chunks::<8>()
                        .0
                        .iter()
                        .copied()
                        .map(i64::from_le_bytes),
                );
            }
            remaining -= count;
        }
        Ok(None)
    }
}
