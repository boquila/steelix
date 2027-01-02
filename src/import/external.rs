//! ONNX external initializers share files. Decode bounded ranges into final
//! weight buffers without keeping a second, file-sized byte allocation alive.
use super::*;
use std::{
    fs::File,
    io::Read,
    path::{Component, Path},
    time::SystemTime,
};

// Some constants are read again after compilation. Check each open handle
// once at the end so a concurrent edit cannot silently mix two versions.
pub(crate) struct SourceFile {
    pub file: File,
    len: u64,
    modified: Option<SystemTime>,
}

impl SourceFile {
    pub fn new(file: File) -> Result<Self> {
        let meta = file.metadata()?;
        Ok(Self {
            file,
            len: meta.len(),
            modified: meta.modified().ok(),
        })
    }

    pub fn verify(&self) -> Result<()> {
        let meta = self.file.metadata()?;
        ensure!(
            meta.len() == self.len && meta.modified().ok() == self.modified,
            "model or external weights changed during loading"
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Weights<'a> {
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    Directory(&'a Path),
    Memory(&'a [(&'a str, &'a [u8])]),
}

pub(super) enum Files<'a> {
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    Directory(&'a Path, HashMap<String, SourceFile>),
    Memory(HashMap<&'a Path, &'a [u8]>),
}

fn relative(name: &str) -> Result<&Path> {
    let path = Path::new(name);
    ensure!(
        !name.is_empty()
            && path
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
        "expected an external file relative to the model directory"
    );
    Ok(path)
}

fn key(name: &str) -> Result<&Path> {
    let path = relative(name)?;
    // In-memory keys use forward slashes on every platform.
    ensure!(
        !name.contains(['\\', ':', '\0']) && !name.ends_with('/') && path.file_name().is_some(),
        "expected a relative external weight filename"
    );
    Ok(path.strip_prefix(".").unwrap_or(path))
}

impl<'a> Files<'a> {
    pub(super) fn new(weights: Option<Weights<'a>>) -> Result<Self> {
        let files = match weights {
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            Some(Weights::Directory(path)) => return Ok(Self::Directory(path, HashMap::new())),
            Some(Weights::Memory(files)) => files,
            None => &[],
        };
        let mut opened = HashMap::new();
        for &(name, bytes) in files {
            ensure!(
                opened.insert(key(name)?, bytes).is_none(),
                "duplicate external weight file {name}"
            );
        }
        Ok(Self::Memory(opened))
    }

    fn open(&mut self, name: &str) -> Result<(Reader<'_>, u64)> {
        match self {
            Self::Memory(files) => {
                let bytes = files.get(key(name)?).with_context(|| format!(
                    "missing external weight file {name}, use commit_from_file or commit_from_memory_with_weights"
                ))?;
                Ok((Reader::Memory(bytes), bytes.len() as u64))
            }
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            Self::Directory(directory, opened) => {
                use std::collections::hash_map::Entry;
                let path = relative(name)?;
                let file = match opened.entry(name.to_string()) {
                    Entry::Occupied(e) => e.into_mut(),
                    Entry::Vacant(e) => {
                        let root = directory.canonicalize()?;
                        let full = root.join(path).canonicalize()?;
                        ensure!(
                            full.starts_with(root) && full.is_file(),
                            "external weight file outside model directory"
                        );
                        let mut options = std::fs::File::options();
                        options.read(true);
                        #[cfg(windows)]
                        {
                            use std::os::windows::fs::OpenOptionsExt;
                            options.share_mode(1); // FILE_SHARE_READ
                        }
                        e.insert(SourceFile::new(options.open(full)?)?)
                    }
                };
                Ok((Reader::File(&mut file.file), file.len))
            }
        }
    }

    pub(super) fn verify(&self) -> Result<()> {
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        if let Self::Directory(_, files) = self {
            for (name, source) in files {
                source.verify().with_context(|| name.clone())?;
            }
        }
        Ok(())
    }
}

enum Reader<'a> {
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    File(&'a mut std::fs::File),
    Memory(&'a [u8]),
}

impl Reader<'_> {
    // The full byte range is checked against this source in resolve.
    fn read<T: bytemuck::Pod>(self, start: u64, len: usize) -> Result<Vec<T>> {
        match self {
            Self::Memory(bytes) => values(&bytes[start as usize..], len),
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            Self::File(file) => {
                use std::io::{Seek, SeekFrom};
                file.seek(SeekFrom::Start(start))?;
                values(file, len)
            }
        }
    }
}

// The file offset can be unaligned. Read directly into aligned storage
// for the final FP32 or INT64 tensor and handle ONNX byte order in place.
pub(crate) fn values<T: bytemuck::Pod>(mut source: impl Read, len: usize) -> Result<Vec<T>> {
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
#[derive(Debug)]
pub(crate) struct Table {
    pub(super) rows: usize,
    pub(super) width: usize,
    storage: Storage,
}

#[derive(Debug)]
enum Storage {
    #[cfg(windows)]
    Mapped {
        view: memmap2::Mmap,
        _lock: std::fs::File,
    },
    Floats(Vec<f32>),
    Bytes {
        values: prost::bytes::Bytes,
        signed: bool,
    },
}

impl Table {
    pub(super) fn bytes(t: Tensor) -> Result<Self> {
        let shape = dims(&t.dims)?;
        let &[rows, width] = shape.as_slice() else {
            bail!("expected a byte table")
        };
        let signed = t.dtype == 3;
        let values = quant::bytes(t, size(&shape)?)?;
        Ok(Self {
            rows,
            width,
            storage: Storage::Bytes { values, signed },
        })
    }

    pub(super) fn as_bytes(&self) -> Option<(&[u8], bool)> {
        match &self.storage {
            Storage::Bytes { values, signed } => Some((values, *signed)),
            _ => None,
        }
    }

    fn new(source: Reader<'_>, start: u64, rows: usize, width: usize) -> Result<Self> {
        #[cfg(windows)]
        if let Reader::File(file) = source {
            // SAFETY: this is a regular file opened with FILE_SHARE_READ only.
            // Retaining its handle denies writers and truncation for the entire
            // lifetime of the mapping. The range was checked before mapping.
            let view = unsafe {
                memmap2::MmapOptions::new()
                    .offset(start)
                    .len(rows * width * 4)
                    .map(&*file)?
            };
            return Ok(Self {
                rows,
                width,
                storage: Storage::Mapped {
                    view,
                    _lock: file.try_clone()?,
                },
            });
        }
        Ok(Self {
            rows,
            width,
            storage: Storage::Floats(source.read(start, rows * width)?),
        })
    }

    pub(super) fn copy(&self, index: usize, dst: &mut [f32]) {
        let start = index * self.width;
        match &self.storage {
            #[cfg(windows)]
            Storage::Mapped { view, .. } => {
                for (out, &bits) in dst
                    .iter_mut()
                    .zip(view[start * 4..][..self.width * 4].as_chunks::<4>().0)
                {
                    *out = f32::from_le_bytes(bits);
                }
            }
            Storage::Floats(values) => dst.copy_from_slice(&values[start..][..self.width]),
            Storage::Bytes { values, signed } => {
                for (out, &v) in dst.iter_mut().zip(&values[start..][..self.width]) {
                    *out = if *signed {
                        f32::from(v as i8)
                    } else {
                        f32::from(v)
                    };
                }
            }
        }
    }
}

impl Files<'_> {
    pub(super) fn resolve(&mut self, t: &mut Tensor, lookup: bool) -> Result<Option<Table>> {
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
        let start = attrs.get("offset").unwrap_or(&"0").parse::<u64>()?;
        let len = size(&dims(&t.dims)?)?;
        let bytes = len as u64
            * match t.dtype {
                1 | 6 => 4,
                7 => 8,
                2 | 3 | 9 => 1,
                other => bail!("unsupported external tensor type {other}"),
            };
        let (file, end) = self
            .open(name)
            .with_context(|| format!("opening external weights {name}"))?;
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
        match t.dtype {
            1 => t.floats = file.read(start, len)?,
            6 => t.int32_data = file.read(start, len)?,
            7 => t.ints = file.read(start, len)?,
            2 | 3 | 9 => t.raw = file.read::<u8>(start, len)?.into(),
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

#[cfg(unix)]
#[test]
fn external_file_changed_during_compilation_is_rejected() -> Result<()> {
    let dir = std::env::temp_dir();
    let name = format!("steelix-weight-{}-resize", std::process::id());
    let path = dir.join(&name);
    let writer = File::create_new(&path)?;
    writer.set_len(4)?;
    let mut files = Files::new(Some(Weights::Directory(&dir)))?;
    files.open(&name)?;
    files.verify()?;
    writer.set_len(8)?;
    std::fs::remove_file(path)?;
    assert!(files.verify().is_err());
    Ok(())
}
