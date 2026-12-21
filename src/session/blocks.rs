//! Keep a bounded window of the ONNX file in memory. Prost copies each
//! initializer directly from these blocks into its own storage.
use crate::Result;
use prost::{Message, bytes::Buf};
use std::{
    fs::File,
    io::{self, Read, Seek},
    sync::mpsc::sync_channel,
    thread,
};

const BLOCK: usize = 1024 * 1024;

pub(super) fn decode<M: Message + Default>(file: &mut File) -> Result<M> {
    // Specializing a fixed-batch export may require a second pass.
    file.rewind()?;
    stream(&*file, usize::try_from(file.metadata()?.len())?)
}

// Copying the file reference lets us retry synchronously when the platform
// cannot start a reader thread. Only one reader ever touches the file.
fn stream<M: Message + Default>(mut reader: impl Read + Copy + Send, size: usize) -> Result<M> {
    let sequential = || {
        let mut input = reader;
        parse(size, |block, n| {
            block.resize(n, 0);
            input.read_exact(block)
        })
    };
    if size < 4 * BLOCK {
        return sequential();
    }

    thread::scope(|scope| {
        let (send, ready) = sync_channel(2);
        let (recycle, free) = sync_channel::<Vec<u8>>(3);
        let Ok(worker) = thread::Builder::new().spawn_scoped(scope, move || -> io::Result<()> {
            for start in (0..size).step_by(BLOCK) {
                let mut block = free.try_recv().unwrap_or_default();
                block.resize(BLOCK.min(size - start), 0);
                reader.read_exact(&mut block)?;
                if send.send(block).is_err() {
                    break;
                }
            }
            Ok(())
        }) else {
            return sequential();
        };

        // Move the receiver into parse. A malformed message can finish
        // early, so the sender must be unblocked before we join it.
        let result = parse(size, move |block, _| {
            if !block.is_empty() {
                let _ = recycle.try_send(std::mem::take(block));
            }
            *block = ready.recv().map_err(|_| io::ErrorKind::UnexpectedEof)?;
            Ok(())
        });
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("model reader stopped"))??;
        result
    })
}

struct Blocks<F> {
    next: F,
    data: Vec<u8>,
    at: usize,
    remaining: usize,
    failure: Option<io::Error>,
}

fn parse<M: Message + Default>(
    size: usize,
    next: impl FnMut(&mut Vec<u8>, usize) -> io::Result<()>,
) -> Result<M> {
    let mut source = Blocks {
        next,
        data: Vec::new(),
        at: 0,
        remaining: size,
        failure: None,
    };
    source.fill();
    let result = M::decode(&mut source);
    if let Some(error) = source.failure {
        return Err(error.into());
    }
    Ok(result?)
}

impl<F: FnMut(&mut Vec<u8>, usize) -> io::Result<()>> Blocks<F> {
    fn fill(&mut self) {
        if self.remaining == 0 {
            return;
        }
        let n = self.remaining.min(BLOCK);
        if self.failure.is_none()
            && let Err(error) = (self.next)(&mut self.data, n)
        {
            self.failure = Some(error);
        }
        // Buf cannot signal a read failure or withdraw bytes promised
        // halfway through a fixed-width field. Keep that contract even
        // on a short read. parse always discards the result on failure.
        if self.failure.is_some() {
            self.data.resize(n, 0);
            self.data.fill(0);
        }
        debug_assert_eq!(self.data.len(), n);
        self.at = 0;
    }
}

impl<F: FnMut(&mut Vec<u8>, usize) -> io::Result<()>> Buf for Blocks<F> {
    fn remaining(&self) -> usize {
        self.remaining
    }

    fn chunk(&self) -> &[u8] {
        &self.data[self.at..]
    }

    fn advance(&mut self, mut n: usize) {
        assert!(n <= self.remaining);
        while n > 0 {
            let count = self.chunk().len().min(n);
            self.at += count;
            self.remaining -= count;
            n -= count;
            if self.at == self.data.len() {
                self.fill();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(PartialEq, Message)]
    struct Fields {
        #[prost(bytes = "vec", tag = "1")]
        data: Vec<u8>,
        #[prost(fixed64, tag = "2")]
        end: u64,
    }

    #[test]
    fn decode_across_file_blocks_and_propagate_short_reads() {
        for blocks in [1, 6] {
            // The final fixed64 spans a block boundary on both paths.
            let expected = Fields {
                data: vec![37; blocks * BLOCK - 8],
                end: 0x1234_5678_aabb_ccdd,
            };
            let bytes = expected.encode_to_vec();
            let n = bytes.len();
            assert!(blocks * BLOCK < n && n < blocks * BLOCK + 8);
            let actual: Fields = stream(bytes.as_slice(), n).unwrap();
            assert_eq!(actual, expected);
            let err = stream::<Fields>(&bytes[..n - 1], n).unwrap_err();
            assert_eq!(
                err.downcast_ref::<io::Error>().unwrap().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn malformed_first_tag_stops_a_reader_with_queued_blocks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Clone, Copy)]
        struct Zeros<'a>(&'a AtomicUsize);
        impl Read for Zeros<'_> {
            fn read(&mut self, data: &mut [u8]) -> io::Result<usize> {
                self.0.fetch_add(1, Ordering::Relaxed);
                data.fill(0);
                Ok(data.len())
            }
        }

        let reads = AtomicUsize::new(0);
        let error = stream::<Fields>(Zeros(&reads), 8 * BLOCK).unwrap_err();
        assert!(error.is::<prost::DecodeError>());
        // One consumed, at most two queued and one in progress.
        assert!((1..=4).contains(&reads.load(Ordering::Relaxed)));
    }

    #[test]
    fn a_second_decode_rewinds_the_same_file() -> Result<()> {
        use std::{fs, io::Write};
        let path = std::env::temp_dir().join(format!("steelix-blocks-{}", std::process::id()));
        let mut file = File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let expected = Fields {
            data: vec![31; 4 * BLOCK],
            end: 12,
        };
        file.write_all(&expected.encode_to_vec())?;
        let first = decode::<Fields>(&mut file);
        let second = decode::<Fields>(&mut file);
        drop(file);
        fs::remove_file(path)?;
        assert_eq!(first?, expected);
        assert_eq!(second?, expected);
        Ok(())
    }
}
