//! Drop consumed file blocks while Prost decodes the graph. Holding a
//! single Bytes for the whole file pins it until the last weight is converted.
use crate::Result;
use prost::bytes::Buf;
use std::{
    collections::VecDeque,
    fs::File,
    io::{Read, Seek},
};

pub(super) struct Blocks {
    data: VecDeque<Vec<u8>>,
    offset: usize,
    remaining: usize,
}

impl Blocks {
    pub(super) fn read(file: &mut File) -> Result<Self> {
        file.rewind()?;
        let remaining = usize::try_from(file.metadata()?.len())?;
        let mut data = VecDeque::new();
        const BLOCK: usize = 1024 * 1024;
        for start in (0..remaining).step_by(BLOCK) {
            let mut chunk = vec![0; BLOCK.min(remaining - start)];
            file.read_exact(&mut chunk)?;
            data.push_back(chunk);
        }
        Ok(Self {
            data,
            offset: 0,
            remaining,
        })
    }
}

impl Buf for Blocks {
    fn remaining(&self) -> usize {
        self.remaining
    }

    fn chunk(&self) -> &[u8] {
        self.data.front().map_or(&[], |v| &v[self.offset..])
    }

    fn advance(&mut self, mut n: usize) {
        assert!(n <= self.remaining);
        self.remaining -= n;
        while n > 0 {
            let count = self.chunk().len().min(n);
            self.offset += count;
            n -= count;
            if self.chunk().is_empty() {
                self.data.pop_front();
                self.offset = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_decoded_blocks() {
        let mut data = Blocks {
            data: VecDeque::from([vec![1, 2], vec![3, 4], vec![5, 6]]),
            offset: 0,
            remaining: 6,
        };
        assert_eq!(data.get_u8(), 1);
        assert_eq!(&data.copy_to_bytes(4)[..], &[2, 3, 4, 5]);
        assert_eq!(data.data.len(), 1);
        assert_eq!(data.get_u8(), 6);
        assert_eq!(data.remaining(), 0);
        assert!(data.data.is_empty());
    }
}
