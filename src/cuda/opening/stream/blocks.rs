//! Stream a raw matrix if its layout rules out panel packing.
use super::{Initializer, WHOLE, Weight};
use prost::{
    DecodeError, Message,
    bytes::{Buf, BufMut},
    encoding::{DecodeContext, WireType},
};
use std::{
    collections::HashSet,
    sync::{Arc, OnceLock, mpsc},
};

const BLOCK: usize = 1024 * 1024;

// Require metadata before the raw field. Retry the ordinary decoder
// if a later field could change its interpretation.
pub(super) struct BlockReader<'a> {
    pub(super) prior: &'a [Initializer],
    pub(super) weight: &'a mut Initializer,
    pub(super) names: &'a mut HashSet<String>,
    pub(super) send: &'a mpsc::SyncSender<Weight>,
    pub(super) retry: &'a mut bool,
}

impl BlockReader<'_> {
    fn upload(&mut self, data: &mut impl Buf, len: usize) -> Option<Arc<OnceLock<usize>>> {
        let slot = Arc::new(OnceLock::new());
        // Hide driver startup behind at most 192 MiB of file decoding.
        // Subsequent projections need only one queued block. Leave two
        // sends outside the queue so a disconnected worker is noticed.
        let first = !self.prior.iter().any(|w| w.cuda_slot.is_some());
        let depth = if first {
            48.min(len.div_ceil(BLOCK).saturating_sub(2))
        } else {
            1
        };
        let (send, chunks) = mpsc::sync_channel(depth);
        let (recycle, free) = mpsc::sync_channel(3);
        self.send
            .send(Weight::Blocks {
                slot: slot.clone(),
                len,
                chunks,
                recycle,
            })
            .ok()?;
        while data.has_remaining() {
            let mut block = free.try_recv().unwrap_or_default();
            let words = (data.remaining() / 4).min(BLOCK);
            block.clear();
            block.reserve_exact(words);
            Initializer::read_words(&mut (&mut *data).take(words * 4), &mut block);
            send.send(block).ok()?;
        }
        Some(slot)
    }
}

impl Message for BlockReader<'_> {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if self.weight.cuda_slot.is_some() {
            *self.retry = true;
        }
        if !cfg!(target_endian = "little")
            || *self.retry
            || tag != 9
            || wire != WireType::LengthDelimited
            || !self.names.contains(self.weight.name())
        {
            return self.weight.merge_field(tag, wire, buf, ctx);
        }
        let eligible = self.weight.replace_raw_matrix().and_then(|(k, n)| {
            let len = k.checked_mul(n)?;
            (len > WHOLE
                && len <= crate::backend::MAX_ELEMENTS
                && (!k.is_multiple_of(128) || !n.is_multiple_of(32)))
            .then_some(len)
        });
        let Some(len) = eligible else {
            return self.weight.merge_field(tag, wire, buf, ctx);
        };
        let bytes = prost::decode_length_delimiter(&mut *buf)?;
        if bytes > buf.remaining() {
            #[allow(deprecated)]
            return Err(DecodeError::new("truncated matrix"));
        }
        self.weight.raw_span = Some((buf.remaining(), bytes));
        let mut data = buf.take(bytes);
        if bytes == len * 4
            && let Some(slot) = self.upload(&mut data, len)
        {
            self.names.remove(self.weight.name());
            self.weight.cuda_slot = Some(slot);
        } else {
            *self.retry = true;
            data.advance(data.remaining());
        }
        Ok(())
    }
    fn encode_raw(&self, buf: &mut impl BufMut) {
        self.weight.encode_raw(buf)
    }
    fn encoded_len(&self) -> usize {
        self.weight.encoded_len()
    }
    fn clear(&mut self) {
        self.weight.clear()
    }
}
