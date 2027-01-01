//! Overlap immutable FP32 uploads with file decoding. Large projections
//! cross the queue in bounded chunks. No source ranges are reopened.
use super::super::Resident;
use super::{Backend, Opening, graph_context};
use crate::{
    Result,
    cuda::{matrix, synchronized},
    import::graph_readers,
    onnx::{Graph, Initializer, Model},
};
use prost::{
    DecodeError, Message,
    bytes::{Buf, BufMut},
    encoding::{DecodeContext, WireType, message},
};
use std::{
    collections::HashSet,
    sync::{Arc, OnceLock, mpsc},
    thread,
};

// A host fold may require the matrix after input specialization. Preserve
// all unrelated import errors without rereading the file.
#[derive(Debug)]
pub(crate) struct NeedsHostWeights;

impl std::fmt::Display for NeedsHostWeights {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str("projection requires host weights")
    }
}

impl std::error::Error for NeedsHostWeights {}

mod blocks;

// Matrix and block lengths count f32 words, not bytes.
const WHOLE: usize = 4 * 1024 * 1024;

enum Weight {
    Matrix(Arc<OnceLock<usize>>, Vec<f32>, usize),
    Blocks {
        slot: Arc<OnceLock<usize>>,
        len: usize,
        chunks: mpsc::Receiver<Vec<f32>>,
        recycle: mpsc::SyncSender<Vec<f32>>,
    },
}

// A shared trailer leaves two words per 64-column tile available to
// the optional error guard. The original host vector drops after upload.
fn compact(data: &mut Vec<f32>, n: usize) -> bool {
    if n == 0
        || data.len() < 32
        || !n.is_multiple_of(32)
        || !(data.len() / n).is_multiple_of(128)
        || !matrix::packable_bf16(&data[..32])
        || !matrix::packable_bf16(&data[32..])
    {
        return false;
    }
    matrix::pack_rows(data, n);
    data.resize(data.len() + n / 32, 0.);
    true
}

// Only direct, exclusive matrix operands. Whether a host fold needs
// the matrix depends on the specialized plan and is checked at import.
fn projections(g: &Graph) -> HashSet<String> {
    let (uses, _) = graph_readers(g);
    let mut names = HashSet::new();
    for node in &g.nodes {
        if node.op == "MatMul"
            && let [_, rhs] = node.input.as_slice()
            && uses.get(rhs) == Some(&1)
        {
            names.insert(rhs.clone());
        }
    }
    for v in &g.inputs {
        names.remove(&v.name);
    }
    for name in g.nodes.iter().flat_map(|node| &node.output) {
        names.remove(name);
    }
    let mut seen = HashSet::new();
    for t in &g.initializers {
        if !seen.insert(t.name()) {
            names.remove(t.name());
        }
    }
    names
}

// Some exporters write inputs, outputs or even nodes after the weights.
// Check the completed graph again before any resident weight enters a plan.
fn compatible(model: &Model) -> bool {
    let Some(g) = &model.graph else { return true };
    if !g.initializers.iter().any(|w| w.cuda_slot.is_some()) {
        return true;
    }
    let names = projections(g);
    !crate::dynamic::required(model)
        && g.initializers
            .iter()
            .all(|w| w.cuda_slot.is_none() || names.contains(w.name()))
}

struct Watch<'a> {
    graph: &'a mut Graph,
    send: &'a mpsc::SyncSender<Weight>,
    names: Option<HashSet<String>>,
    retry: &'a mut bool,
}

impl Message for Watch<'_> {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if tag != 5 || *self.retry {
            return self.graph.merge_field(tag, wire, buf, ctx);
        }
        let names = self.names.get_or_insert_with(|| projections(self.graph));
        let mut weight = Initializer::default();
        message::merge(
            wire,
            &mut blocks::BlockReader {
                prior: &self.graph.initializers,
                weight: &mut weight,
                names,
                send: self.send,
                retry: self.retry,
            },
            buf,
            ctx,
        )?;
        if weight.cuda_slot.is_none()
            && !*self.retry
            && names.remove(weight.name())
            && let Some((source, n)) = weight.inline_matrix()
            && (256 * 1024..=WHOLE).contains(&source.len())
            && (!matrix::packable_bf16(&source[..32])
                || (n.is_multiple_of(32) && (source.len() / n).is_multiple_of(128)))
        {
            // Complete matrices can be checked for lossless packing on the worker.
            let slot = Arc::new(OnceLock::new());
            match self
                .send
                .send(Weight::Matrix(slot.clone(), std::mem::take(source), n))
            {
                Ok(()) => weight.cuda_slot = Some(slot),
                Err(mpsc::SendError(Weight::Matrix(_, data, _))) => *source = data,
                Err(_) => unreachable!(),
            }
        }
        self.graph.initializers.push(weight);
        Ok(())
    }
    fn encode_raw(&self, buf: &mut impl BufMut) {
        self.graph.encode_raw(buf);
    }
    fn encoded_len(&self) -> usize {
        self.graph.encoded_len()
    }
    fn clear(&mut self) {
        self.graph.clear();
        self.names = None;
    }
}

fn open(weights: mpsc::Receiver<Weight>) -> Result<Opening> {
    let (_caller, ctx) = graph_context()?;
    let mut pending = Vec::new();
    let mut weights = weights.into_iter().peekable();
    if weights.peek().is_some() {
        let tensor = ctx.compute_capability()? >= (8, 0);
        let stream = ctx.new_stream()?;
        for weight in weights {
            let resident = match weight {
                Weight::Matrix(slot, mut data, n) => {
                    let columns = if compact(&mut data, n) {
                        if !tensor {
                            return Err(NeedsHostWeights.into());
                        }
                        Some(n)
                    } else {
                        None
                    };
                    let data = synchronized(&stream, || Ok(stream.clone_htod(&data)?))?;
                    Resident {
                        slot,
                        data,
                        packed_columns: columns,
                    }
                }
                Weight::Blocks {
                    slot,
                    len,
                    chunks,
                    recycle,
                } => {
                    // SAFETY: the receiver writes contiguous blocks starting
                    // at zero. No read is possible before the length check.
                    let mut data = unsafe { stream.alloc::<f32>(len)? };
                    let mut start = 0;
                    for block in chunks {
                        let end = start + block.len();
                        // Drain the copy even on failure before releasing the source.
                        synchronized(&stream, || {
                            stream.memcpy_htod(&block, &mut data.slice_mut(start..end))?;
                            Ok(())
                        })?;
                        start = end;
                        let _ = recycle.try_send(block);
                    }
                    anyhow::ensure!(start == len, "incomplete CUDA upload");
                    Resident {
                        slot,
                        data,
                        packed_columns: None,
                    }
                }
            };
            pending.push(resident);
        }
    }
    Ok(Opening {
        job: Default::default(),
        warming: Default::default(),
        ready: std::cell::OnceCell::from(Ok(ctx)),
        fixed: Default::default(),
        pending: std::cell::RefCell::new(pending),
    })
}

pub(crate) struct StreamModel {
    retry: bool,
    model: Model,
    send: Option<mpsc::SyncSender<Weight>>,
    worker: Option<thread::JoinHandle<Result<Opening>>>,
}

impl Default for StreamModel {
    fn default() -> Self {
        // Queue at most eight complete 16 MiB matrices. Large raw
        // projections travel separately in bounded blocks.
        let (send, receive) = mpsc::sync_channel(8);
        let worker = thread::Builder::new()
            .name("steelix-cuda".into())
            .spawn(move || open(receive))
            .ok();
        Self {
            model: Model::default(),
            retry: false,
            send: Some(send),
            worker,
        }
    }
}

impl StreamModel {
    fn stop(&mut self) -> Option<Opening> {
        drop(self.send.take());
        self.worker.take()?.join().ok()?.ok()
    }

    pub(crate) fn finish(mut self) -> Option<(Model, Box<dyn Backend>)> {
        let ready = self.stop()?;
        if self.retry || !compatible(&self.model) {
            return None;
        }
        if !ready.pending.borrow().is_empty() {
            ready.preload();
        }
        Some((std::mem::take(&mut self.model), Box::new(ready)))
    }
}

impl Drop for StreamModel {
    fn drop(&mut self) {
        // Also close the queue before joining on malformed input or unwind.
        drop(self.stop());
    }
}

impl Message for StreamModel {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if tag == 7
            && let Some(send) = &self.send
        {
            let graph = self.model.graph.get_or_insert_default();
            message::merge(
                wire,
                &mut Watch {
                    graph,
                    send,
                    names: None,
                    retry: &mut self.retry,
                },
                buf,
                ctx,
            )
        } else {
            self.model.merge_field(tag, wire, buf, ctx)
        }
    }
    fn encode_raw(&self, buf: &mut impl BufMut) {
        self.model.encode_raw(buf);
    }
    fn encoded_len(&self) -> usize {
        self.model.encoded_len()
    }
    fn clear(&mut self) {
        drop(self.stop());
        self.model.clear();
    }
}

#[cfg(test)]
mod tests;
