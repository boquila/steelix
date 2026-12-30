//! Overlap large immutable FP32 uploads with file decoding. Only complete,
//! validated ONNX initializers cross the queue. No source ranges are reopened.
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

type Weight = (Arc<OnceLock<usize>>, Vec<f32>);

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
}

impl Message for Watch<'_> {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        self.graph.merge_field(tag, wire, buf, ctx)?;
        // A possible BF16 panel must still undergo the full validation
        // and packing pass on the host. Keep all other layouts unchanged.
        if tag == 5
            && self
                .graph
                .initializers
                .last_mut()
                .and_then(Initializer::inline_matrix)
                .is_some_and(|w| {
                    (256 * 1024..=4 * 1024 * 1024).contains(&w.len())
                        && !matrix::packable_bf16(&w[..32])
                })
        {
            let names = self.names.get_or_insert_with(|| projections(self.graph));
            let weight = self.graph.initializers.last_mut().unwrap();
            if names.remove(weight.name()) {
                let slot = Arc::new(OnceLock::new());
                let source = weight.inline_matrix().unwrap();
                match self.send.send((slot.clone(), std::mem::take(source))) {
                    Ok(()) => weight.cuda_slot = Some(slot),
                    Err(mpsc::SendError((_, data))) => *source = data,
                }
            }
        }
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
        let stream = ctx.new_stream()?;
        for (slot, data) in weights {
            // Drain on every exit before releasing the source. Graph replay
            // later uses a different stream in this same context.
            let device = synchronized(&stream, || Ok(stream.clone_htod(&data)?))?;
            pending.push((slot, device));
        }
    }
    Ok(Opening {
        job: Default::default(),
        ready: std::cell::OnceCell::from(Ok(ctx)),
        fixed: Default::default(),
        pending: std::cell::Cell::new(pending),
    })
}

pub(crate) struct StreamModel {
    model: Model,
    send: Option<mpsc::SyncSender<Weight>>,
    worker: Option<thread::JoinHandle<Result<Opening>>>,
}

impl Default for StreamModel {
    fn default() -> Self {
        // At most eight queued matrices, one sender and one active upload.
        // Each payload is at most 16 MiB. The file reader is unchanged.
        let (send, receive) = mpsc::sync_channel(8);
        let worker = thread::Builder::new()
            .name("steelix-cuda".into())
            .spawn(move || open(receive))
            .ok();
        Self {
            model: Model::default(),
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
        if !compatible(&self.model) {
            return None;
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
