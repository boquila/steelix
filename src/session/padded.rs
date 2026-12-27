//! Opt-in support for a short final batch of independent samples.
use super::{Session, SessionInputs, SessionOutputs};
use crate::{
    Result,
    value::{ElementType, TensorData},
};
use anyhow::{bail, ensure};

/// Reuses a fixed-size session for a variable number of independent samples.
/// Obtain one with [Session::into_padded_batches].
pub struct PaddedSession {
    inner: Session,
    scratch: Vec<f32>,
}

impl Session {
    /// Allow a short final batch without compiling another session.
    ///
    /// The caller must ensure samples are independent. The model still sees
    /// a full batch. A reduction across samples, for example, would include
    /// the repeated rows. Only one FP32 input is supported.
    pub fn into_padded_batches(mut self) -> Result<PaddedSession> {
        let [input] = self.inputs() else {
            bail!("padding requires one FP32 input")
        };
        ensure!(
            input.element_type() == ElementType::Float32,
            "padding requires one FP32 input"
        );
        let shape = input.shape();
        ensure!(
            !shape.is_empty()
                && self
                    .outputs
                    .iter()
                    .all(|o| o.shape().first() == shape.first()),
            "input and outputs must share a leading batch dimension"
        );
        let scratch = Vec::with_capacity(shape.iter().product());
        if self.values.is_empty() {
            self.values = self
                .outputs
                .iter()
                .map(crate::value::Tensor::buffer)
                .collect();
        }
        Ok(PaddedSession {
            inner: self,
            scratch,
        })
    }
}

impl PaddedSession {
    /// Inspect the device and full input/output shapes.
    pub fn session(&self) -> &Session {
        &self.inner
    }

    /// Return to strict, full-batch execution.
    pub fn into_session(mut self) -> Session {
        if self.inner.exec.lends_outputs() {
            self.inner.values = Vec::new();
        } else {
            self.restore();
        }
        self.inner
    }

    fn restore(&mut self) {
        let capacity = self.inner.inputs()[0].shape()[0];
        if self
            .inner
            .values
            .first()
            .is_some_and(|t| t.shape()[0] != capacity)
        {
            for tensor in &mut self.inner.values {
                tensor.resize_batch(capacity);
            }
        }
    }

    /// Run 1 through the compiled batch size. Full batches borrow the input.
    /// A short batch returns only the rows supplied by the caller.
    pub fn run<'a>(&mut self, values: impl SessionInputs<'a>) -> Result<SessionOutputs<'_>> {
        self.restore();
        let feeds = values.as_feeds()?;
        let [(name, x)] = feeds.as_ref() else {
            bail!("expected a single input")
        };
        let shape = self.inner.inputs()[0].shape();
        if x.shape() == shape {
            return self.inner.run(feeds.as_ref());
        }
        let [rows, tail @ ..] = x.shape() else {
            bail!("expected a leading batch dimension")
        };
        ensure!(
            (1..shape[0]).contains(rows) && tail == &shape[1..],
            "expected up to {} samples of shape {:?}",
            shape[0],
            &shape[1..]
        );
        let TensorData::Float32(src) = x.data else {
            bail!("expected FP32 input")
        };
        self.scratch.clear();
        self.scratch.extend_from_slice(src);
        // Repeating a valid sample keeps padding in the model's input domain.
        let last = &src[src.len() - src.len() / rows..];
        for _ in *rows..shape[0] {
            self.scratch.extend_from_slice(last);
        }
        ensure!(
            name.is_none_or(|n| n == self.inner.inputs()[0].name()),
            "unexpected input name"
        );
        // Short batches resize their owned buffers. Full batches can
        // still borrow device readback memory through Session::run.
        self.inner.exec.run(&self.scratch, &mut self.inner.values)?;
        for tensor in &mut self.inner.values {
            tensor.resize_batch(*rows);
        }
        Ok(SessionOutputs(&self.inner.values, &self.inner.outputs))
    }
}
