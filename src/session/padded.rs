//! Opt-in support for a short final batch of independent samples.
use super::{Session, SessionInputs, SessionOutputs};
use crate::{
    Result, TensorRef,
    value::{ElementType, InputData},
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
    pub fn into_padded_batches(self) -> Result<PaddedSession> {
        let [input] = self.inputs.as_slice() else {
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
        self.restore();
        self.inner
    }

    fn restore(&mut self) {
        let capacity = self.inner.inputs[0].shape()[0];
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
        let [(name, x)] = values.as_feeds() else {
            bail!("expected a single input")
        };
        let shape = self.inner.inputs[0].shape();
        if x.shape() == shape {
            return self.inner.run(values);
        }
        let [rows, tail @ ..] = x.shape() else {
            bail!("expected a leading batch dimension")
        };
        ensure!(
            *rows < shape[0] && tail == &shape[1..],
            "expected up to {} samples of shape {:?}",
            shape[0],
            &shape[1..]
        );
        let InputData::Float(src) = x.data else {
            bail!("expected FP32 input")
        };
        self.scratch.clear();
        self.scratch.extend_from_slice(src);
        // Repeating a valid sample keeps padding in the model's input domain.
        let last = &src[src.len() - src.len() / rows..];
        for _ in *rows..shape[0] {
            self.scratch.extend_from_slice(last);
        }
        let padded = TensorRef::from_slice(shape, &self.scratch)?;
        self.inner.run((*name, padded))?;
        for tensor in &mut self.inner.values {
            tensor.resize_batch(*rows);
        }
        Ok(SessionOutputs(&self.inner.values))
    }
}
