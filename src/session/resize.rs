//! Re-enter the normal compiler only when the logical batch changes.
//! The executable and its buffers stay untouched until compilation succeeds.
use super::{Inputs, Result, Session, SessionBuilder, open_model};
use crate::backend::{BatchFactory, MAX_ELEMENTS};
use crate::import::ModelFiles;
use anyhow::{Context, ensure};

pub(super) struct Resize {
    factory: BatchFactory,
    source: Source,
}

enum Source {
    File(ModelFiles),
    Memory(MemoryModel),
}

pub(crate) struct MemoryModel {
    pub(crate) bytes: Vec<u8>,
    files: Vec<(String, Vec<u8>)>,
}

impl MemoryModel {
    pub(crate) fn new(bytes: &[u8], files: &[(&str, &[u8])]) -> Self {
        Self {
            bytes: bytes.to_vec(),
            files: files
                .iter()
                .map(|&(name, data)| (name.to_owned(), data.to_vec()))
                .collect(),
        }
    }

    pub(crate) fn weights(&self) -> Vec<(&str, &[u8])> {
        self.files
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect()
    }
}

impl Resize {
    pub(super) fn file(factory: BatchFactory, files: ModelFiles) -> Box<Self> {
        Box::new(Self {
            factory,
            source: Source::File(files),
        })
    }

    pub(super) fn memory(
        factory: BatchFactory,
        bytes: &[u8],
        files: &[(&str, &[u8])],
    ) -> Box<Self> {
        Box::new(Self {
            factory,
            source: Source::Memory(MemoryModel::new(bytes, files)),
        })
    }

    fn compile(&self, inputs: &Inputs, batch: usize) -> Result<Session> {
        let builder = inputs.at_batch((self.factory)(), batch);
        match &self.source {
            Source::File(files) => builder.load_file(open_model(&files.path)?, files),
            Source::Memory(model) => {
                builder.commit_from_memory_with_weights(&model.bytes, &model.weights())
            }
        }
    }
}

impl Inputs {
    pub(crate) fn needs_resize(&self, batch: usize) -> Result<bool> {
        ensure!(!self.native, "cannot batch a data-dependent graph");
        ensure!(batch > 0, "batch size must be positive");
        let current = self.outlets[0]
            .shape()
            .first()
            .context("requires a leading batch dimension")?;
        for input in &self.outlets {
            let shape = input.shape();
            ensure!(
                shape.first() == Some(current),
                "inputs must share a leading batch dimension"
            );
            ensure!(
                shape[1..]
                    .iter()
                    .try_fold(batch, |n, &d| n.checked_mul(d.max(1)))
                    .is_some_and(|n| n <= MAX_ELEMENTS),
                "batch too large"
            );
        }
        Ok(batch != *current)
    }

    // Resolved inputs preserve named overrides and non-batch dimensions.
    pub(crate) fn at_batch(&self, builder: SessionBuilder, batch: usize) -> SessionBuilder {
        builder
            .with_batch_size(batch)
            .with_input_shapes(self.outlets.iter().map(|input| {
                let mut shape = input.shape().to_vec();
                shape[0] = batch;
                (input.name(), shape)
            }))
    }
}

impl Session {
    /// Change the leading dimension of independent samples. The current size
    /// is a no-op, even when the device executes the batch in smaller groups.
    ///
    /// A change recompiles the model on the same backend. Keep the trusted
    /// file and its external weights unchanged, or use
    /// [SessionBuilder::retain_model_bytes] when loading from memory.
    /// Both sets of weights and buffers may coexist during the switch.
    /// An error leaves this session ready to run at its previous size.
    pub fn set_batch_size(&mut self, batch: usize) -> Result<()> {
        if !self.inputs.needs_resize(batch)? {
            return Ok(());
        }
        let resize = self.resize.as_ref().context(
            "batch resizing requires a compatible backend and a file or retain_model_bytes()",
        )?;
        let mut next = resize.compile(&self.inputs, batch)?;
        ensure!(
            adapter(next.device_name()) == adapter(self.device_name()),
            "batch resize changed the device"
        );
        next.resize = self.resize.take();
        *self = next;
        Ok(())
    }
}

// A Vulkan plan can switch between portable execution and HAL replay.
fn adapter(name: &str) -> &str {
    name.strip_suffix(" (Vulkan HAL)")
        .or_else(|| name.strip_suffix(" (Vulkan)"))
        .unwrap_or(name)
}
