//! Re-enter the normal compiler only when the logical batch changes.
//! The executable and its buffers stay untouched until compilation succeeds.
use super::{Inputs, Model, Result, Session, SessionBuilder};
use crate::backend::{BatchFactory, BatchState, MAX_ELEMENTS};
use anyhow::{Context, ensure};
use prost::Message;
use std::io::{Seek, SeekFrom};

/// Borrowed only for the duration of the initial load.
pub(crate) enum ModelReader<'a> {
    File(&'a mut std::fs::File),
    Memory(&'a [u8]),
}

impl ModelReader<'_> {
    pub(super) fn decode(&mut self) -> Result<Model> {
        match self {
            Self::Memory(bytes) => Ok(Model::decode(*bytes)?),
            Self::File(file) => super::blocks::decode(file),
        }
    }

    fn values<T: bytemuck::Pod>(&mut self, remaining: usize, bytes: usize) -> Result<Vec<T>> {
        ensure!(
            bytes <= remaining && bytes.is_multiple_of(size_of::<T>()),
            "invalid initializer span"
        );
        match self {
            Self::Memory(data) => {
                let offset = data
                    .len()
                    .checked_sub(remaining)
                    .context("invalid model range")?;
                crate::import::values(&data[offset..], bytes / size_of::<T>())
            }
            Self::File(file) => {
                file.seek(SeekFrom::End(-i64::try_from(remaining)?))?;
                crate::import::values(file, bytes / size_of::<T>())
            }
        }
    }
}

pub(super) struct Resize {
    factory: BatchFactory,
    source: Box<BatchModel>,
    #[cfg(not(all(feature = "wgpu", target_family = "wasm")))]
    state: BatchState,
    // Browser device handles belong to WebGpuSession. CPU sessions stay Send.
    #[cfg(all(feature = "wgpu", target_family = "wasm"))]
    cpu: Option<crate::cpu::BatchWeights>,
    #[cfg(all(feature = "wgpu", target_family = "wasm"))]
    reused: Vec<usize>,
}

pub(crate) struct BatchModel(pub(super) Model);

impl BatchModel {
    pub(crate) fn graph(&mut self) -> &mut crate::onnx::Graph {
        self.0.graph.as_mut().unwrap()
    }

    // Let the first execution plan consume the original aligned allocations.
    // Snapshot the graph without duplicating large raw payloads.
    pub(super) fn capture(model: &mut Model) -> Result<Box<Self>> {
        let g = model.graph.as_mut().context("missing ONNX graph")?;
        // Inlining mutates the selected branch. Keep the unmodified graph
        // in that case, otherwise take back the nodes after import.
        let nodes = (!g
            .nodes
            .iter()
            .any(|n| n.op == "If" || n.attrs.iter().any(|a| a.g.is_some())))
        .then(|| std::mem::take(&mut g.nodes));
        let mut init = std::mem::take(&mut g.initializers);
        let mut source = Box::new(Self(model.clone()));
        source.0.graph.as_mut().unwrap().initializers =
            init.iter_mut().map(|w| w.template()).collect();
        let graph = model.graph.as_mut().unwrap();
        graph.initializers = init;
        if let Some(nodes) = nodes {
            graph.nodes = nodes;
        }
        Ok(source)
    }

    // Prost merges nested messages on the same input buffer. Only recover
    // the ranges that may need a different layout at another batch size.
    pub(super) fn restore(&mut self, mut reader: ModelReader<'_>) -> Result<()> {
        for w in &mut self.0.graph.as_mut().unwrap().initializers {
            if let Some((remaining, bytes)) = w.raw_span.take() {
                if w.table.is_some() || !w.tensor.raw.is_empty() {
                    continue;
                }
                if matches!(w.tensor.dtype, 2 | 3) {
                    w.tensor.raw = reader.values::<u8>(remaining, bytes)?.into();
                } else {
                    w.raw_floats = reader.values(remaining, bytes)?;
                }
                #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
                {
                    w.cuda_slot = None;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn release(&mut self, state: &BatchState) {
        let graph = self.0.graph.as_mut().unwrap();
        for &id in &state.reused {
            graph.initializers[id].release();
        }
    }
}

impl Resize {
    pub(super) fn new(
        factory: BatchFactory,
        source: Box<BatchModel>,
        state: BatchState,
    ) -> Box<Self> {
        Box::new(Self {
            factory,
            source,
            #[cfg(not(all(feature = "wgpu", target_family = "wasm")))]
            state,
            #[cfg(all(feature = "wgpu", target_family = "wasm"))]
            cpu: state.cpu,
            #[cfg(all(feature = "wgpu", target_family = "wasm"))]
            reused: state.reused,
        })
    }

    fn compile(&self, inputs: &Inputs, batch: usize) -> Result<(Session, BatchState)> {
        let mut builder = inputs.at_batch((self.factory)(), batch);
        #[cfg(not(all(feature = "wgpu", target_family = "wasm")))]
        let previous = &self.state;
        #[cfg(all(feature = "wgpu", target_family = "wasm"))]
        let previous = &BatchState {
            cpu: self.cpu.clone(),
            reused: self.reused.clone(),
            ..BatchState::default()
        };
        let workspace = builder.backend.image_workspace();
        let limit = builder.backend.image_input_limit();
        let ready = if builder.builtin {
            builder.backend.prepare_batch(previous)
        } else {
            builder.backend.prepare()
        };
        if let Some(ready) = ready {
            builder.backend = ready;
        }
        let (mut session, metadata, state) = builder.recompile(
            builder.backend.as_ref(),
            &self.source,
            previous,
            workspace,
            limit,
        )?;
        session.metadata = metadata;
        Ok((session, state))
    }
}

impl Inputs {
    pub(super) fn batch_dimension(&self) -> Result<usize> {
        let current = self.outlets[0]
            .shape()
            .first()
            .context("requires a leading batch dimension")?;
        ensure!(
            self.outlets
                .iter()
                .all(|i| i.shape().first() == Some(current)),
            "inputs must share a leading batch dimension"
        );
        Ok(*current)
    }

    pub(crate) fn needs_resize(&self, batch: usize) -> Result<bool> {
        ensure!(!self.native, "cannot batch a data-dependent graph");
        ensure!(batch > 0, "batch size must be positive");
        let current = self.batch_dimension()?;
        for input in &self.outlets {
            ensure!(
                input.shape()[1..]
                    .iter()
                    .try_fold(batch, |n, &d| n.checked_mul(d.max(1)))
                    .is_some_and(|n| n <= MAX_ELEMENTS),
                "batch too large"
            );
        }
        Ok(batch != current)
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
    /// Steelix builds a new execution plan on the same device, reusing
    /// compatible weights. Old and new work buffers may coexist briefly.
    /// The caller can discard the source bytes immediately after loading.
    /// An error leaves this session ready to run at its previous size.
    ///
    /// Finish using borrowed outputs before changing the batch.
    ///
    /// ```compile_fail,E0499
    /// fn resize(session: &mut steelix::Session, input: &[f32]) -> steelix::Result<()> {
    ///     let output = session.infer(input)?;
    ///     session.set_batch_size(8)?;
    ///     println!("{:?}", output[0].as_slice());
    ///     Ok(())
    /// }
    /// ```
    pub fn set_batch_size(&mut self, batch: usize) -> Result<()> {
        if !self.inputs.needs_resize(batch)? {
            return Ok(());
        }
        self.exec.check_batch_resize()?;
        let resize = self
            .resize
            .as_mut()
            .context("backend does not support batch resizing")?;
        let (mut next, state) = resize.compile(&self.inputs, batch)?;
        ensure!(
            adapter(next.device_name()) == adapter(self.device_name()),
            "batch resize changed the device"
        );
        // Move CPU buffers only after all fallible work has succeeded.
        if state.cpu.is_some() {
            next.exec.take_batch_weights(&mut *self.exec, &state);
        }
        let mut resize = self.resize.take().unwrap();
        resize.source.release(&state);
        #[cfg(not(all(feature = "wgpu", target_family = "wasm")))]
        {
            resize.state = state;
        }
        #[cfg(all(feature = "wgpu", target_family = "wasm"))]
        {
            resize.cpu = state.cpu;
            resize.reused = state.reused;
        }
        next.resize = Some(resize);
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

#[test]
fn scalar_input_discards_resize_snapshot() -> Result<()> {
    let bytes = include_bytes!("../../tests/fixtures/identity.onnx");
    let mut model = Model::decode(&bytes[..])?;
    let graph = model.graph.as_mut().unwrap();
    for port in graph.inputs.iter_mut().chain(&mut graph.outputs) {
        let tensor = port.ty.as_mut().unwrap().tensor.as_mut().unwrap();
        tensor.shape = Some(crate::onnx::Shape::default());
    }
    let mut session = Session::from_memory(&model.encode_to_vec())?;
    assert!(session.resize.is_none());
    assert!(session.set_batch_size(2).is_err());
    assert_eq!(session.infer(&[3.])?[0].as_slice(), [3.]);
    Ok(())
}
