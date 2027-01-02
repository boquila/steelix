use crate::{
    Result,
    backend::{Backend, Executable},
    cpu::Cpu,
    import,
    onnx::Model,
    value::{ElementType, Outlet, Tensor, TensorData, TensorRef},
};
use anyhow::{Context, ensure};
use prost::Message;
pub(crate) mod batch;
mod branch;
pub(crate) use branch::Branches;
mod blocks;
mod inspect;
mod padded;
mod resize;
pub use inspect::{Dimension, ModelInfo, ModelMetadata, TensorInfo};
pub use padded::PaddedSession;
#[cfg(all(feature = "wgpu", target_family = "wasm"))]
pub(crate) use resize::MemoryModel;
use std::{collections::HashMap, fs::File, ops::Index, path::Path};

fn open_model(path: &Path) -> Result<File> {
    File::open(path).with_context(|| format!("opening {}", path.display()))
}

/// A compiled ONNX model. Reuse it across calls to [Self::infer] or [Self::run].
pub struct Session {
    inputs: Inputs,
    outputs: Vec<Outlet>,
    values: Vec<Tensor>,
    exec: Box<dyn Executable>,
    execution_batch: usize,
    metadata: ModelMetadata,
    resize: Option<Box<resize::Resize>>,
}

/// Model loading options returned by [Session::builder].
pub struct SessionBuilder {
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    cuda_file: bool,
    backend: Box<dyn Backend>,
    shape: Option<Vec<usize>>,
    shapes: HashMap<String, Vec<usize>>,
    batch: Option<usize>,
    pub(crate) retain_bytes: bool,
}
impl SessionBuilder {
    /// Choose an execution backend. The default is [Cpu].
    pub fn with_backend(mut self, backend: impl Backend + 'static) -> Self {
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            // Only the built-in backend accepts device-resident initializers.
            self.cuda_file = (&backend as &dyn std::any::Any).is::<crate::cuda::Cuda>();
        }
        self.backend = Box::new(backend);
        self
    }
    /// Set the first input's dimensions, including the batch axis if present.
    pub fn with_input_shape(mut self, shape: impl Into<Vec<usize>>) -> Self {
        self.shape = Some(shape.into());
        self
    }
    /// Set concrete shapes by ONNX name. Named shapes override [Self::with_input_shape].
    pub fn with_input_shapes<K: Into<String>, V: Into<Vec<usize>>>(
        mut self,
        shapes: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        self.shapes.extend(
            shapes
                .into_iter()
                .map(|(name, shape)| (name.into(), shape.into())),
        );
        self
    }
    /// Set the batch for independent samples. Supplied input shapes must start with this size.
    pub fn with_batch_size(mut self, batch: usize) -> Self {
        self.batch = Some(batch);
        self
    }
    /// Keep a copy of the ONNX bytes and any external weights for
    /// [Session::set_batch_size] when loading from memory. File-backed
    /// sessions can already resize without keeping a copy in RAM.
    pub fn retain_model_bytes(mut self) -> Self {
        self.retain_bytes = true;
        self
    }

    /// Load a trusted ONNX file. External weights resolve relative to the file.
    pub fn commit_from_file(self, path: impl AsRef<Path>) -> Result<Session> {
        let file = open_model(path.as_ref())?;
        let files = import::ModelFiles::new(path.as_ref())?;
        let factory = self.backend.batch_factory();
        let mut session = self.load_file(file, &files)?;
        session.resize = factory.map(|f| resize::Resize::file(f, files));
        Ok(session)
    }
    fn load_file(self, mut file: File, files: &import::ModelFiles) -> Result<Session> {
        files.check("", &file)?;
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        let weights = Some(import::Weights::Directory(files));
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        let weights = None;
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        // Smaller files can finish decoding while the CUDA context opens.
        if self.cuda_file && file.metadata()?.len() >= 384 * 1024 * 1024 {
            let decoder: crate::cuda::StreamModel = blocks::decode(&mut file)?;
            if let Some((model, backend)) = decoder.finish() {
                let mut builder = self;
                builder.backend = backend;
                let mut first = Some(model);
                return builder.commit(
                    || first.take().map_or_else(|| blocks::decode(&mut file), Ok),
                    weights,
                );
            }
        }
        self.commit(|| blocks::decode(&mut file), weights)
    }
    /// Load a trusted ONNX model with embedded weights.
    pub fn commit_from_memory(self, bytes: &[u8]) -> Result<Session> {
        self.commit_from_memory_with_weights(bytes, &[])
    }
    /// Load external weights by relative ONNX path. Use forward slashes on all
    /// platforms. The source bytes are copied only with [Self::retain_model_bytes].
    pub fn commit_from_memory_with_weights(
        self,
        bytes: &[u8],
        weights: &[(&str, &[u8])],
    ) -> Result<Session> {
        let factory = self
            .retain_bytes
            .then(|| self.backend.batch_factory())
            .flatten();
        let mut session = self.commit(
            || Ok(Model::decode(bytes)?),
            Some(import::Weights::Memory(weights)),
        )?;
        if !session.inputs.native {
            session.resize = factory.map(|f| resize::Resize::memory(f, bytes, weights));
        }
        Ok(session)
    }
    fn commit(
        mut self,
        read: impl FnMut() -> Result<Model>,
        weights: Option<import::Weights<'_>>,
    ) -> Result<Session> {
        let workspace = self.backend.image_workspace();
        let limit = self.backend.image_input_limit();
        if let Some(ready) = self.backend.prepare() {
            self.backend = ready;
        }
        let (mut session, metadata) =
            self.compile(self.backend.as_ref(), read, weights, workspace, limit)?;
        session.metadata = metadata;
        Ok(session)
    }

    // Decide the graph kind once, before fixed-shape batch retries. Browser and
    // native sessions must both handle every case in Compiler.
    pub(crate) fn compile<C: Compiler>(
        &self,
        compiler: C,
        mut read: impl FnMut() -> Result<Model>,
        weights: Option<import::Weights<'_>>,
        workspace: u64,
        limit: usize,
    ) -> Result<(C::Session, ModelMetadata)> {
        let mut model = read()?;
        if crate::dynamic::required(&model) {
            ensure!(
                self.batch.is_none(),
                "cannot split a data-dependent graph into independent samples"
            );
            let metadata = ModelMetadata::take(&mut model);
            let session = compiler.dynamic(model, self.shape.as_deref(), &self.shapes)?;
            return Ok((session, metadata));
        }
        let tile = self
            .batch
            .filter(|&b| b > 2 && limit != 0)
            .and_then(|b| batch::input_tile(&model, b, limit));
        let mut first = Some(model);
        self.specialize(
            || first.take().map_or_else(&mut read, Ok),
            weights,
            workspace,
            tile,
            |graph, repeats| compiler.fixed(graph, repeats),
            C::switch,
        )
    }

    fn typed(mut session: Session) -> Session {
        let mut slots = Vec::new();
        for (i, outlet) in session.outputs.iter().enumerate() {
            if outlet.element_type() != ElementType::Float32 {
                session.values[i].prepare(outlet.element_type());
                slots.push(i);
            }
        }
        if !slots.is_empty() {
            session.exec = Box::new(TypedOutputs {
                inner: session.exec,
                slots,
            });
        }
        session
    }
    // Compile the requested batch, then try independent samples if the
    // export fixes an intermediate shape at one. Only the device build varies.
    pub(crate) fn specialize<T>(
        &self,
        mut read: impl FnMut() -> Result<Model>,
        weights: Option<import::Weights<'_>>,
        workspace: u64,
        tile: Option<usize>,
        build: impl Fn(import::Loaded, usize) -> Result<T>,
        switch: impl FnOnce(Branches<T>) -> Result<T>,
    ) -> Result<(T, ModelMetadata)> {
        let mut metadata = ModelMetadata::default();
        let mut load = |batch, choice: &mut import::PathChoice| {
            let model = read()?;
            let mut import = |mut model| {
                metadata = ModelMetadata::take(&mut model);
                import::load_from(
                    model,
                    self.shape.clone(),
                    self.batch.zip(batch),
                    weights,
                    &self.shapes,
                    choice,
                )
            };
            let graph = import(model);
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            // A host fold can depend on the input shape or the selected If
            // branch. Retry once from the same file with all payloads present.
            let graph = if graph
                .as_ref()
                .is_err_and(|e| e.is::<crate::cuda::NeedsHostWeights>())
            {
                import(read()?)
            } else {
                graph
            };
            let graph = graph?;
            if let Some(b) = batch {
                ensure!(
                    graph.outputs.iter().all(|o| o.shape().first() == Some(&b)),
                    "batch dimension lost"
                );
            }
            Ok(graph)
        };
        let batch = self.batch.unwrap_or(1);
        let mut choice = import::PathChoice::default();
        // A graph specialized at the smaller batch can read that batch
        // through a shape program or reduce across samples. Instead,
        // repeat the original single-sample operations for every image.
        if let Some(tile) = tile
            && let Ok(mut graph) = load(Some(1), &mut choice)
        {
            let group = batch::input_group(&graph.plan, batch, tile, workspace);
            if batch::independent(&mut graph.plan, group).is_ok() {
                graph.inputs = expand(&graph.inputs, group)?;
                graph.outputs = expand(&graph.outputs, group)?;
                if let Ok(session) = build(graph, batch / group) {
                    return Ok((session, metadata));
                }
            }
        }
        let first = load(self.batch, &mut choice).and_then(|g| {
            if let Some(tile) = batch::image_tile(&g, workspace) {
                drop(g);
                build(load(Some(tile), &mut choice)?, batch / tile)
            } else {
                build(g, 1)
            }
        });
        if let Some(condition) = choice.condition {
            choice.taken = true;
            let second = load(self.batch, &mut choice).and_then(|g| build(g, 1));
            return Ok((switch(Branches::new(condition, first, second)?)?, metadata));
        }
        let session = match first {
            Ok(session) => session,
            Err(error) if batch > 1 && self.shapes.len() <= 1 => {
                let Ok(mut graph) = load(Some(1), &mut choice) else {
                    return Err(error);
                };
                if graph.inputs.len() != 1 || graph.inputs[0].element_type() != ElementType::Float32
                {
                    return Err(error);
                }
                if batch::independent(&mut graph.plan, batch).is_ok() {
                    graph.inputs = expand(&graph.inputs, batch)?;
                    graph.outputs = expand(&graph.outputs, batch)?;
                    if let Ok(session) = build(graph, 1) {
                        return Ok((session, metadata));
                    }
                    // This device may only have room for one sample.
                    graph = load(Some(1), &mut choice)?;
                }
                build(graph, batch)?
            }
            Err(error) => return Err(error),
        };
        Ok((session, metadata))
    }

    fn build(backend: &dyn Backend, graph: import::Loaded) -> Result<Session> {
        let conditional = graph.conditional;
        let (plan, inputs, outputs) = graph.into_parts();
        let execution_batch = inputs.outlets[0].shape().first().copied().unwrap_or(1);
        let plan = crate::backend::ImportedPlan(plan);
        let exec = if conditional {
            backend.compile_branch(plan)?
        } else {
            backend.compile_imported(plan)?
        };
        // Converting an integer or boolean result requires writable scratch.
        let values = if exec.lends_outputs()
            && outputs
                .iter()
                .all(|o| o.element_type() == ElementType::Float32)
        {
            Vec::new()
        } else {
            outputs.iter().map(Tensor::buffer).collect()
        };
        Ok(Session {
            inputs,
            execution_batch,
            metadata: ModelMetadata::default(),
            resize: None,
            outputs,
            values,
            exec,
        })
    }
}

// This contract is resolved at load time. Inference still uses the original
// native executable or the browser's asynchronous WebGPU runner.
pub(crate) trait Compiler {
    type Session;

    fn dynamic(
        self,
        model: Model,
        shape: Option<&[usize]>,
        shapes: &HashMap<String, Vec<usize>>,
    ) -> Result<Self::Session>;
    fn fixed(&self, graph: import::Loaded, repeats: usize) -> Result<Self::Session>;
    fn switch(branches: Branches<Self::Session>) -> Result<Self::Session>;
}

impl Compiler for &dyn Backend {
    type Session = Session;

    fn dynamic(
        self,
        model: Model,
        shape: Option<&[usize]>,
        shapes: &HashMap<String, Vec<usize>>,
    ) -> Result<Session> {
        let (outlets, outputs, exec) =
            crate::dynamic::compile(model, shape, shapes, self.dynamic_device()?)?;
        Ok(Session {
            inputs: Inputs::dynamic(outlets),
            values: if exec.lends_outputs() {
                Vec::new()
            } else {
                dynamic_values(&outputs)
            },
            outputs,
            exec,
            metadata: ModelMetadata::default(),
            execution_batch: 1,
            resize: None,
        })
    }

    fn fixed(&self, graph: import::Loaded, repeats: usize) -> Result<Session> {
        let single = SessionBuilder::build(*self, graph)?;
        if repeats == 1 {
            return Ok(SessionBuilder::typed(single));
        }
        let inputs = expand(&single.inputs.outlets, repeats)?;
        let outputs = expand(&single.outputs, repeats)?;
        let inputs = Inputs {
            outlets: inputs,
            ..Default::default()
        };
        #[cfg(feature = "cuda")]
        let mut single = single;
        #[cfg(feature = "cuda")]
        if single.values.is_empty() && single.exec.prepare_repeats(repeats) {
            single.inputs = inputs;
            single.outputs = outputs;
            return Ok(single);
        }
        Ok(SessionBuilder::typed(Session {
            inputs,
            values: outputs.iter().map(Tensor::buffer).collect(),
            outputs,
            execution_batch: single.execution_batch,
            metadata: ModelMetadata::default(),
            exec: Box::new(Independent(single)),
            resize: None,
        }))
    }

    fn switch(branches: Branches<Session>) -> Result<Session> {
        Session::switch(branches)
    }
}

impl Session {
    /// Load a trusted ONNX file on the CPU. See [Self::builder] for other backends.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::builder().commit_from_file(path)
    }

    /// Load a trusted model with embedded weights on the CPU. See [Self::from_file] for external weights.
    pub fn from_memory(bytes: &[u8]) -> Result<Self> {
        Self::builder().commit_from_memory(bytes)
    }

    /// Choose a backend or set concrete input shapes before loading a model.
    pub fn builder() -> SessionBuilder {
        SessionBuilder {
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            cuda_file: false,
            backend: Box::new(Cpu::default()),
            shape: None,
            shapes: HashMap::new(),
            batch: None,
            retain_bytes: false,
        }
    }
    /// Model and graph metadata, available without reopening the file.
    pub fn metadata(&self) -> Result<&ModelMetadata> {
        Ok(&self.metadata)
    }
    /// Input names, types and concrete shapes in ONNX graph order.
    pub fn inputs(&self) -> &[Outlet] {
        &self.inputs.outlets
    }
    /// Samples per backend invocation. May be smaller than the input batch.
    pub fn execution_batch_size(&self) -> usize {
        self.execution_batch
    }
    /// Device selected by the backend.
    pub fn device_name(&self) -> &str {
        self.exec.device_name()
    }
    /// Output declarations in graph order. Read [Tensor::shape] after a run for dynamic sizes.
    pub fn outputs(&self) -> &[Outlet] {
        &self.outputs
    }

    /// Run one contiguous FP32 input and borrow all outputs in ONNX graph order.
    ///
    /// Arrange values in row-major order for the session's input shape, including
    /// the batch. Steelix checks the value count before running.
    /// Use [Self::run] for explicit shapes, names, multiple inputs or other data types.
    ///
    /// The next run reuses the output buffers. Copy only results you need to keep.
    ///
    /// ```no_run
    /// # use steelix::Session;
    /// # fn inspect(values: &[f32]) -> steelix::Result<()> {
    /// let mut session = Session::from_file("model.onnx")?;
    /// for (name, tensor) in session.infer(values)? {
    ///     println!("{name} {:?}", tensor.shape());
    /// }
    /// # Ok(()) }
    /// ```
    pub fn infer(&mut self, data: &[f32]) -> Result<SessionOutputs<'_>> {
        let input = self.inputs.single(data)?;
        self.run((None, input))
    }

    /// Run positional or named feeds. Input data is borrowed for this call.
    /// The output borrows the session. Copy any values needed after the next run.
    ///
    /// ```compile_fail,E0499
    /// # use steelix::{Session, TensorRef, Result, inputs};
    /// # fn overwrite(session: &mut Session, x: &[f32]) -> Result<()> {
    /// let first = session.run(inputs![TensorRef::from_slice([1], x)?])?;
    /// let view = first[0].as_slice();
    /// session.run(inputs![TensorRef::from_slice([1], x)?])?;
    /// println!("{view:?}");
    /// # Ok(()) }
    /// ```
    pub fn run<'a>(&mut self, values: impl SessionInputs<'a>) -> Result<SessionOutputs<'_>> {
        let feeds = values.as_feeds()?;
        let feeds = feeds.as_ref();
        let values = if !self.inputs.packed.is_empty() && self.exec.borrows_feeds() {
            run_views(&mut *self.exec, &mut self.inputs, feeds, &mut self.values)?
        } else {
            let data = self.inputs.prepare(feeds)?;
            self.exec.run_borrowed(data, &mut self.values)?
        };
        ensure!(
            values.len() == self.outputs.len(),
            "backend returned an unexpected number of outputs"
        );
        Ok(SessionOutputs(values, &self.outputs))
    }
}

fn run_views<'a>(
    exec: &'a mut dyn Executable,
    inputs: &mut Inputs,
    feeds: &[Feed<'_>],
    outputs: &'a mut [Tensor],
) -> Result<&'a [Tensor]> {
    let mut views = FloatViews::new();
    let data = inputs.prepare_with(feeds, Some(&mut views))?;
    exec.run_feeds(data, &views, outputs)
}

pub(crate) fn expand(outlets: &[Outlet], repeats: usize) -> Result<Vec<Outlet>> {
    outlets
        .iter()
        .map(|o| {
            let mut shape = o.shape().to_vec();
            ensure!(!shape.is_empty(), "requires a leading batch dimension");
            shape[0] = shape[0].saturating_mul(repeats);
            ensure!(
                shape
                    .iter()
                    .try_fold(1usize, |x, &v| x.checked_mul(v))
                    .is_some_and(|x| x <= crate::backend::MAX_ELEMENTS),
                "batch too large"
            );
            Ok(Outlet::typed(o.name.clone(), shape, o.element_type()))
        })
        .collect()
}

// A single float feed borrows the caller's slice. Only multi-input and
// integer graphs allocate packing space, once at compile time.
#[derive(Default)]
pub(crate) struct Inputs {
    pub(crate) outlets: Vec<Outlet>,
    packed: Vec<f32>,
    native: bool,
    lookups: Vec<import::Lookup>,
    checks: Vec<import::Check>,
}

impl import::Loaded {
    pub(crate) fn into_parts(self) -> (crate::backend::Plan, Inputs, Vec<Outlet>) {
        let packed =
            if self.inputs.len() == 1 && self.inputs[0].element_type() == ElementType::Float32 {
                Vec::new()
            } else {
                vec![0.; self.plan.input_shape.iter().product()]
            };
        let inputs = Inputs {
            outlets: self.inputs,
            packed,
            native: false,
            checks: self.checks,
            lookups: self.lookups,
        };
        (self.plan, inputs, self.outputs)
    }
}

// Wait for the graph to validate its output sizes before allocating storage.
pub(crate) fn dynamic_values(outputs: &[Outlet]) -> Vec<Tensor> {
    outputs
        .iter()
        .map(|o| Tensor {
            shape: o.shape().to_vec(),
            data: Vec::new(),
            typed: Default::default(),
        })
        .collect()
}

impl Inputs {
    pub(crate) fn dynamic(outlets: Vec<Outlet>) -> Self {
        let packed = if outlets.len() == 1 && !outlets[0].is_i64() {
            Vec::new()
        } else {
            vec![0.; outlets.iter().map(crate::dynamic::input_words).sum()]
        };
        Self {
            outlets,
            packed,
            native: true,
            ..Default::default()
        }
    }

    #[inline]
    pub(crate) fn single<'a>(&self, data: &'a [f32]) -> Result<TensorRef<'a>> {
        let input = match self.outlets.as_slice() {
            [input] if input.element_type() == ElementType::Float32 => input,
            _ => anyhow::bail!("infer requires one FP32 input. Use Session::run for other inputs"),
        };
        TensorRef::from_slice(input.shape(), data)
    }

    #[inline]
    pub(crate) fn prepare<'a>(&'a mut self, feeds: &[Feed<'a>]) -> Result<&'a [f32]> {
        self.prepare_with(feeds, None)
    }

    fn prepare_with<'a>(
        &'a mut self,
        feeds: &[Feed<'a>],
        views: Option<&mut FloatViews<'a>>,
    ) -> Result<&'a [f32]> {
        let Self {
            outlets: inputs,
            packed,
            native,
            lookups,
            checks,
        } = self;
        ensure!(
            feeds.len() == inputs.len(),
            "expected {} inputs, got {}",
            inputs.len(),
            feeds.len()
        );
        let data = if packed.is_empty() {
            let (name, x) = &feeds[0];
            let input = &inputs[0];
            ensure!(
                name.is_none_or(|n| n == input.name()),
                "expected input {}",
                input.name()
            );
            check_shape(input, x)?;
            let TensorData::Float32(data) = x.data else {
                anyhow::bail!("expected FP32 input {}", input.name())
            };
            data
        } else {
            pack(inputs, feeds, packed, *native, views)?;
            for check in checks {
                check.validate(packed)?;
            }
            for lookup in lookups {
                lookup.gather(packed)?;
            }
            packed
        };
        Ok(data)
    }
}

type Feed<'a> = (Option<&'a str>, TensorRef<'a>);

/// A single feed or a list of feeds, as produced by the inputs macro.
/// Borrowed feeds pass through unchanged. An owned tensor lends a one-item
/// array on the stack, keeping the values alive until execution finishes.
pub trait SessionInputs<'a> {
    fn as_feeds(&self) -> Result<impl AsRef<[Feed<'_>]>>;
}
impl<'a> SessionInputs<'a> for Feed<'a> {
    fn as_feeds(&self) -> Result<impl AsRef<[Feed<'_>]>> {
        Ok(std::slice::from_ref(self))
    }
}
impl<'a, const N: usize> SessionInputs<'a> for [Feed<'a>; N] {
    fn as_feeds(&self) -> Result<impl AsRef<[Feed<'_>]>> {
        Ok(self)
    }
}
impl<'a> SessionInputs<'a> for &[Feed<'a>] {
    fn as_feeds(&self) -> Result<impl AsRef<[Feed<'_>]>> {
        Ok(*self)
    }
}
impl<'a> SessionInputs<'a> for (Option<&'a str>, Tensor) {
    fn as_feeds(&self) -> Result<impl AsRef<[Feed<'_>]>> {
        Ok([(self.0, self.1.view()?)])
    }
}
impl<'a> SessionInputs<'a> for (Option<&'a str>, &Tensor) {
    fn as_feeds(&self) -> Result<impl AsRef<[Feed<'_>]>> {
        Ok([(self.0, self.1.view()?)])
    }
}

fn check_shape(input: &Outlet, x: &TensorRef<'_>) -> Result<()> {
    ensure!(
        input.shape() == x.shape(),
        "input {} expected {:?}, got {:?}",
        input.name(),
        input.shape(),
        x.shape()
    );
    Ok(())
}

type FloatViews<'a> = smallvec::SmallVec<[(usize, &'a [f32]); 64]>;

fn pack<'a>(
    inputs: &[Outlet],
    feeds: &[Feed<'a>],
    mut packed: &mut [f32],
    native: bool,
    mut views: Option<&mut FloatViews<'a>>,
) -> Result<()> {
    fn integers<T: Copy + Into<i64>>(dst: &mut [f32], data: &[T]) -> Result<()> {
        for (out, &v) in dst.iter_mut().zip(data) {
            let v = v.into();
            let f = v as f32;
            ensure!(
                f as i128 == i128::from(v),
                "integer value {v} cannot be represented exactly"
            );
            *out = f;
        }
        Ok(())
    }
    let total = packed.len();
    let named = feeds[0].0.is_some();
    ensure!(
        feeds.iter().all(|(n, _)| n.is_some() == named),
        "cannot mix named and positional inputs"
    );
    for (i, input) in inputs.iter().enumerate() {
        let (_, x) = if named {
            feeds
                .iter()
                .find(|(n, _)| *n == Some(input.name()))
                .ok_or_else(|| anyhow::anyhow!("missing input {}", input.name()))?
        } else {
            &feeds[i]
        };
        check_shape(input, x)?;
        let words = if native {
            crate::dynamic::input_words(input)
        } else {
            input.shape().iter().product()
        };
        let (dst, rest) = packed.split_at_mut(words);
        packed = rest;
        match (x.data, input.element_type()) {
            (TensorData::Float32(data), ElementType::Float32) => {
                if words > 1
                    && let Some(entries) = &mut views
                    && entries.len() < entries.capacity()
                {
                    entries.push((total - packed.len() - words, data));
                } else {
                    dst.copy_from_slice(data);
                }
            }
            (TensorData::Int64(data), ElementType::Int64) if native => {
                dst.copy_from_slice(bytemuck::cast_slice(data))
            }
            (TensorData::Int64(data), ElementType::Int64) => integers(dst, data)?,
            (TensorData::Int32(data), ElementType::Int32) => integers(dst, data)?,
            (TensorData::Bool(data), ElementType::Bool) => {
                for (out, &v) in dst.iter_mut().zip(data) {
                    *out = f32::from(v);
                }
            }
            _ => anyhow::bail!("wrong element type for input {}", input.name()),
        }
    }
    Ok(())
}

/// Borrowed results in ONNX graph order. Indexing by a missing name or position
/// panics. Use [Self::get] or `values().nth(i)` for optional results.
pub struct SessionOutputs<'a>(pub(crate) &'a [Tensor], pub(crate) &'a [Outlet]);
impl<'a> SessionOutputs<'a> {
    /// Borrow the outputs in ONNX graph order. Returns an error unless there are exactly `N`.
    ///
    /// ```
    /// # use steelix::{Session, TensorRef, inputs};
    /// # fn classify(session: &mut Session, input: TensorRef<'_>) -> steelix::Result<()> {
    /// let [scores] = session.run(inputs![input])?.as_array()?;
    /// let (shape, values) = scores.try_extract_tensor::<f32>()?;
    /// # Ok(()) }
    /// ```
    pub fn as_array<const N: usize>(&self) -> Result<&'a [Tensor; N]> {
        self.0
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected {N} outputs, model has {}", self.len()))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &'a str> + use<'a> {
        self.1.iter().map(Outlet::name)
    }
    pub fn values(&self) -> std::slice::Iter<'a, Tensor> {
        self.0.iter()
    }
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
    /// Scan output names without allocating. Returns `None` if the name is absent.
    pub fn get(&self, key: &str) -> Option<&'a Tensor> {
        self.1
            .iter()
            .position(|o| o.name() == key)
            .and_then(|i| self.0.get(i))
    }
    pub fn iter(&self) -> SessionOutputsIter<'a> {
        SessionOutputsIter(self.1.iter().zip(self.values()))
    }
}

/// Output names and borrowed tensors in ONNX graph order.
pub struct SessionOutputsIter<'a>(
    std::iter::Zip<std::slice::Iter<'a, Outlet>, std::slice::Iter<'a, Tensor>>,
);
impl<'a> Iterator for SessionOutputsIter<'a> {
    type Item = (&'a str, &'a Tensor);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (output, tensor) = self.0.next()?;
        Some((output.name(), tensor))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
impl ExactSizeIterator for SessionOutputsIter<'_> {}
impl<'a> IntoIterator for SessionOutputs<'a> {
    type Item = (&'a str, &'a Tensor);
    type IntoIter = SessionOutputsIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &SessionOutputs<'a> {
    type Item = (&'a str, &'a Tensor);
    type IntoIter = SessionOutputsIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl Index<usize> for SessionOutputs<'_> {
    type Output = Tensor;
    fn index(&self, i: usize) -> &Tensor {
        &self.0[i]
    }
}
impl Index<&str> for SessionOutputs<'_> {
    type Output = Tensor;
    fn index(&self, key: &str) -> &Tensor {
        self.get(key).expect("unknown output")
    }
}

struct Independent(Session);
impl Executable for Independent {
    fn device_name(&self) -> &str {
        self.0.device_name()
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        let width = self.0.inputs()[0].shape().iter().product();
        for (i, sample) in input.chunks_exact(width).enumerate() {
            let values = self.0.exec.run_borrowed(sample, &mut self.0.values)?;
            ensure!(
                values.len() == outputs.len(),
                "backend returned an unexpected number of outputs"
            );
            for (dst, src) in outputs.iter_mut().zip(values) {
                let src = src.as_slice();
                let n = src.len();
                dst.data[i * n..(i + 1) * n].copy_from_slice(src);
            }
        }
        Ok(())
    }
}

// Only non-float sessions pay for a conversion dispatch. Wrap after batch
// specialization so a sequential fallback converts the assembled result once.
struct TypedOutputs {
    inner: Box<dyn Executable>,
    slots: Vec<usize>,
}

impl Executable for TypedOutputs {
    fn device_name(&self) -> &str {
        self.inner.device_name()
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.inner.run(input, outputs)?;
        for &idx in &self.slots {
            outputs[idx].convert()?;
        }
        Ok(())
    }
}
