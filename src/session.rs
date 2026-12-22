use crate::{
    Result,
    backend::{Backend, Executable, Plan},
    cpu::Cpu,
    import,
    onnx::Model,
    value::{ElementType, InputData, Outlet, Tensor, TensorRef},
};
use anyhow::ensure;
use prost::Message;
pub(crate) mod batch;
mod blocks;
mod inspect;
mod padded;
pub use inspect::{Dimension, ModelInfo, ModelMetadata, TensorInfo};
pub use padded::PaddedSession;
use std::{collections::HashMap, ops::Index, path::Path};

pub struct Session {
    inputs: Vec<Outlet>,
    packed: Vec<f32>,
    lookups: Vec<import::Lookup>,
    checks: Vec<import::Check>,
    outputs: Vec<Outlet>,
    values: Vec<Tensor>,
    exec: Box<dyn Executable>,
    execution_batch: usize,
    metadata: ModelMetadata,
}
pub struct SessionBuilder {
    backend: Box<dyn Backend>,
    shape: Option<Vec<usize>>,
    shapes: HashMap<String, Vec<usize>>,
    batch: Option<usize>,
}
impl SessionBuilder {
    pub fn with_backend(mut self, backend: impl Backend + 'static) -> Self {
        self.backend = Box::new(backend);
        self
    }
    pub fn with_input_shape(mut self, shape: impl Into<Vec<usize>>) -> Self {
        self.shape = Some(shape.into());
        self
    }
    /// Set concrete shapes for dynamic inputs by their ONNX names.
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
    /// Specialize an independent-sample model to a concrete batch at load time.
    pub fn with_batch_size(mut self, batch: usize) -> Self {
        self.batch = Some(batch);
        self
    }
    pub fn commit_from_file(self, path: impl AsRef<Path>) -> Result<Session> {
        let path = path.as_ref();
        let mut file = std::fs::File::open(path)?;
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        self.commit(|| blocks::decode(&mut file), Some(directory))
    }
    pub fn commit_from_memory(self, bytes: &[u8]) -> Result<Session> {
        self.commit(|| Ok(Model::decode(bytes)?), None)
    }
    fn commit(
        mut self,
        mut read: impl FnMut() -> Result<Model>,
        directory: Option<&Path>,
    ) -> Result<Session> {
        if let Some(ready) = self.backend.prepare() {
            self.backend = ready;
        }
        // Preserve the properties on the same pass that loads the weights.
        let mut metadata = ModelMetadata::default();
        let mut session = self.specialize(
            || {
                let mut model = read()?;
                metadata.0 = std::mem::take(&mut model.properties);
                Ok(model)
            },
            directory,
        )?;
        session.metadata = metadata;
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
        Ok(session)
    }
    fn specialize(
        self,
        mut read: impl FnMut() -> Result<Model>,
        directory: Option<&Path>,
    ) -> Result<Session> {
        let batch = self.batch.unwrap_or(1);
        match self.compile(read()?, self.batch, directory) {
            Ok(session) => Ok(session),
            Err(error) if batch > 1 && self.shapes.len() <= 1 => {
                // Shape programs may freeze an intermediate batch at one.
                // Use the verified single-sample graph as the unit of work.
                let Ok(import::Loaded {
                    mut plan,
                    inputs: mut xs,
                    outputs: ys,
                    ..
                }) = import::load_from(
                    read()?,
                    self.shape.clone(),
                    Some(1),
                    directory,
                    &self.shapes,
                )
                else {
                    return Err(error);
                };
                if xs.len() != 1
                    || xs[0].is_i64()
                    || ys.iter().any(|o| o.shape().first() != Some(&1))
                {
                    return Err(error);
                }
                let x = xs.pop().unwrap();
                let expand = |o: &Outlet| -> Result<Outlet> {
                    let mut shape = o.shape().to_vec();
                    ensure!(
                        shape.first() == Some(&1),
                        "requires a leading batch dimension"
                    );
                    shape[0] = batch;
                    ensure!(
                        shape
                            .iter()
                            .try_fold(1usize, |x, &v| x.checked_mul(v))
                            .is_some_and(|x| x <= crate::backend::MAX_ELEMENTS),
                        "batch too large"
                    );
                    Ok(Outlet::typed(o.name.clone(), shape, o.element_type()))
                };
                let single = if batch::independent(&mut plan, batch).is_ok() {
                    let outputs = ys.iter().map(expand).collect::<Result<Vec<_>>>()?;
                    if let Ok(session) =
                        self.build(plan, vec![expand(&x)?], outputs, Vec::new(), Vec::new())
                    {
                        return Ok(session);
                    }
                    // This device may only have room for one sample.
                    self.compile(read()?, Some(1), directory)?
                } else {
                    self.build(plan, vec![x], ys, Vec::new(), Vec::new())?
                };
                let input = expand(&single.inputs[0])?;
                let outputs = single
                    .outputs
                    .iter()
                    .map(expand)
                    .collect::<Result<Vec<_>>>()?;
                let values = outputs.iter().map(Tensor::buffer).collect();
                Ok(Session {
                    inputs: vec![input],
                    packed: Vec::new(),
                    lookups: Vec::new(),
                    checks: Vec::new(),
                    outputs,
                    values,
                    execution_batch: 1,
                    metadata: ModelMetadata::default(),
                    exec: Box::new(Independent(single)),
                })
            }
            Err(error) => Err(error),
        }
    }
    fn compile(
        &self,
        model: Model,
        batch: Option<usize>,
        directory: Option<&Path>,
    ) -> Result<Session> {
        let import::Loaded {
            plan,
            inputs,
            outputs,
            lookups,
            checks,
        } = import::load_from(model, self.shape.clone(), batch, directory, &self.shapes)?;
        if let Some(b) = batch {
            ensure!(
                outputs.iter().all(|o| o.shape().first() == Some(&b)),
                "batch dimension lost"
            );
        }
        self.build(plan, inputs, outputs, lookups, checks)
    }

    fn build(
        &self,
        plan: Plan,
        inputs: Vec<Outlet>,
        outputs: Vec<Outlet>,
        lookups: Vec<import::Lookup>,
        checks: Vec<import::Check>,
    ) -> Result<Session> {
        let execution_batch = inputs[0].shape().first().copied().unwrap_or(1);
        let packed = if inputs.len() == 1 && !inputs[0].is_i64() {
            Vec::new()
        } else {
            vec![0.; plan.input_shape.iter().product()]
        };
        let exec = self
            .backend
            .compile_imported(crate::backend::ImportedPlan(plan))?;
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
            packed,
            lookups,
            checks,
            execution_batch,
            metadata: ModelMetadata::default(),
            outputs,
            values,
            exec,
        })
    }
}
impl Session {
    /// Load a model on the CPU. Use [Self::builder] to choose a backend or set input shapes.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::builder().commit_from_file(path)
    }

    /// Load a model with embedded weights on the CPU. For external weights, use [Self::from_file].
    pub fn from_memory(bytes: &[u8]) -> Result<Self> {
        Self::builder().commit_from_memory(bytes)
    }

    pub fn builder() -> SessionBuilder {
        SessionBuilder {
            backend: Box::new(Cpu::default()),
            shape: None,
            shapes: HashMap::new(),
            batch: None,
        }
    }
    /// Custom model properties, available without reopening the file.
    pub fn metadata(&self) -> Result<&ModelMetadata> {
        Ok(&self.metadata)
    }
    pub fn inputs(&self) -> &[Outlet] {
        &self.inputs
    }
    /// Samples per backend invocation. May be smaller than the input batch.
    pub fn execution_batch_size(&self) -> usize {
        self.execution_batch
    }
    pub fn device_name(&self) -> &str {
        self.exec.device_name()
    }
    pub fn outputs(&self) -> &[Outlet] {
        &self.outputs
    }

    /// Run one contiguous FP32 input and borrow all outputs in ONNX graph order.
    ///
    /// Arrange values in row-major order for the session's input shape, including
    /// the batch. Steelix checks the value count before running.
    /// Use [Self::run] for explicit shapes, names, multiple inputs or INT64 data.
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
        let input = match self.inputs.as_slice() {
            [input] if input.element_type() == ElementType::Float32 => input,
            _ => anyhow::bail!("infer requires one FP32 input. Use Session::run for other inputs"),
        };
        let input = TensorRef::from_slice(input.shape(), data)?;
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
        ensure!(
            feeds.len() == self.inputs.len(),
            "expected {} inputs, got {}",
            self.inputs.len(),
            feeds.len()
        );
        let data = if self.packed.is_empty() {
            let (name, x) = &feeds[0];
            let input = &self.inputs[0];
            ensure!(
                name.is_none_or(|n| n == input.name()),
                "expected input {}",
                input.name()
            );
            check_shape(input, x)?;
            let InputData::Float(data) = x.data else {
                anyhow::bail!("expected FP32 input {}", input.name())
            };
            data
        } else {
            pack(&self.inputs, feeds, &mut self.packed)?;
            for check in &self.checks {
                check.validate(&self.packed)?;
            }
            for lookup in &self.lookups {
                lookup.gather(&mut self.packed)?;
            }
            &self.packed
        };
        let values = self.exec.run_borrowed(data, &mut self.values)?;
        ensure!(
            values.len() == self.outputs.len(),
            "backend returned an unexpected number of outputs"
        );
        Ok(SessionOutputs(values, &self.outputs))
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
        "expected {:?}, got {:?}",
        input.shape(),
        x.shape()
    );
    Ok(())
}

fn pack(
    inputs: &[Outlet],
    feeds: &[(Option<&str>, TensorRef<'_>)],
    mut packed: &mut [f32],
) -> Result<()> {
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
        let (dst, rest) = packed.split_at_mut(input.shape().iter().product());
        packed = rest;
        match (&x.data, input.is_i64()) {
            (InputData::Float(data), false) => dst.copy_from_slice(data),
            (InputData::Int64(data), true) => {
                for (out, &v) in dst.iter_mut().zip(*data) {
                    let f = v as f32;
                    ensure!(
                        f as i128 == i128::from(v),
                        "INT64 value {v} cannot be represented exactly"
                    );
                    *out = f;
                }
            }
            _ => anyhow::bail!("wrong element type for input {}", input.name()),
        }
    }
    Ok(())
}

pub struct SessionOutputs<'a>(&'a [Tensor], &'a [Outlet]);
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
        let width = self.0.inputs[0].shape().iter().product();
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
