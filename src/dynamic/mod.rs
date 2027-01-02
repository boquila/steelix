//! Data-dependent graphs. Resolve names and last uses once, but compute extents
//! from the current input. Shape arithmetic must never round through FP32.
mod attention;
mod conv;
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda;
#[cfg(any(
    feature = "wgpu",
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
mod encoding;
mod gather;
#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
mod index;
mod lstm;
mod math;
mod ops;
mod reduce;
mod rotary;
mod scratch;
mod stft;
use scratch::{Element, Scratch};
use smallvec::{SmallVec, smallvec};
type Shape = SmallVec<[usize; 8]>;
type Results = SmallVec<[Value; 4]>;
#[cfg(test)]
mod tests;

use crate::{
    Result,
    backend::{DynamicDevice, Executable, MAX_ELEMENTS},
    cpu::Dispatch,
    onnx::{self, Graph, Model, Node},
    value::{ElementType, Outlet, OutputData, Tensor},
};
use anyhow::{Context, bail, ensure};
use std::{collections::HashMap, sync::Arc};

pub(crate) fn required(model: &Model) -> bool {
    model.graph.as_ref().is_some_and(|g| {
        g.nodes.iter().any(|n| {
            matches!(
                n.op.as_str(),
                "Unique" | "NonZero" | "ScatterElements" | "Loop" | "LSTM"
            )
        })
    })
}

#[derive(Clone, Debug)]
enum Data {
    Missing,
    F(Arc<Vec<f32>>),
    I(Arc<Vec<i64>>),
    D(Arc<Vec<f64>>),
    B(Arc<Vec<bool>>),
}

#[derive(Clone, Debug)]
struct Value {
    shape: Shape,
    data: Data,
}

impl Value {
    fn new(shape: impl Into<Shape>, data: impl Into<Data>) -> Self {
        Self {
            shape: shape.into(),
            data: data.into(),
        }
    }
    fn len(&self) -> usize {
        match &self.data {
            Data::Missing => 0,
            Data::F(v) => v.len(),
            Data::I(v) => v.len(),
            Data::D(v) => v.len(),
            Data::B(v) => v.len(),
        }
    }
    fn ints(&self) -> Result<&[i64]> {
        match &self.data {
            Data::I(v) => Ok(v),
            _ => bail!("expected integer tensor"),
        }
    }
    fn floats(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F(v) => Ok(v),
            _ => bail!("expected FP32 tensor"),
        }
    }
    fn int(&self) -> Result<i64> {
        let &[i] = self.ints()? else {
            bail!("expected one integer")
        };
        Ok(i)
    }
    fn condition(&self) -> Result<bool> {
        if let Data::B(v) = &self.data
            && v.len() == 1
        {
            return Ok(v[0]);
        }
        bail!("expected one boolean")
    }
    fn constant(t: onnx::Tensor) -> Result<Self> {
        let shape = dimensions(&t.dims)?;
        let len = size(&shape)?;
        ensure!(
            t.location == 0 && t.external.is_empty(),
            "expected embedded constant"
        );
        macro_rules! read {
            ($t:ty, $values:expr) => {{
                if t.raw.is_empty() {
                    $values
                } else {
                    let mut data = Vec::<$t>::new();
                    ensure!(
                        len * size_of::<$t>() == t.raw.len(),
                        "invalid constant size"
                    );
                    data.resize(len, Default::default());
                    bytemuck::cast_slice_mut(&mut data).copy_from_slice(&t.raw);
                    data
                }
            }};
        }
        let data: Data = match t.dtype {
            1 => read!(f32, t.floats).into(),
            6 => read!(i32, t.int32_data)
                .into_iter()
                .map(i64::from)
                .collect::<Vec<_>>()
                .into(),
            7 => read!(i64, t.ints).into(),
            9 => if t.raw.is_empty() {
                t.int32_data.iter().map(|&v| v != 0).collect::<Vec<_>>()
            } else {
                t.raw.iter().map(|&v| v != 0).collect::<Vec<_>>()
            }
            .into(),
            11 => read!(f64, t.doubles).into(),
            ty => bail!("unsupported constant type {ty}"),
        };
        let value = Self::new(shape, data);
        ensure!(value.len() == len, "invalid constant length");
        Ok(value)
    }
}

fn attr(node: &Node, key: &str, default: i64) -> i64 {
    node.attrs
        .iter()
        .find(|a| a.name == key)
        .map_or(default, |a| a.i)
}
fn float_attr(n: &Node, key: &str, default: f32) -> f32 {
    n.attrs
        .iter()
        .find(|a| a.name == key)
        .map_or(default, |a| a.f)
}
fn reduction(node: &Node) -> &[u8] {
    node.string("reduction", b"none")
}
fn optional<'a>(x: &[&'a Value], i: usize) -> Option<&'a Value> {
    x.get(i)
        .copied()
        .filter(|v| !matches!(v.data, Data::Missing))
}
fn axis(i: i64, rank: usize) -> Result<usize> {
    let a = usize::try_from(if i < 0 { rank as i64 + i } else { i })?;
    ensure!(a < rank, "axis {i} outside rank {rank}");
    Ok(a)
}
fn dimensions(shape: &[i64]) -> Result<Shape> {
    ensure!(shape.len() <= 8, "rank exceeds eight");
    shape.iter().map(|&i| Ok(usize::try_from(i)?)).collect()
}
fn size(shape: &[usize]) -> Result<usize> {
    ensure!(shape.len() <= 8, "rank exceeds eight");
    let mut len = 1;
    for &d in shape {
        len = d
            .max(1)
            .checked_mul(len)
            .filter(|&n| n <= MAX_ELEMENTS)
            .context("tensor exceeds storage limit")?;
    }
    Ok(if shape.contains(&0) { 0 } else { len })
}

struct Program {
    scratch: Scratch,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    captures: Vec<usize>,
    steps: Vec<Step>,
}
struct Step {
    node: Node,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    release: Vec<usize>,
    body: Option<Program>,
    kernel: math::Kernel,
}

impl Step {
    fn new(node: Node, inputs: Vec<usize>, outputs: Vec<usize>, body: Option<Program>) -> Self {
        Self {
            node,
            inputs,
            outputs,
            body,
            release: vec![],
            kernel: math::Kernel::default(),
        }
    }

    // A nested loop reads its captures at the enclosing Loop step. Track
    // these edges for fusion and storage reuse without changing Loop arity.
    fn reads(&self) -> impl Iterator<Item = &usize> {
        self.inputs
            .iter()
            .chain(self.body.iter().flat_map(|b| &b.captures))
    }
}

#[derive(Default)]
struct Slots {
    values: Vec<Value>,
    constants: Vec<bool>,
    private: Vec<bool>,
}

impl Slots {
    fn add(&mut self, value: Option<Value>) -> usize {
        self.constants.push(value.is_some());
        self.private.push(false);
        self.values
            .push(value.unwrap_or_else(|| Value::new(vec![], Data::Missing)));
        self.values.len() - 1
    }

    // Drop a private source as soon as its packed replacement is ready.
    fn packed(&mut self, source: usize, shape: Shape, data: Vec<f32>) -> usize {
        let weight = Value::new(shape, data);
        if self.private[source] {
            self.values[source] = weight;
            source
        } else {
            self.add(Some(weight))
        }
    }

    fn program(
        &mut self,
        graph: Graph,
        mut names: HashMap<String, usize>,
        cpu: bool,
    ) -> Result<Program> {
        let mut steps = Vec::new();
        let start = self.values.len();
        let mut inputs = Vec::new();
        for input in graph.inputs {
            let id = self.add(None);
            inputs.push(id);
            names.insert(input.name, id);
        }
        let (readers, nested) = onnx::readers(&graph.nodes, &graph.outputs);
        for t in graph.initializers {
            let mut t = t.into_tensor();
            // A graph input with an initializer accepts an explicit override.
            if names.get(&t.name).is_some_and(|id| inputs.contains(id)) {
                continue;
            }
            let name = std::mem::take(&mut t.name);
            let id = self.add(Some(Value::constant(t)?));
            self.private[id] = !nested && readers.get(&name) == Some(&1);
            names.insert(name, id);
        }
        drop(readers);
        for mut node in graph.nodes {
            ensure!(
                node.domain.is_empty() || node.domain == "ai.onnx",
                "unsupported domain {}",
                node.domain
            );
            // ONNX allows optional trailing arguments to be omitted or empty.
            // Interior blanks still identify a specific argument position.
            for names in [&mut node.input, &mut node.output] {
                while names.last().is_some_and(String::is_empty) {
                    names.pop();
                }
            }
            ensure!(!node.output.is_empty(), "missing output");
            if node.op == "Constant" {
                let t = node
                    .attrs
                    .iter_mut()
                    .find(|a| a.name == "value")
                    .and_then(|a| a.t.take())
                    .context("missing Constant tensor")?;
                names.insert(node.output.remove(0), self.add(Some(Value::constant(t)?)));
                continue;
            }
            ensure!(!node.input.is_empty(), "missing input for {}", node.op);
            // After resolving names, only the original arities are needed.
            let mut ids = node
                .input
                .iter_mut()
                .map(std::mem::take)
                .map(|key| {
                    names
                        .get(&key)
                        .copied()
                        .with_context(|| format!("unknown input {key}"))
                })
                .collect::<Result<Vec<_>>>()?;
            if node.op == "ConstantOfShape" {
                ensure!(ids.len() == 1, "invalid ConstantOfShape input");
                if let Some(t) = node
                    .attrs
                    .iter_mut()
                    .find(|a| a.name == "value")
                    .and_then(|a| a.t.take())
                {
                    ids.push(self.add(Some(Value::constant(t)?)));
                }
            }
            let body = if node.op == "Loop" {
                let body = node
                    .attrs
                    .iter_mut()
                    .find(|a| a.name == "body")
                    .and_then(|a| a.g.take())
                    .context("missing loop body")?;
                let n = ids.len();
                ensure!(
                    n >= 2
                        && n == body.inputs.len()
                        && node.output.len() + 2 == n
                        && body.outputs.len() == n - 1,
                    "expected bounded loop without scan outputs"
                );
                Some(self.program(*body, names.clone(), cpu)?)
            } else {
                None
            };
            if node.op == "LSTM" {
                steps.push(lstm::prepare(&node, &mut ids, self)?);
            } else if node.op == "STFT" {
                stft::prepare(&mut ids, self)?;
            }
            math::prepare(&node, &mut ids, self)?;

            let outputs = node
                .output
                .iter_mut()
                .map(|name| {
                    let id = self.add(None);

                    if !name.is_empty() {
                        names.insert(std::mem::take(name), id);
                    }
                    id
                })
                .collect();
            let mut step = Step::new(node, ids, outputs, body);
            if matches!(step.node.op.as_str(), "Conv" | "ConvTranspose") {
                step.kernel.conv =
                    Some(Box::new(conv::prepare(&step.node, &mut step.inputs, self)?));
            }
            steps.push(step);
        }
        let outputs = graph
            .outputs
            .iter()
            .map(|o| names.get(&o.name).copied().context("missing graph output"))
            .collect::<Result<Vec<_>>>()?;
        let mut uses = HashMap::<usize, usize>::new();
        for id in steps.iter().flat_map(Step::reads).chain(&outputs) {
            *uses.entry(*id).or_default() += 1;
        }
        let captures = uses
            .keys()
            .copied()
            .filter(|&id| id < start && !self.constants[id])
            .collect();
        // A WGPU loop runs its entire body in one workgroup.
        if cpu || start == 1 {
            math::fuse_rows(&mut steps, &uses, self);
        }
        if cpu {
            math::fuse(&mut steps, &uses, self);
            index::fuse(&mut steps, &uses, self);
        }
        // A loop body may ignore the condition or a carried input.
        let mut last = HashMap::new();
        if !steps.is_empty() {
            last.extend(inputs.iter().map(|&id| (id, 0)));
        }
        for (i, s) in steps.iter().enumerate() {
            for &id in s.reads().chain(&s.outputs) {
                last.insert(id, i);
            }
        }
        for (id, step) in last {
            if id >= start && !self.constants[id] && !outputs.contains(&id) {
                steps[step].release.push(id);
            }
        }
        Ok(Program {
            inputs,
            outputs,
            captures,
            steps,
            scratch: Scratch::default(),
        })
    }
}

impl Program {
    fn mark_live(&self, live: &mut [bool]) {
        for &id in &self.outputs {
            live[id] = true;
        }
        for step in &self.steps {
            for &id in &step.inputs {
                live[id] = true;
            }
            if let Some(body) = &step.body {
                body.mark_live(live);
            }
        }
    }

    fn run(&mut self, slots: &mut [Value]) -> Result<()> {
        for step in &mut self.steps {
            let results = if let Some(body) = &mut step.body {
                body.iterate(slots, &step.inputs)
            } else {
                let args: SmallVec<[_; 32]> = step.inputs.iter().map(|&id| &slots[id]).collect();
                ops::eval(&step.node, &args, &step.kernel, &mut self.scratch)
            }
            .with_context(|| format!("{} {}", step.node.op, step.node.name))?;
            ensure!(
                results.len() == step.outputs.len(),
                "unexpected result count for {}",
                step.node.op
            );
            for (value, &id) in results.into_iter().zip(&step.outputs) {
                self.scratch.release(&mut slots[id].data);
                slots[id] = value;
            }
            for &id in &step.release {
                self.scratch.release(&mut slots[id].data);
            }
        }
        Ok(())
    }

    fn iterate(&mut self, slots: &mut [Value], ids: &[usize]) -> Result<Results> {
        let count = slots[ids[0]].int()?;
        // A missing condition makes this a counted loop. The body still
        // receives the condition but its result cannot end the loop early.
        let counted = ids[1] == 0;
        let mut condition = if counted {
            let data = self.scratch.copy(&[true]);
            self.scratch.value(Shape::new(), data)
        } else {
            slots[ids[1]].clone()
        };
        let mut carried: Results = ids[2..].iter().map(|&i| slots[i].clone()).collect();
        for i in 0..count {
            if !counted && !condition.condition()? {
                break;
            }
            self.scratch.release(&mut slots[self.inputs[0]].data);
            self.scratch.release(&mut slots[self.inputs[1]].data);
            let counter = self.scratch.copy(&[i]);
            slots[self.inputs[0]] = self.scratch.value(Shape::new(), counter);
            slots[self.inputs[1]] = condition;
            for (&id, value) in self.inputs[2..].iter().zip(carried.drain(..)) {
                self.scratch.release(&mut slots[id].data);
                slots[id] = value;
            }
            self.run(slots)?;
            condition = slots[self.outputs[0]].clone();
            carried.extend(self.outputs[1..].iter().map(|&id| slots[id].clone()));
        }
        Ok(carried)
    }
}

// Outlets use zero for unknown extents. Keep the original distinction
// between an unknown extent and a required empty axis for validation.
struct Port {
    name: String,
    ty: ElementType,
    dims: Vec<Option<usize>>,
}

impl Port {
    fn read(value: &onnx::Value) -> Result<Self> {
        let t = value
            .ty
            .as_ref()
            .and_then(|t| t.tensor.as_ref())
            .context("missing tensor type")?;
        let shape = t.shape.as_ref().context("missing tensor shape")?;
        ensure!(shape.dims.len() <= 8, "rank exceeds eight");
        let dims = shape
            .dims
            .iter()
            .map(|d| d.value.map(usize::try_from).transpose())
            .collect::<std::result::Result<_, _>>()?;
        Ok(Self {
            name: value.name.clone(),
            ty: t.elem.try_into()?,
            dims,
        })
    }

    fn shape(&self) -> Vec<usize> {
        self.dims.iter().map(|d| d.unwrap_or(0)).collect()
    }

    fn accepts(&self, shape: &[usize]) -> bool {
        shape.len() == self.dims.len()
            && self
                .dims
                .iter()
                .zip(shape)
                .all(|(d, &v)| d.is_none_or(|n| n == v))
    }
}

struct Runner {
    program: Program,
    slots: Vec<Value>,
    constants: Vec<bool>,
    inputs: Vec<Outlet>,
    ports: Vec<Port>,
    pool: Dispatch,
}

impl Executable for Runner {
    fn device_name(&self) -> &str {
        "CPU"
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        // The previous output borrow ended before this call. Reuse its
        // buffers during execution, including for large final projections.
        for (&slot, out) in self.program.outputs.iter().zip(outputs.iter_mut()) {
            if !self.constants[slot] && matches!(self.slots[slot].data, Data::F(_)) {
                self.program.scratch.recycle(std::mem::take(&mut out.data));
            }
        }
        let mut words = input;
        let scratch = &mut self.program.scratch;
        for (&slot, port) in self.program.inputs.iter().zip(&self.inputs) {
            let (src, rest) = words.split_at(input_words(port));
            words = rest;
            let shape = Shape::from_slice(port.shape());
            // A feed exposed as an output remains live until the next call.
            scratch.release(&mut self.slots[slot].data);
            self.slots[slot] = if port.is_i64() {
                let mut data = scratch.buffer::<i64>(src.len() / 2);
                bytemuck::cast_slice_mut(&mut data).copy_from_slice(src);
                scratch.value(shape, data)
            } else {
                let data = scratch.copy(src);
                scratch.value(shape, data)
            };
        }
        let mut result = Ok(());
        self.pool
            .infer(|| result = self.program.run(&mut self.slots));
        result?;
        // Check the whole result before publishing any buffers. The padding
        // adapter relies on every declared batch dimension remaining fixed.
        for (&slot, port) in self.program.outputs.iter().zip(&self.ports) {
            let v = &self.slots[slot];
            ensure!(
                port.accepts(&v.shape) && size(&v.shape)? == v.len(),
                "output {} has shape {:?}, expected {:?}",
                port.name,
                v.shape,
                port.dims
            );
            ensure!(
                matches!(
                    (&v.data, port.ty),
                    (Data::F(_), ElementType::Float32) | (Data::I(_), ElementType::Int64)
                ),
                "output {} does not match declared type {:?}",
                port.name,
                port.ty
            );
        }
        for (&slot, out) in self.program.outputs.iter().zip(outputs) {
            let v = &mut self.slots[slot];
            out.shape.clear();
            out.shape.extend_from_slice(&v.shape);
            match &mut v.data {
                Data::F(data) => {
                    if self.constants[slot] {
                        out.data.clone_from(data);
                    } else if let Some(values) = Arc::get_mut(data) {
                        out.data = std::mem::take(values);
                    } else {
                        out.data = self.program.scratch.copy(data);
                    }
                    out.typed = OutputData::Float;
                }
                Data::I(data) => {
                    out.data.clear();
                    out.data.extend(data.iter().map(|&i| i as f32));
                    if let OutputData::Int64(values) = &mut out.typed {
                        values.clone_from(data);
                    } else {
                        out.typed = OutputData::Int64(data.as_ref().clone());
                    }
                }
                _ => unreachable!("output type checked above"),
            };
        }
        Ok(())
    }
}

// Keep integer inputs exact in the shared 32-bit transfer buffer.
pub(crate) fn input_words(port: &Outlet) -> usize {
    port.shape().iter().product::<usize>() * if port.is_i64() { 2 } else { 1 }
}

type Compiled<T> = (Vec<Outlet>, Vec<Outlet>, Box<T>);

struct Imported {
    inputs: Vec<Outlet>,
    outputs: Vec<Outlet>,
    program: Program,
    slots: Slots,
    ports: Vec<Port>,
}

fn import(
    model: Model,
    shape: Option<&[usize]>,
    shapes: &HashMap<String, Vec<usize>>,
    cpu: bool,
) -> Result<Imported> {
    ensure!(
        model
            .opsets
            .iter()
            .any(|s| (s.domain.is_empty() || s.domain == "ai.onnx") && s.version >= 13),
        "expected ONNX opset >= 13"
    );
    let graph = model.graph.context("missing graph")?;
    ensure!(!graph.inputs.is_empty(), "graph has no inputs");
    for name in shapes.keys() {
        ensure!(
            graph.inputs.iter().any(|v| *name == v.name),
            "unknown input shape override {name}"
        );
    }
    let mut inputs = Vec::with_capacity(graph.inputs.len());
    let mut words = 0;
    for (i, input) in graph.inputs.iter().enumerate() {
        let port = Port::read(input)?;
        ensure!(
            !port.name.is_empty() && inputs.iter().all(|v: &Outlet| v.name() != port.name),
            "expected unique nonempty input names"
        );
        let dims = shapes
            .get(&port.name)
            .map(Vec::as_slice)
            .or(if i == 0 { shape } else { None })
            .map(<[usize]>::to_vec)
            .unwrap_or_else(|| port.shape());
        ensure!(
            matches!(port.ty, ElementType::Float32 | ElementType::Int64)
                && port.accepts(&dims)
                && size(&dims)? > 0,
            "specify a concrete FP32 or INT64 input shape for {}",
            port.name
        );
        let outlet = Outlet::typed(port.name, dims, port.ty);
        words += input_words(&outlet);
        ensure!(words <= MAX_ELEMENTS, "inputs exceed storage limit");
        inputs.push(outlet);
    }
    ensure!(!graph.outputs.is_empty(), "graph has no outputs");
    let ports = graph
        .outputs
        .iter()
        .map(Port::read)
        .collect::<Result<Vec<_>>>()?;
    let mut outputs = Vec::with_capacity(ports.len());
    let mut names = std::collections::HashSet::new();
    for port in &ports {
        ensure!(
            !port.name.is_empty() && names.insert(&port.name),
            "expected unique nonempty output names"
        );
        ensure!(
            matches!(port.ty, ElementType::Float32 | ElementType::Int64),
            "unsupported dynamic output type {:?} for {}",
            port.ty,
            port.name
        );
        let dims = port.shape();
        size(&dims)?;
        outputs.push(Outlet::typed(port.name.clone(), dims, port.ty));
    }
    let mut slots = Slots::default();
    slots.add(None);
    let program = slots.program(graph, HashMap::from([(String::new(), 0)]), cpu)?;
    // Transposition and fusion can replace entire weight matrices. Keep
    // only constants the final program or one of its loop bodies reads.
    let mut live = vec![false; slots.values.len()];
    program.mark_live(&mut live);
    for (value, used) in slots.values.iter_mut().zip(live) {
        if !used {
            value.data = Data::Missing;
        }
    }
    Ok(Imported {
        inputs,
        outputs,
        program,
        slots,
        ports,
    })
}

#[cfg(all(feature = "wgpu", target_family = "wasm"))]
pub(crate) fn compile_webgpu(
    model: Model,
    shape: Option<&[usize]>,
    shapes: &HashMap<String, Vec<usize>>,
    context: crate::gpu::DeviceContext,
) -> Result<Compiled<gpu::Gpu>> {
    let Imported {
        inputs,
        outputs,
        program,
        slots,
        ports,
    } = import(model, shape, shapes, false)?;
    let gpu = gpu::compile(context, program, slots.values, &inputs, ports)?;
    Ok((inputs, outputs, gpu))
}

pub(crate) fn compile(
    model: Model,
    shape: Option<&[usize]>,
    shapes: &HashMap<String, Vec<usize>>,
    device: DynamicDevice,
) -> Result<Compiled<dyn Executable>> {
    let Imported {
        inputs,
        outputs,
        program,
        slots,
        ports,
    } = import(
        model,
        shape,
        shapes,
        matches!(device, DynamicDevice::Cpu(_)),
    )?;
    let exec: Box<dyn Executable> = match device {
        DynamicDevice::Cpu(threads) => {
            #[cfg(target_family = "wasm")]
            ensure!(threads <= 1, "browser CPU supports one thread");
            Box::new(Runner {
                program,
                slots: slots.values,
                constants: slots.constants,
                inputs: inputs.clone(),
                ports,
                #[cfg(not(target_family = "wasm"))]
                pool: Dispatch::new(crate::cpu::pool(threads)?),
                #[cfg(target_family = "wasm")]
                pool: Dispatch,
            })
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        DynamicDevice::Cuda(context) => {
            cuda::compile(context, program, slots.values, &inputs, ports)?
        }
        #[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
        DynamicDevice::Gpu(context) => {
            gpu::compile(context.into_parts(), program, slots.values, &inputs, ports)?
        }
    };
    Ok((inputs, outputs, exec))
}
