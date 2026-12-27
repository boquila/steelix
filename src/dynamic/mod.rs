//! Data-dependent graphs. Resolve names and last uses once, but compute extents
//! from the current input. Shape arithmetic must never round through FP32.
mod attention;
mod gather;
#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
mod gpu_attention;
mod index;
mod math;
mod ops;
mod reduce;
mod rotary;
#[cfg(test)]
mod tests;

use crate::{
    Result,
    backend::{DynamicDevice, Executable, MAX_ELEMENTS, Plan},
    onnx::{self, Graph, Model, Node},
    value::{ElementType, Outlet, OutputData, Tensor},
};
use anyhow::{Context, bail, ensure};
use std::{collections::HashMap, sync::Arc};

pub(crate) struct Accelerator {
    pub name: String,
    pub compile: Box<dyn Fn(Plan) -> Result<Box<dyn Executable>> + Send + Sync>,
}

pub(crate) fn required(model: &Model) -> bool {
    model.graph.as_ref().is_some_and(|g| {
        g.nodes.iter().any(|n| {
            matches!(
                n.op.as_str(),
                "Unique" | "NonZero" | "ScatterElements" | "Loop"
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

macro_rules! storage {
    ($($t:ty => $variant:ident),*) => {$(
        impl From<Vec<$t>> for Data {
            fn from(v: Vec<$t>) -> Data { Data::$variant(Arc::new(v)) }
        }
    )*};
}
storage!(f32 => F, f64 => D, i64 => I, bool => B);

#[derive(Clone, Debug)]
struct Value {
    shape: Vec<usize>,
    data: Data,
}

impl Value {
    fn new(shape: Vec<usize>, data: impl Into<Data>) -> Self {
        Self {
            shape,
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
fn axis(i: i64, rank: usize) -> Result<usize> {
    let a = usize::try_from(if i < 0 { rank as i64 + i } else { i })?;
    ensure!(a < rank, "axis {i} outside rank {rank}");
    Ok(a)
}
fn dimensions(shape: &[i64]) -> Result<Vec<usize>> {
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

// Retain a bounded set of large work buffers between calls. A view can
// share storage until its last reader releases it.
#[derive(Default)]
struct Scratch(Vec<Vec<f32>>);
impl Scratch {
    fn take(&mut self, len: usize) -> Vec<f32> {
        if len >= 16384
            && let Some((i, _)) = self
                .0
                .iter()
                .enumerate()
                .filter(|(_, v)| v.capacity() >= len && v.capacity() <= len * 2)
                .min_by_key(|(_, v)| v.capacity())
        {
            let mut v = self.0.remove(i);
            v.clear();
            v
        } else {
            Vec::with_capacity(len)
        }
    }
    fn buffer(&mut self, len: usize) -> Vec<f32> {
        let mut v = self.take(len);
        v.resize(len, 0.);
        v
    }
    fn release(&mut self, data: &mut Data) {
        if let Data::F(v) = std::mem::replace(data, Data::Missing)
            && v.capacity() >= 16384
            && let Ok(v) = Arc::try_unwrap(v)
        {
            self.recycle(v);
        }
    }
    fn recycle(&mut self, v: Vec<f32>) {
        const MAX_FLOATS: usize = 16 * 1024 * 1024;
        if v.capacity() > MAX_FLOATS {
            return;
        }
        // Recently released outputs also need room. Evict older sizes
        // instead of letting stale buffers pin the entire cache.
        let mut total = v.capacity() + self.0.iter().map(Vec::capacity).sum::<usize>();
        while total > MAX_FLOATS {
            total -= self.0.remove(0).capacity();
        }
        self.0.push(v);
    }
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
    // A nested loop reads its captures at the enclosing Loop step. Track
    // these edges for fusion and storage reuse without changing Loop arity.
    fn reads(&self) -> impl Iterator<Item = &usize> {
        self.inputs
            .iter()
            .chain(self.body.iter().flat_map(|b| &b.captures))
    }
}

struct Slots {
    values: Vec<Value>,
    constants: Vec<bool>,
}

impl Slots {
    fn add(&mut self, value: Option<Value>) -> usize {
        self.constants.push(value.is_some());
        self.values
            .push(value.unwrap_or_else(|| Value::new(vec![], Data::Missing)));
        self.values.len() - 1
    }
    fn program(&mut self, graph: Graph, mut names: HashMap<String, usize>) -> Result<Program> {
        let mut steps = Vec::new();
        let start = self.values.len();
        let mut inputs = Vec::new();
        for input in graph.inputs {
            let id = self.add(None);
            inputs.push(id);
            names.insert(input.name, id);
        }
        for t in graph.initializers {
            let t = t.into_tensor();
            names.insert(t.name.clone(), self.add(Some(Value::constant(t)?)));
        }
        for mut node in graph.nodes {
            ensure!(
                node.domain.is_empty() || node.domain == "ai.onnx",
                "unsupported domain {}",
                node.domain
            );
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
            let mut ids = node
                .input
                .iter()
                .map(|key| {
                    names
                        .get(key)
                        .copied()
                        .with_context(|| format!("unknown input {key}"))
                })
                .collect::<Result<Vec<_>>>()?;
            let body = if node.op == "Loop" {
                let body = node
                    .attrs
                    .iter_mut()
                    .find(|a| a.name == "body")
                    .and_then(|a| a.g.take())
                    .context("missing loop body")?;
                Some(self.program(body, names.clone())?)
            } else {
                None
            };
            let kernel = math::prepare(&mut node, &mut ids, self)?;

            let outputs = node
                .output
                .iter()
                .map(|name| {
                    let id = self.add(None);

                    if !name.is_empty() {
                        names.insert(name.clone(), id);
                    }
                    id
                })
                .collect();
            steps.push(Step {
                node,
                inputs: ids,
                outputs,
                body,
                release: vec![],
                kernel,
            });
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
        math::fuse(&mut steps, &uses, self);
        let mut last = HashMap::new();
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

    fn run(&mut self, slots: &mut [Value], device: Option<&Accelerator>) -> Result<()> {
        for step in &mut self.steps {
            let results = if let Some(body) = &mut step.body {
                body.iterate(slots, &step.inputs, device)
            } else {
                let args: Vec<_> = step.inputs.iter().map(|&id| &slots[id]).collect();
                ops::eval(
                    &step.node,
                    &args,
                    &mut step.kernel,
                    device,
                    &mut self.scratch,
                )
            }
            .with_context(|| format!("{} {}", step.node.op, step.node.name))?;
            ensure!(
                results.len() == step.outputs.len(),
                "unexpected result count for {}",
                step.node.op
            );
            for (value, &id) in results.into_iter().zip(&step.outputs) {
                slots[id] = value;
            }
            for &id in &step.release {
                self.scratch.release(&mut slots[id].data);
            }
        }
        Ok(())
    }

    fn iterate(
        &mut self,
        slots: &mut [Value],
        ids: &[usize],
        device: Option<&Accelerator>,
    ) -> Result<Vec<Value>> {
        ensure!(
            ids.len() >= 2 && self.inputs.len() == ids.len() && self.outputs.len() == ids.len() - 1,
            "expected bounded loop without scan outputs"
        );
        let count = slots[ids[0]].int()?;
        let mut condition = slots[ids[1]].clone();
        let mut carried: Vec<_> = ids[2..].iter().map(|&i| slots[i].clone()).collect();
        for i in 0..count {
            if !condition.condition()? {
                break;
            }
            slots[self.inputs[0]] = Value::new(vec![], vec![i]);
            slots[self.inputs[1]] = condition;
            for (&id, value) in self.inputs[2..].iter().zip(carried.drain(..)) {
                slots[id] = value;
            }
            self.run(slots, device)?;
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
    input: Vec<usize>,
    ports: Vec<Port>,
    device: Option<Accelerator>,
    #[cfg(not(target_family = "wasm"))]
    pool: rayon::ThreadPool,
}

impl Executable for Runner {
    fn device_name(&self) -> &str {
        self.device.as_ref().map_or("CPU", |d| &d.name)
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.slots[self.program.inputs[0]] = Value::new(self.input.clone(), input.to_vec());
        #[cfg(not(target_family = "wasm"))]
        self.pool
            .install(|| self.program.run(&mut self.slots, self.device.as_ref()))?;
        #[cfg(target_family = "wasm")]
        self.program.run(&mut self.slots, None)?;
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
            out.shape.clone_from(&v.shape);
            match &mut v.data {
                Data::F(data) => {
                    // A direct constant can be unique, and a view or loop
                    // result can still share storage with a constant slot.
                    if !self.constants[slot]
                        && let Some(values) = Arc::get_mut(data)
                    {
                        let old = std::mem::replace(&mut out.data, std::mem::take(values));
                        if old.capacity() >= 16384 {
                            self.program.scratch.recycle(old);
                        }
                    } else {
                        out.data.clone_from(data);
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

pub(crate) fn compile(
    model: Model,
    shape: Option<Vec<usize>>,
    shapes: &HashMap<String, Vec<usize>>,
    device: DynamicDevice,
) -> Result<(Outlet, Vec<Outlet>, Box<dyn Executable>)> {
    ensure!(
        model
            .opsets
            .iter()
            .any(|s| (s.domain.is_empty() || s.domain == "ai.onnx") && s.version >= 13),
        "expected ONNX opset >= 13"
    );
    let graph = model.graph.context("missing graph")?;
    let [input] = graph.inputs.as_slice() else {
        bail!("expected a single dynamic input")
    };
    ensure!(
        shapes.keys().all(|k| k == &input.name),
        "unknown input shape override"
    );
    let declared = Port::read(input)?;
    let shape = shapes
        .get(&input.name)
        .cloned()
        .or(shape)
        .unwrap_or_else(|| declared.shape());
    ensure!(
        declared.ty == ElementType::Float32 && declared.accepts(&shape) && size(&shape)? > 0,
        "specify a concrete FP32 input shape for {}",
        input.name
    );
    let input = Outlet::new(input.name.clone(), shape.clone());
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
    let mut slots = Slots {
        values: vec![],
        constants: vec![],
    };
    slots.add(None);
    let mut program = slots.program(graph, HashMap::from([(String::new(), 0)]))?;
    if device.accelerator.is_some() {
        math::group_projections(&mut program.steps, &slots);
    }
    // Transposition and fusion can replace entire weight matrices. Keep
    // only constants the final program or one of its loop bodies reads.
    let mut live = vec![false; slots.values.len()];
    program.mark_live(&mut live);
    for (value, used) in slots.values.iter_mut().zip(live) {
        if !used {
            value.data = Data::Missing;
        }
    }
    #[cfg(target_family = "wasm")]
    ensure!(device.threads <= 1, "browser CPU supports one thread");
    let exec = Runner {
        program,
        slots: slots.values,
        constants: slots.constants,
        input: shape,
        ports,
        device: device.accelerator,
        #[cfg(not(target_family = "wasm"))]
        pool: crate::cpu::pool(device.threads)?,
    };
    Ok((input, outputs, Box::new(exec)))
}
