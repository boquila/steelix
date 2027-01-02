//! Resolve shapes, fold shape arithmetic, fuse activations and choose layouts
//! before handing the graph to any backend.
use crate::{Result, backend::*, onnx::*, value::Outlet};
use anyhow::{Context, bail, ensure};
#[cfg(test)]
use prost::{Message, bytes::Buf};
use std::collections::{HashMap, HashSet};

mod branch;
pub(crate) use branch::{Condition, PathChoice};
mod external;
pub(crate) use external::{SourceFile, Table, Weights, values};
mod fold;
mod inputs;
pub(crate) use inputs::{Check, Lookup};
mod ops;
mod quant;
mod sequence;
type Dims = Vec<usize>;
const MAX_PADDING: usize = 65_536;
#[derive(Clone)]
struct Data {
    id: usize,
    shape: Dims,
    nhwc: bool,
}
struct Builder {
    plan: Plan,
    values: HashMap<String, Data>,
    ints: HashMap<String, Vec<i64>>,
    sequences: HashMap<String, Vec<Data>>,
    stacked: HashSet<String>,
    batch: Option<usize>,
    opset: i64,
    integral: HashSet<String>,
    // Signedness of tensors that store exact bytes in FP32.
    bytes: HashMap<String, bool>,
    packed: HashMap<String, (Data, TableFormat)>,
    private_weights: HashSet<usize>,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    streaming: bool,
    input_extents: HashMap<usize, usize>,
}

fn size(shape: &[usize]) -> Result<usize> {
    let n = shape
        .iter()
        .try_fold(1usize, |x, &y| x.checked_mul(y))
        .context("shape overflow")?;
    ensure!(
        (1..=MAX_ELEMENTS).contains(&n) && shape.len() <= 8,
        "unsupported shape {shape:?}"
    );
    Ok(n)
}
// Even without a payload, strides and partial products must fit.
fn size_allow_empty(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        size(&shape.iter().map(|&n| n.max(1)).collect::<Dims>())?;
        Ok(0)
    } else {
        size(shape)
    }
}
fn axis(a: i64, rank: usize) -> Result<usize> {
    let i = if a < 0 { rank as i64 + a } else { a };
    ensure!((0..rank as i64).contains(&i), "invalid axis {a}");
    Ok(i as usize)
}
fn strides(s: &[usize]) -> Dims {
    let mut v = vec![1; s.len()];
    for i in (1..s.len()).rev() {
        v[i - 1] = v[i] * s[i];
    }
    v
}
// ONNX multidirectional broadcasting aligns trailing axes. A zero
// stride repeats a single value along the corresponding output axis.
fn broadcast<const N: usize>(builder: &Builder, operands: [&Data; N]) -> Result<(Dims, [Dims; N])> {
    let inputs = operands.map(|d| d.shape.as_slice());
    let rank = inputs.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut shape = vec![1; rank];
    for input in inputs {
        for (d, &n) in shape.iter_mut().rev().zip(input.iter().rev()) {
            ensure!(
                n > 0 && (*d == 1 || n == 1 || n == *d),
                "invalid broadcast {inputs:?}"
            );
            *d = n.max(*d);
        }
    }
    size(&shape)?;
    // Expanding a fixed singleton can accidentally align one sample axis
    // with another operand's channels. In that case batch the original
    // single-sample plan instead. Native dynamic shapes keep ONNX semantics.
    if builder.batch.is_some() {
        ensure!(
            operands
                .iter()
                .all(|d| shape[..rank - d.shape.len()].iter().all(|&n| n == 1)
                    || builder.plan.slots[d.id].initial.is_some()),
            "broadcast across samples"
        );
    }
    let strides = inputs.map(|dims| {
        let mut offsets = vec![0; rank];
        let mut stride = 1;
        for (s, &n) in offsets.iter_mut().rev().zip(dims.iter().rev()) {
            if n > 1 {
                *s = stride;
                stride *= n;
            }
        }
        offsets
    });
    Ok((shape, strides))
}
fn dims(s: &[i64]) -> Result<Dims> {
    s.iter().map(|&x| Ok(usize::try_from(x)?)).collect()
}
fn matrix_shape(mut shape: Dims, rhs: &[usize]) -> Result<(Dims, [usize; 3])> {
    let r = shape.len();
    let shared = rhs.len() == 2;
    ensure!(
        r >= 2
            && (shared || r == rhs.len() && shape[..r - 2] == rhs[..r - 2])
            && shape[r - 1] == rhs[rhs.len() - 2],
        "expected matching MatMul batch dimensions"
    );
    let m = if shared {
        size(&shape[..r - 1])?
    } else {
        shape[r - 2]
    };
    let k = shape[r - 1];
    let n = *rhs.last().unwrap();
    shape[r - 1] = n;
    Ok((shape, [m, k, n]))
}
fn four(s: &[usize]) -> Result<[usize; 4]> {
    Ok(s.try_into()?)
}
// Convert ONNX filters to contiguous output channels. Wide input rows
// can evict each other from cache before the next tap is read. Transpose
// those filters one cache line of outputs at a time.
fn pack_filter(weights: &[f32], ic: usize, oc: usize, taps: usize, transposed: bool) -> Vec<f32> {
    let mut packed = vec![0.; crate::arena::weight_capacity(weights.len())];
    packed.truncate(weights.len());
    if transposed {
        for (src, dst) in weights
            .chunks_exact(oc * taps)
            .zip(packed.chunks_exact_mut(oc * taps))
        {
            for q in 0..taps {
                for o in 0..oc {
                    dst[q * oc + o] = src[o * taps + q];
                }
            }
        }
        return packed;
    }
    let stride = ic * taps;
    let block = if stride.is_multiple_of(32) || stride >= 2048 {
        16
    } else {
        oc
    };
    for first in (0..oc).step_by(block) {
        let channels = &weights[first * stride..oc.min(first + block) * stride];
        for q in 0..taps {
            for i in 0..ic {
                let start = (q * ic + i) * oc + first;
                for (value, row) in packed[start..]
                    .iter_mut()
                    .zip(channels.chunks_exact(stride))
                {
                    *value = row[i * taps + q];
                }
            }
        }
    }
    packed
}

#[test]
fn filters_keep_taps_and_partial_panels_in_channel_order() {
    for (ic, oc, taps) in [
        (1, 3, 7),
        (33, 23, 1),
        (32, 47, 9),
        (64, 19, 4),
        (1, 4, 1),
        (3, 21, 256),
    ] {
        let weights: Vec<_> = (0..ic * oc * taps).map(|i| i as f32).collect();
        for transposed in [false, true] {
            let got = pack_filter(&weights, ic, oc, taps, transposed);
            for (j, &value) in got.iter().enumerate() {
                let (outer, o) = (j / oc, j % oc);
                let idx = if transposed {
                    (outer / taps * oc + o) * taps + outer % taps
                } else {
                    (o * ic + outer % ic) * taps + outer / ic
                };
                assert_eq!(weights[idx], value);
            }
        }
    }
}

// A signal is a single row. Keep its ONNX rank outside spatial kernels.
fn nchw(s: &[usize]) -> Result<[usize; 4]> {
    match *s {
        [n, c, w] => Ok([n, c, 1, w]),
        _ => four(s),
    }
}
fn channels_last(s: &[usize]) -> Result<[usize; 4]> {
    let [b, c, h, w] = nchw(s)?;
    Ok([b, h, w, c])
}
fn spatial_axes(rank: usize, to_nhwc: bool) -> &'static [usize] {
    match (rank, to_nhwc) {
        (3, _) => &[0, 2, 1],
        (_, true) => &[0, 2, 3, 1],
        (_, false) => &[0, 3, 1, 2],
    }
}
// Per-channel values can be shared or supplied per sample.
fn channel_stride(x: &Data, bias: &Data) -> Option<usize> {
    if !x.nhwc {
        return None;
    }
    let tail = &[x.shape[1], 1, 1][..x.shape.len() - 1];
    match bias.shape.strip_suffix(tail)? {
        [] | [1] => Some(0),
        [n] if *n == x.shape[0] => Some(x.shape[1]),
        _ => None,
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResizeMode {
    Nearest,
    HalfPixel,
    TorchHalfPixel,
    AlignCorners,
}

impl Node {
    pub(crate) fn resize_mode(&self, integer_scales: bool) -> Result<ResizeMode> {
        ensure!(
            self.attr("axes").is_none()
                && self.int("antialias", 0) == 0
                && self.string("keep_aspect_ratio_policy", b"stretch") == b"stretch",
            "unsupported Resize attributes"
        );
        let mode = self.string("mode", b"nearest");
        let transform = self.string("coordinate_transformation_mode", b"half_pixel");
        let rounding = self.string("nearest_mode", b"round_prefer_floor");
        Ok(match (mode, transform, rounding) {
            (b"nearest", b"asymmetric", b"floor") => ResizeMode::Nearest,
            // For integer k >= 1, floor((i + 0.5) / k) == i / k. Rounding
            // (i + 0.5) / k - 0.5 gives the same index with no ties.
            (b"nearest", b"tf_half_pixel_for_nn", b"floor")
            | (
                b"nearest",
                b"half_pixel" | b"pytorch_half_pixel",
                b"round_prefer_floor" | b"round_prefer_ceil",
            ) if integer_scales => ResizeMode::Nearest,
            (b"linear", b"half_pixel", _) => ResizeMode::HalfPixel,
            (b"linear", b"pytorch_half_pixel", _) => ResizeMode::TorchHalfPixel,
            (b"linear", b"align_corners", _) => ResizeMode::AlignCorners,
            _ => bail!("unsupported Resize mode or coordinate transform"),
        })
    }

    // Older schemas can store parameters in attributes that later became
    // inputs. Check the subset before fusing or skipping any nodes.
    fn legacy(&self, opset: i64) -> bool {
        let keys: &[&str] = match (self.op.as_str(), self.input.len()) {
            ("Add" | "Sub" | "Mul" | "Div" | "Pow" | "MatMul" | "Reshape", 2)
            | ("Identity" | "Shape" | "Sqrt" | "Relu" | "Sigmoid" | "GlobalAveragePool", 1) => &[],
            ("Constant", 0) => &["value"],
            ("HardSigmoid", 1) => &["alpha", "beta"],
            ("Softmax", 1) => &["axis"],
            ("Concat", 1..) if self.attr("axis").is_some() => &["axis"],
            ("Transpose", 1) => &["perm"],
            ("Squeeze" | "Unsqueeze", 1)
                if self.attr("axes").is_some_and(|a| !a.ints.is_empty()) =>
            {
                &["axes"]
            }
            ("ReduceMean", 1) => &["axes", "keepdims"],
            ("Slice", 1) if opset < 10 => &["axes", "starts", "ends"],
            ("Slice", 3..=5) if opset == 10 => &[],
            ("Conv", 2 | 3) => &["dilations", "group", "kernel_shape", "pads", "strides"],
            ("AveragePool", 1) if self.list("pads", &[0; 4]) == [0; 4] => {
                &["kernel_shape", "strides", "pads", "count_include_pad"]
            }
            _ => return false,
        };
        self.output.len() == 1
            && self.attrs.len() <= keys.len()
            && self.attrs.iter().enumerate().all(|(i, a)| {
                keys.contains(&a.name.as_str()) && !self.attrs[..i].iter().any(|b| b.name == a.name)
            })
    }

    pub(crate) fn attr(&self, key: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| a.name == key)
    }
    fn int(&self, key: &str, default: i64) -> i64 {
        self.attr(key).map_or(default, |a| a.i)
    }
    fn list(&self, key: &str, default: &[i64]) -> Vec<i64> {
        self.attr(key)
            .map_or_else(|| default.to_vec(), |a| a.ints.clone())
    }
    pub(crate) fn string<'a>(&'a self, key: &str, default: &'a [u8]) -> &'a [u8] {
        self.attr(key).map_or(default, |a| &a.s)
    }
    fn arg(&self, i: usize) -> Result<&str> {
        self.input
            .get(i)
            .map(String::as_str)
            .context("missing input")
    }
}

#[cfg(test)]
pub fn load(bytes: &[u8], shape: Option<Dims>) -> Result<(Plan, Outlet, Vec<Outlet>)> {
    let (plan, input, outputs) = load_batch(bytes, shape, None)?;
    Ok((
        ImportedPlan(plan).finish()?,
        input.into_iter().next().unwrap(),
        outputs,
    ))
}

#[cfg(test)]
pub fn load_batch(
    bytes: impl Buf,
    shape: Option<Dims>,
    batch: Option<usize>,
) -> Result<(Plan, Vec<Outlet>, Vec<Outlet>)> {
    let Loaded {
        plan,
        inputs,
        outputs,
        ..
    } = load_from(
        Model::decode(bytes)?,
        shape,
        batch.map(|n| (n, n)),
        None,
        &HashMap::new(),
        &mut PathChoice::default(),
    )?;
    Ok((plan, inputs, outputs))
}

pub(crate) struct Loaded {
    pub weights: Vec<(usize, usize)>,
    pub plan: Plan,
    pub conditional: bool,
    pub specialized: bool,
    pub inputs: Vec<Outlet>,
    pub outputs: Vec<Outlet>,
    pub lookups: Vec<Lookup>,
    pub checks: Vec<Check>,
}

// Only the initial load owns a reader. A resize sees resolved tensors and
// shared lookup tables, even after the caller has discarded the source.
pub(crate) struct Opening<'a> {
    files: external::Files<'a>,
    source: Option<Box<crate::session::BatchModel>>,
}

impl<'a> Opening<'a> {
    pub fn new(
        weights: Option<Weights<'a>>,
        source: Option<Box<crate::session::BatchModel>>,
    ) -> Result<Self> {
        Ok(Self {
            files: external::Files::new(weights)?,
            source,
        })
    }

    pub fn finish(
        mut self,
        state: &crate::backend::BatchState,
        resizable: bool,
    ) -> Result<Option<Box<crate::session::BatchModel>>> {
        fn resolve(g: &mut Graph, files: &mut external::Files<'_>, nested: bool) -> Result<()> {
            for w in &mut g.initializers {
                if w.resident
                    || w.table.is_some()
                    || w.tensor.location == 0 && w.tensor.external.is_empty()
                {
                    continue;
                }
                let t = &mut w.tensor;
                // An unavailable If arm stays unavailable without preventing
                // the other arm from running.
                match files.resolve(t, false) {
                    Ok(_) => {
                        t.location = 0;
                        t.external.clear();
                    }
                    Err(_) if nested => continue,
                    Err(error) => return Err(error).with_context(|| t.name.clone()),
                }
            }
            for inner in g
                .nodes
                .iter_mut()
                .flat_map(|n| &mut n.attrs)
                .filter_map(|a| a.g.as_deref_mut())
            {
                resolve(inner, files, true)?;
            }
            Ok(())
        }
        let mut source = self.source.filter(|_| resizable);
        if let Some(source) = &mut source {
            source.release(state);
            resolve(source.graph(), &mut self.files, false)?;
        }
        self.files.verify()?;
        Ok(source)
    }
}

fn index_inputs<'a>(inputs: &'a [Value], initializers: &[Initializer]) -> HashSet<&'a str> {
    inputs
        .iter()
        .filter(|v| {
            v.ty.as_ref()
                .and_then(|ty| ty.tensor.as_ref())
                .is_some_and(|ty| matches!(ty.elem, 6 | 7))
                && !initializers.iter().any(|w| w.name() == v.name)
        })
        .map(|v| v.name.as_str())
        .collect()
}

fn gather<'a>(g: &'a Graph, indices: &HashSet<&str>, name: &str) -> Option<&'a Node> {
    if g.inputs.iter().any(|v| v.name == name) {
        return None;
    }
    g.nodes.iter().find(|node| {
        node.op == "Gather"
            && node.input.len() == 2
            && node.input[0] == name
            && node.output.len() == 1
            && matches!(node.int("axis", 0), 0 | -2)
            && indices.contains(node.input[1].as_str())
    })
}

pub(crate) fn graph_readers(g: &Graph) -> (HashMap<&String, usize>, bool) {
    let (mut uses, has_subgraphs) = readers(&g.nodes, &g.outputs);
    if has_subgraphs {
        branch::count_captures(g, &mut uses);
    }
    (uses, has_subgraphs)
}

pub(crate) fn load_from(
    m: Model,
    shape: Option<Dims>,
    batch: Option<(usize, usize)>,
    mut opening: Option<&mut Opening<'_>>,
    named: &HashMap<String, Dims>,
    choice: &mut PathChoice,
) -> Result<Loaded> {
    let opset = m
        .opsets
        .iter()
        .find(|o| o.domain.is_empty() || o.domain == "ai.onnx")
        .context("missing ONNX opset")?
        .version;
    ensure!(opset >= 7, "requires ONNX opset >= 7");
    let mut g = m.graph.context("missing ONNX graph")?;
    let inlined = branch::inline(&mut g, choice.taken)?;
    if opset < 11 {
        for n in &g.nodes {
            ensure!(
                n.legacy(opset),
                "unsupported {} signature in ONNX opset {opset}",
                n.op
            );
        }
    }
    let mut b = Builder {
        plan: Plan {
            slots: vec![],
            steps: vec![],
            input: 0,
            outputs: vec![],
            input_shape: vec![],
            output_shapes: vec![],
        },
        values: HashMap::new(),
        ints: HashMap::new(),
        sequences: HashMap::new(),
        stacked: HashSet::new(),
        batch: None,
        opset,
        integral: HashSet::new(),
        bytes: HashMap::new(),
        packed: HashMap::new(),
        private_weights: HashSet::new(),
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        streaming: false,
        input_extents: HashMap::new(),
    };
    let initializers = std::mem::take(&mut g.initializers);
    let (uses, has_subgraphs) = graph_readers(&g);
    let mut skip = HashSet::new();
    let mut empty = external::Files::new(None)?;
    let (files, mut source) = match opening.as_mut() {
        Some(open) => (&mut open.files, open.source.as_deref_mut()),
        None => (&mut empty, None),
    };
    let mut tables = Vec::new();
    let index_feeds = index_inputs(&g.inputs, &initializers);
    let mut sources = HashMap::new();
    let mut candidates = HashMap::new();
    let mut scales = HashMap::new();
    for (index, mut initializer) in initializers.into_iter().enumerate() {
        let resident = initializer.resident;
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        let resident = if let Some(slot) = &initializer.cuda_slot {
            b.streaming = true;
            ensure!(
                slot.set(b.plan.slots.len()).is_ok(),
                "duplicate CUDA matrix slot"
            );
            true
        } else {
            resident
        };
        if resident {
            // An empty constant with a nonzero logical length is already
            // on the device. It is still shared across independent samples.
            let folded = std::mem::take(&mut initializer.scales);
            let packed = initializer.packed;
            let t = initializer.into_tensor();
            let shape = dims(&t.dims)?;
            let len = size(&shape)?;
            let id = b.buffer(Vec::new());
            b.plan.slots[id].size = len;
            if let Some((format, words)) = packed {
                b.plan.slots[id].size = words;
                let data = Data {
                    id,
                    shape,
                    nhwc: false,
                };
                match format {
                    TableFormat::Half { .. } => {
                        // The projection and the lookup share the same panels.
                        let transpose = g
                            .nodes
                            .iter()
                            .find(|n| n.op == "Transpose" && n.input.first() == Some(&t.name))
                            .context(crate::backend::Repack)?;
                        let alias = &transpose.output[0];
                        b.packed.insert(alias.clone(), (data.clone(), format));
                        skip.insert(alias);
                        candidates.insert(id, index);
                    }
                    TableFormat::Byte { signed } if data.shape.len() == 2 => {
                        b.integral.insert(t.name.clone());
                        b.bytes.insert(t.name.clone(), signed);
                    }
                    TableFormat::Byte { .. } => {}
                }
                b.packed.insert(t.name, (data, format));
                sources.insert(id, index);
                continue;
            }
            if !folded.is_empty() {
                scales.insert(id, folded);
            }
            if !has_subgraphs && inlined.is_none() {
                sources.insert(id, index);
            }
            b.values.insert(
                t.name,
                Data {
                    id,
                    shape,
                    nhwc: false,
                },
            );
            continue;
        }
        let shared = initializer.table.take();
        let mut t = initializer.into_tensor();
        let name = std::mem::take(&mut t.name);
        // Only lift a gather when the table is exclusively indexed by one
        // graph input. An If can select a different table for the same input.
        let gather = if !has_subgraphs
            && inlined.is_none()
            && (t.location == 1 && t.dtype == 1 || matches!(t.dtype, 2 | 3))
            && t.dims.len() == 2
            && uses.get(&name) == Some(&1)
        {
            gather(&g, &index_feeds, &name)
        } else {
            None
        };
        let float_lookup = gather.is_some() && t.dtype == 1;
        let table = if shared.is_some() {
            shared
        } else {
            files
                .resolve(&mut t, float_lookup)
                .with_context(|| name.clone())?
                .map(std::sync::Arc::new)
        };
        if let Some(node) = gather {
            let table = if let Some(table) = table {
                table
            } else {
                std::sync::Arc::new(external::Table::bytes(t)?)
            };
            if let Some(source) = &mut source {
                let initializer = &mut source.graph().initializers[index];
                initializer.table = Some(table.clone());
                initializer.tensor.raw = Default::default();
                initializer.tensor.int32_data = Vec::new();
            }
            tables.push((node, table));
        } else if t.dtype == 2
            && !has_subgraphs
            && uses.get(&name) == Some(&1)
            && !g.inputs.iter().any(|v| v.name == name)
            && g.nodes
                .iter()
                .any(|n| n.op == "MatMulNBits" && n.input.get(1) == Some(&name))
        {
            // The input is already bit-packed. Do not expand each byte to FP32.
            let shape = dims(&t.dims)?;
            let bytes = quant::bytes(t, size(&shape)?)?;
            let data = b.packed_blocks(&bytes, shape)?;
            b.packed
                .insert(name.clone(), (data, TableFormat::Byte { signed: false }));
        } else if !has_subgraphs
            && let Some(data) = b.table(&name, &mut t, &g.nodes, &uses, &mut skip)?
        {
            b.packed.insert(name.clone(), data);
        } else {
            let float = t.dtype == 1;
            b.constant(&name, t).with_context(|| name.clone())?;
            if float && !has_subgraphs && inlined.is_none() {
                sources.insert(b.values[&name].id, index);
            }
            continue;
        }
        if inlined.is_none()
            && !has_subgraphs
            && let Some((data, format)) = b.packed.get(&name)
        {
            sources.insert(data.id, index);
            if matches!(format, TableFormat::Half { .. })
                && !g.inputs.iter().any(|v| v.name == name)
            {
                candidates.insert(data.id, index);
            }
            if let Some(source) = &mut source {
                let weight = &mut source.graph().initializers[index];
                weight.packed = Some((*format, b.plan.slots[data.id].size));
                // Drop the original bytes while the device is still opening.
                // Restore them from the input only if the backend declines reuse.
                if weight.raw_span.is_some() {
                    weight.tensor.raw = Default::default();
                }
            }
        }
    }
    let (inputs, lookups) = b.inputs(&g.inputs, shape, named, batch, tables, &mut skip)?;
    if let Some(ref flag) = inlined {
        choice.set(b.input_condition(flag, &inputs)?)?;
    }
    let mut activations = HashMap::new();
    let producers: HashMap<_, _> = g
        .nodes
        .iter()
        .filter_map(|n| Some((n.output.first()?, n)))
        .collect();
    let extensions = m
        .opsets
        .iter()
        .any(|o| o.domain == "com.microsoft" && o.version == 1);
    for n in &g.nodes {
        let contributed = matches!(
            n.op.as_str(),
            "MultiHeadAttention"
                | "GroupQueryAttention"
                | "RotaryEmbedding"
                | "SkipSimplifiedLayerNormalization"
                | "MatMulNBits"
        );
        ensure!(
            if contributed {
                extensions && n.domain == "com.microsoft"
            } else {
                n.domain.is_empty() || n.domain == "ai.onnx"
            },
            "unsupported domain {}",
            n.domain
        );
        ensure!(
            n.output.first().is_some_and(|s| !s.is_empty())
                && (matches!(
                    n.op.as_str(),
                    "Split"
                        | "TopK"
                        | "DynamicQuantizeLinear"
                        | "If"
                        | "SkipSimplifiedLayerNormalization"
                        | "GroupQueryAttention"
                ) || n.output[1..].iter().all(String::is_empty)),
            "unsupported outputs for {}",
            n.op
        );
        // Before lowering, the only static values are direct initializers.
        // Count graph outputs as uses and exclude subgraph captures. An
        // Identity or reshape can later give a single slot several names.
        if !has_subgraphs {
            let operands: &[usize] = match n.op.as_str() {
                "MatMul" | "Gemm" | "Conv" => &[1],
                "Gather"
                    if n.input
                        .get(1)
                        .is_some_and(|key| index_feeds.contains(key.as_str())) =>
                {
                    &[0]
                }
                "MatMulNBits" => &[1, 2],
                "MatMulInteger" if b.fixed_quantization(n, &producers) => &[1],
                _ => &[],
            };
            for &i in operands {
                if let Some(key) = n.input.get(i)
                    && uses.get(key) == Some(&1)
                    && !g.inputs.iter().any(|v| &v.name == key)
                    && let Some(data) = b
                        .values
                        .get(key)
                        .or_else(|| b.packed.get(key).map(|p| &p.0))
                    && let Some(&id) = sources.get(&data.id)
                    && b.plan.slots[data.id].initial.is_some()
                {
                    candidates.insert(data.id, id);
                }
            }
            let weight = match n.op.as_str() {
                "Conv" | "ConvTranspose" | "Gemm" => n.input.get(1),
                "Transpose" => n.input.first(),
                _ => None,
            };
            if let Some(key) = weight
                && uses.get(key) == Some(&1)
                && let Some(data) = b.values.get(key)
                && b.plan.slots[data.id].initial.is_some()
            {
                b.private_weights.insert(data.id);
            }
        }
        if n.op == "Mul" && n.input.len() == 2 {
            for i in 0..2 {
                let (x, s) = (&n.input[i], &n.input[1 - i]);
                if uses.get(x) == Some(&2)
                    && uses.get(s) == Some(&1)
                    && producers.get(x).is_some_and(|p| p.op == "Conv")
                    && producers
                        .get(s)
                        .is_some_and(|p| p.op == "Sigmoid" && p.input.first() == Some(x))
                {
                    activations.insert(x, n);
                    skip.insert(s);
                    skip.insert(&n.output[0]);
                }
            }
        }
    }
    // Some exporters decompose sigmoid into four operators. Match the
    // scalar constants and every edge, and keep externally observed values.
    let mut unary = HashMap::new();
    let one = |key: &str| {
        b.values
            .get(key)
            .is_some_and(|v| v.shape.is_empty() && b.static_data(v.id).is_ok_and(|s| s == [1.0]))
    };
    for (i, chain) in g.nodes.windows(4).enumerate() {
        let [neg, exp, add, div] = chain else {
            unreachable!()
        };
        if neg.op != "Neg"
            || exp.op != "Exp"
            || add.op != "Add"
            || div.op != "Div"
            || neg.input.len() != 1
            || exp.input != neg.output
            || add.input.len() != 2
            || div.input.len() != 2
            || !one(&add.input[0])
            || add.input[1] != exp.output[0]
            || !one(&div.input[0])
            || div.input[1] != add.output[0]
            || chain[..3]
                .iter()
                .any(|node| uses.get(&node.output[0]) != Some(&1))
        {
            continue;
        }
        let x = &neg.input[0];
        let y = &div.output[0];
        let mut dest = y;
        let mut act = Activation::Sigmoid;
        if let Some(mul) = g.nodes.get(i + 4)
            && mul.op == "Mul"
            && mul.input.len() == 2
            && mul.input[0] == *x
            && mul.input[1] == *y
            && uses.get(y) == Some(&1)
        {
            skip.insert(y);
            dest = &mul.output[0];
            act = Activation::Silu;
        }
        skip.extend(chain[..3].iter().map(|node| &node.output[0]));
        unary.insert(dest, (x, act));
    }
    let mut nodes = g.nodes.iter().peekable();
    while let Some(n) = nodes.next() {
        if n.op == "Concat"
            && uses.get(&n.output[0]) == Some(&1)
            && let Some(next) = nodes.peek()
            && b.stack_sum(n, next, &producers)?
        {
            nodes.next();
            continue;
        }
        // An explicit spatial zero pad can be represented by the next
        // convolution itself. Never remove an observable intermediate.
        if n.op == "Pad"
            && uses.get(&n.output[0]) == Some(&1)
            && let Some(next) = nodes.peek()
            && let Some(conv) = b.padded_conv(n, next)
        {
            b.evaluate(&conv, activations.get(&next.output[0]).copied())
                .with_context(|| format!("padded Conv {}", next.name))?;
            nodes.next();
            continue;
        }
        if let Some(&(input, act)) = unary.get(&n.output[0]) {
            ensure!(
                !b.stacked.contains(input),
                "activation moves the sample axis"
            );
            let x = b.get(input)?;
            let d = b.alloc(x.shape, x.nhwc)?;
            if let Some(values) = &b.plan.slots[x.id].initial {
                let mut out = vec![0.; values.len()];
                crate::cpu::execute(&Op::Unary(act), |_| values, &mut out);
                b.plan.slots[d.id].initial = Some(out);
            } else {
                b.emit(&d, vec![x.id], Op::Unary(act));
            }
            b.values.insert(n.output[0].clone(), d);
            continue;
        }
        if skip.contains(&n.output[0]) {
            continue;
        }
        // Avoid even a logical slot for the full resized tensor.
        let fused = if n.op == "Resize"
            && !has_subgraphs
            && n.string("mode", b"nearest") == b"linear"
            && !b.stacked.contains(n.arg(0)?)
            && uses.get(&n.output[0]) == Some(&1)
            && let Some(next) = nodes.peek()
            && next.op == "ArgMax"
            && next.input.len() == 1
            && next.input == n.output
            && matches!(next.int("axis", 0), 1 | -3)
            && next.int("select_last_index", 0) == 0
            && matches!(next.int("keepdims", 1), 0 | 1)
        {
            nodes.next()
        } else if n.op == "Conv" {
            activations.get(&n.output[0]).copied()
        } else {
            None
        };
        if n.op == "If" && b.plan.slots[b.get(n.arg(0)?)?.id].initial.is_none() {
            choice.set(b.input_condition(n.arg(0)?, &inputs)?)?;
            b.branch(n, choice.taken)?;
        } else {
            b.evaluate(n, fused)
                .with_context(|| format!("{} {}", n.op, n.name))?;
        }
    }
    let mut outputs = vec![];
    for out in g.outputs {
        ensure!(
            !b.stacked.contains(&out.name),
            "output moves the sample axis"
        );
        let d = b.standard(b.get(&out.name)?)?;
        b.plan.outputs.push(d.id);
        b.plan.output_shapes.push(d.shape.clone());
        let element = match out.ty {
            Some(ty) => crate::value::ElementType::try_from(
                ty.tensor.context("expected tensor output")?.elem,
            )
            .with_context(|| format!("output {}", out.name))?,
            None => crate::value::ElementType::Float32,
        };
        outputs.push(Outlet::typed(out.name, d.shape, element));
    }
    ensure!(!outputs.is_empty(), "graph has no outputs");
    simplify(&mut b.plan, &mut scales);
    if let Some(source) = &mut source {
        // A failed attempt may have specialized a different tile size.
        for weight in &mut source.graph().initializers {
            weight.scales.clear();
        }
    }
    // A changed scale must never use a filter packed with another multiplier.
    for (slot, values) in scales {
        if b.plan.slots[slot]
            .initial
            .as_ref()
            .is_some_and(Vec::is_empty)
        {
            ensure!(values.is_empty(), crate::backend::Repack);
        } else if let Some(source) = &mut source
            && let Some(&id) = candidates.get(&slot)
        {
            source.graph().initializers[id].scales = values;
        } else {
            // A previously unpacked filter needs its original data next time.
            candidates.remove(&slot);
        }
    }
    let checks = b.checks(&inputs)?;
    let consumers = b.plan.uses();
    let mut weights = Vec::new();
    for step in &b.plan.steps {
        let (slots, readers) = match step.op {
            Op::MatMul { .. }
            | Op::MaxProjection { .. }
            | Op::Conv(_)
            | Op::PackedMatMulInteger { .. } => (&step.src[1..2], 1),
            Op::MatMulNBits { .. } => (&step.src[1..3], 1),
            Op::Gather { .. }
            | Op::PackedGather {
                format: TableFormat::Byte { .. },
                ..
            } => (&step.src[..1], 1),
            // Only admit the tied table if both readers survived folding.
            Op::HalfProjection { .. } => (&step.src[1..2], 2),
            _ => continue,
        };
        for &slot in slots {
            if consumers[slot] == readers
                && let Some(&id) = candidates.get(&slot)
            {
                weights.push((id, slot));
            }
        }
    }
    if let Some(source) = source
        && inlined.is_none()
        && !has_subgraphs
    {
        // The importer has finished borrowing the graph. Keep its original
        // nodes for later specialization instead of cloning every attribute.
        source.graph().nodes = g.nodes;
    }
    Ok(Loaded {
        weights,
        plan: b.plan,
        conditional: choice.condition.is_some(),
        specialized: b.batch.is_some(),
        inputs,
        outputs,
        lookups,
        checks,
    })
}

/// Apply layout rewrites before specializing the batch or reusing storage.
pub(crate) fn simplify(plan: &mut Plan, scales: &mut HashMap<usize, Vec<u32>>) {
    fold::unpack(plan);
    // Layout rewrites may leave unused gathers or transposes. Walk
    // backward from every observable output, keeping all partial writers.
    let mut live = vec![false; plan.slots.len()];
    for &id in &plan.outputs {
        live[id] = true;
    }
    for s in plan.steps.iter().rev() {
        if live[s.dst] {
            for &id in &s.src {
                live[id] = true;
            }
        }
    }
    plan.steps.retain(|s| live[s.dst]);
    fold::fuse(plan, scales);
}

impl Builder {
    fn get(&self, key: &str) -> Result<Data> {
        self.values
            .get(key)
            .cloned()
            .with_context(|| format!("missing float value {key}"))
    }
    fn integers(&self, key: &str) -> Result<&[i64]> {
        self.ints
            .get(key)
            .map(Vec::as_slice)
            .with_context(|| format!("expected static integers {key}"))
    }
    fn constant(&mut self, key: &str, t: Tensor) -> Result<()> {
        let shape = dims(&t.dims)?;
        let len = size_allow_empty(&shape)?;
        match t.dtype {
            1..=3 | 9 => {
                let v = if t.dtype != 1 {
                    let signed = t.dtype == 3;
                    if t.dtype != 9 {
                        self.bytes.insert(key.to_owned(), signed);
                    }
                    self.integral.insert(key.to_owned());
                    quant::bytes(t, len)?
                        .iter()
                        .map(|&v| {
                            if signed {
                                f32::from(v as i8)
                            } else {
                                f32::from(v)
                            }
                        })
                        .collect()
                } else if t.raw.is_empty() {
                    t.floats
                } else {
                    ensure!(t.raw.len() == len * 4, "bad float data");
                    t.raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&p| f32::from_le_bytes(p))
                        .collect()
                };
                ensure!(v.len() == len, "bad float count");
                let id = self.buffer(v);
                self.values.insert(
                    key.to_owned(),
                    Data {
                        id,
                        shape,
                        nhwc: false,
                    },
                );
            }
            6 | 7 => {
                let v = if t.dtype == 6 {
                    if t.raw.is_empty() {
                        t.int32_data.into_iter().map(i64::from).collect()
                    } else {
                        ensure!(t.raw.len() == len * 4, "bad int32 data");
                        t.raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&p| i64::from(i32::from_le_bytes(p)))
                            .collect()
                    }
                } else if t.raw.is_empty() {
                    t.ints
                } else {
                    ensure!(t.raw.len() == len * 8, "bad int64 data");
                    t.raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&p| i64::from_le_bytes(p))
                        .collect()
                };
                ensure!(v.len() == len, "bad integer count");
                let id = self.buffer(v.iter().map(|&x| x as f32).collect());
                self.values.insert(
                    key.to_owned(),
                    Data {
                        id,
                        shape,
                        nhwc: false,
                    },
                );
                self.integral.insert(key.to_owned());
                self.ints.insert(key.to_owned(), v);
            }
            other => bail!("unsupported initializer type {other}"),
        }
        Ok(())
    }
    fn buffer(&mut self, v: Vec<f32>) -> usize {
        let id = self.plan.slots.len();
        self.plan.slots.push(Slot {
            size: v.len(),
            initial: Some(v),
        });
        id
    }
    // A private initializer can hold its replacement layout. Reuse its
    // slot and release the old allocation before converting another tensor.
    fn repack(&mut self, id: usize, data: Vec<f32>) -> usize {
        if self.private_weights.remove(&id) {
            self.plan.slots[id].size = data.len();
            self.plan.slots[id].initial = Some(data);
            id
        } else {
            self.buffer(data)
        }
    }
    fn static_data(&self, id: usize) -> Result<&[f32]> {
        self.plan.slots[id]
            .initial
            .as_deref()
            .context("expected constant")
    }
    fn alloc(&mut self, shape: Dims, nhwc: bool) -> Result<Data> {
        let id = self.plan.slots.len();
        self.plan.slots.push(Slot {
            size: size(&shape)?,
            initial: None,
        });
        Ok(Data { id, shape, nhwc })
    }
    fn emit(&mut self, d: &Data, src: Vec<usize>, op: Op) {
        self.plan.steps.push(Step {
            op,
            src,
            dst: d.id,
            len: self.plan.slots[d.id].size,
        });
    }
    fn add(&mut self, lhs: Data, rhs: Data) -> Result<Data> {
        let (shape, [a, b]) = broadcast(self, [&lhs, &rhs])?;
        let d = self.alloc(shape.clone(), false)?;
        self.emit(
            &d,
            vec![lhs.id, rhs.id],
            Op::Binary {
                kind: Binary::Add,
                shape,
                a,
                b,
            },
        );
        Ok(d)
    }
    fn permute(&mut self, x: Data, p: &[usize]) -> Result<Data> {
        let mut sorted = p.to_vec();
        sorted.sort_unstable();
        ensure!(
            sorted == (0..x.shape.len()).collect::<Dims>(),
            "invalid permutation"
        );
        let s = strides(&x.shape);
        let shape: Dims = p.iter().map(|&i| x.shape[i]).collect();
        // Singleton dimensions can move freely without changing the linear storage order.
        if p.iter().copied().filter(|&i| x.shape[i] != 1).is_sorted() {
            size(&shape)?;
            // This is an alias. Its output can have additional consumers.
            self.private_weights.remove(&x.id);
            return Ok(Data {
                id: x.id,
                shape,
                nhwc: false,
            });
        }
        let op = Op::Permute {
            shape: shape.clone(),
            strides: p.iter().map(|&i| s[i]).collect(),
        };
        if let Some(prev) = self.plan.steps.last()
            && prev.dst == x.id
            && fold::inverse(&prev.op, &op)
        {
            // The liveness pass keeps the first transpose if it has
            // another use or is itself a graph output.
            let id = prev.src[0];
            self.private_weights.remove(&id);
            return Ok(Data {
                id,
                shape,
                nhwc: false,
            });
        }
        if let Some(data) = &self.plan.slots[x.id].initial {
            if data.is_empty() && self.plan.slots[x.id].size != 0 {
                // A private Gemm initializer was already transposed.
                ensure!(self.private_weights.remove(&x.id), crate::backend::Repack);
                return Ok(Data {
                    id: x.id,
                    shape,
                    nhwc: false,
                });
            }
            let mut out = vec![0.; size(&shape)?];
            crate::cpu::execute(&op, |_| data, &mut out);
            Ok(Data {
                id: self.repack(x.id, out),
                shape,
                nhwc: false,
            })
        } else {
            let d = self.alloc(shape, false)?;
            self.emit(&d, vec![x.id], op);
            Ok(d)
        }
    }
    // Folded constants may later be read in ONNX order as filters or indices.
    fn live_image(&self, x: &Data) -> bool {
        x.nhwc && self.plan.slots[x.id].initial.is_none()
    }
    fn standard(&mut self, mut x: Data) -> Result<Data> {
        if !x.nhwc {
            return Ok(x);
        }
        x.shape[1..].rotate_left(1);
        let order = spatial_axes(x.shape.len(), false);
        self.permute(x, order)
    }
    fn nhwc(&mut self, x: Data) -> Result<Data> {
        if x.nhwc {
            return Ok(x);
        }
        let shape = x.shape.clone();
        let mut y = self.permute(x, spatial_axes(shape.len(), true))?;
        y.shape = shape;
        y.nhwc = true;
        Ok(y)
    }
    fn lower(&mut self, n: &Node, fused: Option<&Node>) -> Result<()> {
        let name = fused.unwrap_or(n).output[0].clone();
        if n.op == "Constant" {
            return self.constant(
                &name,
                n.attr("value")
                    .and_then(|a| a.t.clone())
                    .context("expected tensor constant")?,
            );
        }
        if !self.packed.is_empty()
            && let Some(data) = self.table_op(n)?
        {
            self.values.insert(name, data);
            return Ok(());
        }
        let x = self.get(n.arg(0)?)?;
        let d = match n.op.as_str() {
            "MatMulNBits" => self.block_product(n, x)?,
            "DynamicQuantizeLinear" | "QuantizeLinear" | "DequantizeLinear" | "MatMulInteger" => {
                self.quant(n, x)?
            }
            "MultiHeadAttention"
            | "GroupQueryAttention"
            | "RotaryEmbedding"
            | "SimplifiedLayerNormalization"
            | "SkipSimplifiedLayerNormalization"
            | "CumSum" => self.sequence(n, x)?,
            "Conv" | "ConvTranspose" | "MaxPool" | "AveragePool" => {
                self.spatial(n, x, fused.is_some())?
            }
            "DepthToSpace" => {
                let [b, c, h, w] = four(&x.shape)?;
                let r = usize::try_from(n.int("blocksize", 0))?;
                ensure!(
                    r > 0 && c > 0 && c.is_multiple_of(r) && (c / r).is_multiple_of(r),
                    "invalid DepthToSpace block size"
                );
                let oc = c / r / r;
                let mut x = self.nhwc(x)?;
                // Split channels into a tile and permute its two axes into H,W.
                let (tail, order) = match n.string("mode", b"DCR") {
                    b"DCR" => ([r, r, oc], [0, 1, 3, 2, 4, 5]),
                    b"CRD" => ([oc, r, r], [0, 1, 4, 2, 5, 3]),
                    _ => bail!("invalid DepthToSpace mode"),
                };
                x.shape = vec![b, h, w];
                x.shape.extend(tail);
                let mut out = self.permute(x, &order)?;
                out.shape = vec![b, oc, h * r, w * r];
                out.nhwc = true;
                out
            }
            "Resize" => {
                ensure!(x.shape.len() == 4, "expected image tensor");
                // [1,B,H,W] and [B,1,H,W] have identical storage. Treat
                // each sample as one image while interpolating its pixels.
                let stacked = self.stacked.contains(n.arg(0)?);
                let mut x = x;
                if stacked {
                    x.shape.swap(0, 1);
                }
                let x = self.nhwc(x)?;
                let mut input = channels_last(&x.shape)?;
                let [b, h, w, c] = input;
                let [oh, ow] = if let Some(key) = n.input.get(3).filter(|k| !k.is_empty()) {
                    let dst = dims(self.integers(key)?)?;
                    // Opset 11 exports can name a zero-length scales
                    // initializer when the output size is explicit.
                    let scales = &n.input[2];
                    let no_scales = scales.is_empty()
                        || !self.integral.contains(scales)
                            && self.get(scales).is_ok_and(|s| {
                                s.shape == [0] && self.static_data(s.id).is_ok_and(<[_]>::is_empty)
                            });
                    ensure!(
                        no_scales
                            && dst.len() == 4
                            && (dst[0] == b
                                || dst[0] == 1
                                    && self.batch == Some(b)
                                    && self.plan.slots[x.id].initial.is_none())
                            && dst[1] == c,
                        "resize sizes"
                    );
                    [dst[2], dst[3]]
                } else {
                    let s = self.static_data(self.get(n.arg(2)?)?.id)?;
                    ensure!(s.len() == 4 && s[..2] == [1., 1.], "spatial scales only");
                    // The kernels derive the scale from the two extents. A
                    // fractional extent would change half-pixel coordinates.
                    let extent = |len: usize, scale: f32| -> Result<usize> {
                        let out = len as f64 * f64::from(scale);
                        ensure!(
                            out.fract() == 0. && (1.0..=MAX_ELEMENTS as f64).contains(&out),
                            "resize extent"
                        );
                        Ok(out as usize)
                    };
                    [extent(h, s[2])?, extent(w, s[3])?]
                };
                ensure!(h > 0 && w > 0 && oh > 0 && ow > 0, "empty resize axis");
                let integer_scales = oh.is_multiple_of(h) && ow.is_multiple_of(w);
                let transform = n.resize_mode(integer_scales)?;
                let linear = transform != ResizeMode::Nearest;
                ensure!(
                    !linear || !self.integral.contains(n.arg(0)?),
                    "linear Resize requires a floating-point input"
                );
                // PyTorch uses coordinate zero, instead of the center, on
                // singleton output axes. Retain the first row or column there.
                let mut src = x.id;
                if transform == ResizeMode::TorchHalfPixel && (oh == 1 && h > 1 || ow == 1 && w > 1)
                {
                    if oh == 1 {
                        input[1] = 1;
                    }
                    if ow == 1 {
                        input[2] = 1;
                    }
                    let cropped = self.alloc(input.to_vec(), false)?;
                    self.emit(
                        &cropped,
                        vec![src],
                        Op::Copy {
                            rows: b * input[1],
                            width: input[2] * c,
                            from: 0,
                            to: 0,
                            src_pitch: h / input[1] * w * c,
                            dst_pitch: input[2] * c,
                        },
                    );
                    src = cropped.id;
                }
                let output = [b, oh, ow, c];
                let d = if let Some(max) = fused {
                    ensure!(c <= (1 << 24) + 1, "ArgMax index exceeds FP32 precision");
                    let shape = if max.int("keepdims", 1) == 0 {
                        vec![b, oh, ow]
                    } else {
                        vec![b, 1, oh, ow]
                    };
                    self.alloc(shape, false)?
                } else if stacked {
                    self.alloc(vec![1, b, oh, ow], false)?
                } else {
                    self.alloc(vec![b, c, oh, ow], true)?
                };
                let op = if linear {
                    ensure!(
                        h.max(w) <= (1 << 24) + 1,
                        "resize coordinates exceed FP32 precision"
                    );
                    if fused.is_some() {
                        Op::UpsampleArgMax {
                            input,
                            output: [b, oh, ow, 1],
                            align_corners: transform == ResizeMode::AlignCorners,
                        }
                    } else if transform == ResizeMode::AlignCorners {
                        Op::UpsampleAligned { input, output }
                    } else {
                        Op::Upsample { input, output }
                    }
                } else {
                    ensure!(
                        integer_scales && oh / h <= 65_536 && ow / w <= 65_536,
                        "expected integer scales"
                    );
                    Op::Resize {
                        input,
                        scale: [oh / h, ow / w],
                    }
                };
                self.emit(&d, vec![src], op);
                d
            }
            "Concat" | "Split" | "Slice" => return self.copy(n, x),
            "Identity" => x,
            "Relu" | "Sigmoid" | "HardSigmoid" | "HardSwish" => {
                let op = match n.op.as_str() {
                    "Relu" => Op::Unary(Activation::Relu),
                    "Sigmoid" => Op::Unary(Activation::Sigmoid),
                    "HardSigmoid" => Op::Map(Map::HardSigmoid(
                        n.attr("alpha").map_or(0.2, |a| a.f),
                        n.attr("beta").map_or(0.5, |a| a.f),
                    )),
                    _ => Op::Map(Map::HardSwish),
                };
                let d = self.alloc(x.shape, x.nhwc)?;
                self.emit(&d, vec![x.id], op);
                d
            }
            "Add" | "Sub" | "Mul" | "Div" | "Max" | "Pow" | "Equal" | "GreaterOrEqual"
            | "Greater" | "Less" | "Mod" | "And" | "Xor" | "PRelu" => {
                ensure!(n.input.len() == 2, "expected two operands");
                let y = self.get(n.arg(1)?)?;
                let channel = channel_stride(&x, &y);
                // A scalar has no spatial order. Keep the image contiguous between
                // convolutions, including when the scalar is the left operand.
                let scalar = |v: &Data, image: &Data| {
                    v.shape.len() <= image.shape.len() && self.plan.slots[v.id].size == 1
                };
                let same = x.nhwc && y.nhwc && x.shape == y.shape
                    || channel.is_some()
                    || self.live_image(&x) && scalar(&y, &x)
                    || self.live_image(&y) && scalar(&x, &y);
                let (x, y) = if same {
                    (x, y)
                } else {
                    (self.standard(x)?, self.standard(y)?)
                };
                let (mut shape, [mut sa, mut sb]) = broadcast(self, [&x, &y])?;
                ensure!(n.op != "PRelu" || shape == x.shape, "slope expands input");
                let d = self.alloc(shape.clone(), same)?;
                if let Some(stride) = channel {
                    let [batch, c, h, w] = nchw(&shape)?;
                    shape = vec![batch, h * w, c];
                    sa = vec![h * w * c, c, 1];
                    sb = vec![stride, 0, 1];
                }
                let kind = match n.op.as_str() {
                    "Add" => Binary::Add,
                    "Sub" => Binary::Sub,
                    "Mul" => Binary::Mul,
                    "Max" => Binary::Max,
                    "PRelu" => Binary::PRelu,
                    "Pow" if self.integral.contains(n.arg(0)?) => Binary::IntPow,
                    "Pow" => Binary::Pow,
                    "Equal" => Binary::Equal,
                    "And" => Binary::And,
                    "Xor" => Binary::Xor,
                    "GreaterOrEqual" => Binary::GreaterEqual,
                    "Greater" => Binary::Greater,
                    "Less" => Binary::Less,
                    "Mod" if n.int("fmod", 0) == 1 => Binary::Fmod,
                    "Mod" => Binary::Mod,
                    "Div" if self.integral.contains(n.arg(0)?) => Binary::IntDiv,
                    _ => Binary::Div,
                };
                self.emit(
                    &d,
                    vec![x.id, y.id],
                    Op::Binary {
                        kind,
                        shape,
                        a: sa,
                        b: sb,
                    },
                );
                d
            }
            "GlobalMaxPool" | "GlobalAveragePool" | "ReduceMean"
                if n.op != "ReduceMean"
                    || x.nhwc
                        && n.list("axes", &[]) == [2, 3][..x.shape.len() - 2]
                        && n.int("keepdims", 1) == 1 =>
            {
                let mut shape = x.shape;
                ensure!(
                    n.input.len() == 1 && shape.len() >= 3,
                    "expected one spatial tensor"
                );
                let width = size(&shape[2..])?;
                // Convolution stores channels together. Once the spatial
                // dimensions collapse, both layouts have the same order.
                let op = if !x.nhwc && n.op == "GlobalAveragePool" {
                    Op::GlobalAveragePool { spatial: width }
                } else {
                    Op::Reduce {
                        kind: if n.op == "GlobalMaxPool" {
                            Reduction::Max
                        } else {
                            Reduction::Mean
                        },
                        width,
                        inner: if x.nhwc { shape[1] } else { 1 },
                    }
                };
                shape[2..].fill(1);
                let d = self.alloc(shape, false)?;
                self.emit(&d, vec![x.id], op);
                d
            }
            "BatchNormalization" => {
                ensure!(
                    n.int("training_mode", 0) == 0,
                    "training mode is unsupported"
                );
                // A rank-two feature matrix already stores contiguous
                // channels. View each row as a single spatial position.
                let (x, input) = if let &[b, c] = x.shape.as_slice() {
                    (x, [b, 1, 1, c])
                } else {
                    let x = self.nhwc(x)?;
                    let input = channels_last(&x.shape)?;
                    (x, input)
                };
                let c = input[3];
                let param = |i| -> Result<&[f32]> {
                    let p = self.get(n.arg(i)?)?;
                    ensure!(p.shape == [c], "expected one value per channel");
                    self.static_data(p.id)
                };
                let (scale, bias, mean, var) = (param(1)?, param(2)?, param(3)?, param(4)?);
                let eps = n.attr("epsilon").map_or(1e-5, |a| a.f);
                let a: Vec<_> = (0..c).map(|i| scale[i] / (var[i] + eps).sqrt()).collect();
                let b = (0..c).map(|i| bias[i] - mean[i] * a[i]).collect();
                let weights = self.buffer(a);
                let bias = self.buffer(b);
                let d = self.alloc(x.shape, x.nhwc)?;
                self.emit(
                    &d,
                    vec![x.id, weights, bias],
                    Op::Conv(Conv {
                        input,
                        output: input,
                        kernel: [1, 1],
                        stride: [1, 1],
                        pad: [0, 0],
                        groups: c,
                        activation: Activation::Identity,
                    }),
                );
                d
            }
            "MatMul" | "Gemm" => {
                let gemm = n.op == "Gemm";
                let mut x = self.standard(x)?;
                let rhs = self.get(n.arg(1)?)?;
                #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
                if self.streaming
                    && self.plan.slots[rhs.id].size != 0
                    && self.plan.slots[rhs.id]
                        .initial
                        .as_ref()
                        .is_some_and(Vec::is_empty)
                {
                    // A constant product folds immediately in evaluate. A
                    // one-hot product may inspect its table in fold::fuse.
                    // Check the actual producer after aliases have resolved.
                    ensure!(
                        !gemm
                            && !rhs.nhwc
                            && self.plan.slots[x.id].initial.is_none()
                            && !self
                                .plan
                                .steps
                                .iter()
                                .rev()
                                .find(|s| s.dst == x.id)
                                .is_some_and(|s| matches!(
                                    s.op,
                                    Op::Binary {
                                        kind: Binary::Equal,
                                        ..
                                    }
                                )),
                        crate::cuda::NeedsHostWeights
                    );
                }
                let mut y = self.standard(rhs)?;
                if gemm {
                    ensure!(
                        x.shape.len() == 2
                            && y.shape.len() == 2
                            && ["alpha", "beta"]
                                .iter()
                                .all(|k| n.attr(k).is_none_or(|a| a.f == 1.)),
                        "Gemm requires rank two and unit alpha/beta"
                    );
                    if n.int("transA", 0) != 0 {
                        x = self.permute(x, &[1, 0])?;
                    }
                    if n.int("transB", 0) != 0 {
                        y = self.permute(y, &[1, 0])?;
                    }
                }
                let (s, [m, k, cols]) = matrix_shape(x.shape, &y.shape)?;
                let d = self.alloc(s, false)?;
                if k == 0 {
                    // The sum over an empty axis is zero, even with a nonempty output.
                    let slot = &mut self.plan.slots[d.id];
                    slot.initial = Some(vec![0.; slot.size]);
                } else {
                    self.emit(&d, vec![x.id, y.id], Op::MatMul { m, k, n: cols });
                }
                if gemm && n.input.len() > 2 && !n.input[2].is_empty() {
                    let bias = self.get(n.arg(2)?)?;
                    ensure!(
                        bias.shape == [cols] || bias.shape == [1, cols],
                        "Gemm requires row bias"
                    );
                    let out = self.alloc(d.shape.clone(), false)?;
                    self.emit(
                        &out,
                        vec![d.id, bias.id],
                        Op::Binary {
                            kind: Binary::Add,
                            shape: d.shape,
                            a: vec![cols, 1],
                            b: vec![0, 1],
                        },
                    );
                    out
                } else {
                    d
                }
            }
            "Transpose" => {
                let p = n
                    .attr("perm")
                    .map_or_else(|| Ok((0..x.shape.len()).rev().collect()), |a| dims(&a.ints))?;
                ensure!(
                    self.batch.is_none()
                        || p.first() == Some(&0)
                        || self.plan.slots[x.id].initial.is_some(),
                    "transpose moves the sample axis"
                );
                // Convolution buffers already store channels last. An
                // explicit ONNX layout change can reuse the same storage.
                if (x.nhwc || x.shape.len() == 4)
                    && self.plan.slots[x.id].initial.is_none()
                    && !self.integral.contains(n.arg(0)?)
                    && p == spatial_axes(x.shape.len(), x.nhwc)
                {
                    Data {
                        id: x.id,
                        shape: p.iter().map(|&i| x.shape[i]).collect(),
                        nhwc: !x.nhwc,
                    }
                } else {
                    let x = self.standard(x)?;
                    let y = self.permute(x, &p)?;
                    // Repacking can reuse the same slot. Preserve the integer
                    // order and low bits even when the FP32 copy rounded them.
                    let input = n.arg(0)?;
                    if let Some(values) = self.ints.get(input) {
                        let s = strides(&self.values[input].shape);
                        let steps: Dims = p.iter().map(|&i| s[i]).collect();
                        let exact = (0..values.len())
                            .map(|i| values[crate::cpu::index(i, &y.shape, &steps)])
                            .collect();
                        self.ints.insert(n.output[0].clone(), exact);
                    }
                    y
                }
            }
            "Softmax" => {
                let i = axis(
                    n.int("axis", if self.opset < 13 { 1 } else { -1 }),
                    x.shape.len(),
                )?;
                ensure!(
                    self.batch.is_none() || i != 0 || self.plan.slots[x.id].initial.is_some(),
                    "softmax across samples"
                );
                let axis = if self.opset < 13 {
                    size(&x.shape[i..])?
                } else {
                    x.shape[i]
                };
                // A channel reduction is contiguous in the convolution layout.
                let x = if self.opset >= 13 && i == 1 && x.shape.len() == 4 {
                    self.nhwc(x)?
                } else {
                    self.standard(x)?
                };
                let inner = if x.nhwc || self.opset < 13 {
                    1
                } else {
                    x.shape[i + 1..].iter().product()
                };
                let d = self.alloc(x.shape, x.nhwc)?;
                self.emit(&d, vec![x.id], Op::Softmax { axis, inner });
                d
            }
            "Reshape" | "Flatten" => {
                let mut x = self.standard(x)?;
                let len = size(&x.shape)?;
                let mut s = vec![];
                if n.op == "Flatten" {
                    let a = n.int("axis", 1);
                    let i = if a == x.shape.len() as i64 {
                        x.shape.len()
                    } else {
                        axis(a, x.shape.len())?
                    };
                    ensure!(
                        self.batch.is_none() || i != 0 || self.plan.slots[x.id].initial.is_some(),
                        "flatten moves the sample axis"
                    );
                    s = vec![x.shape[..i].iter().product(), x.shape[i..].iter().product()];
                } else {
                    let mut infer = None;
                    for (i, &v) in self.integers(n.arg(1)?)?.iter().enumerate() {
                        s.push(match v {
                            -1 => {
                                ensure!(infer.replace(i).is_none(), "multiple inferred dimensions");
                                1
                            }
                            0 if n.int("allowzero", 0) == 0 => {
                                *x.shape.get(i).context("invalid zero dimension")?
                            }
                            _ => usize::try_from(v)?,
                        })
                    }
                    if let Some(batch) = self.batch
                        && self.plan.slots[x.id].initial.is_none()
                        && s.len() >= 2
                        && infer != Some(0)
                        && (s[0] == 1
                            || infer.is_none() && size(&s)?.checked_mul(batch) == Some(len))
                    {
                        s[0] *= batch;
                    }
                    if let Some(i) = infer {
                        s[i] = len / size(&s)?;
                    }
                }
                ensure!(size(&s)? == len, "reshape size mismatch");
                x.shape = s;
                x
            }
            _ => self.extra(n, x)?,
        };
        self.values.insert(name, d);
        Ok(())
    }
    fn copy(&mut self, n: &Node, mut x: Data) -> Result<()> {
        let rank = x.shape.len();
        let mut start = 0;
        let mut stop = 0;
        let ax = if n.op == "Slice" {
            let one = |i, key| -> Result<i64> {
                let v = if self.opset < 10 {
                    n.attr(key)
                        .context("missing slice attribute")?
                        .ints
                        .as_slice()
                } else {
                    self.integers(n.arg(i)?)?
                };
                ensure!(v.len() == 1, "only one sliced axis supported");
                Ok(v[0])
            };
            ensure!(
                n.input.len() < 5 || n.input[4].is_empty() || one(4, "steps")? == 1,
                "unsupported slice step"
            );
            let a = axis(
                if self.opset < 10 && n.attr("axes").is_some()
                    || n.input.len() > 3 && !n.input[3].is_empty()
                {
                    one(3, "axes")?
                } else {
                    ensure!(
                        self.opset >= 11 || rank == 1,
                        "expected explicit legacy slice axis"
                    );
                    0
                },
                rank,
            )?;
            let len = x.shape[a] as i64;
            let bound = |i: i64| if i < 0 { (i + len).max(0) } else { i.min(len) } as usize;
            start = bound(one(1, "starts")?);
            stop = bound(one(2, "ends")?);
            if start >= stop && self.plan.slots[x.id].initial.is_some() {
                let mut shape = x.shape;
                shape[a] = 0;
                let id = self.buffer(vec![]);
                self.values.insert(
                    n.output[0].clone(),
                    Data {
                        id,
                        shape,
                        nhwc: false,
                    },
                );
                return Ok(());
            }
            ensure!(start < stop, "empty slice {start}..{stop} of {:?}", x.shape);
            a
        } else {
            axis(n.int("axis", 0), rank)?
        };
        let concat = n.op == "Concat";
        if self.batch.is_some() && ax == 0 && self.plan.slots[x.id].initial.is_none() {
            ensure!(
                concat && n.input.iter().all(|v| self.stacked.contains(v)),
                "copy across samples"
            );
            self.stacked.insert(n.output[0].clone());
        }
        let mut inputs = if concat {
            n.input
                .iter()
                .map(|k| self.get(k))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![x.clone()]
        };
        if inputs.iter().any(|d| d.nhwc != x.nhwc) {
            for d in &mut inputs {
                *d = self.standard(d.clone())?;
            }
            x = inputs[0].clone();
        }
        // A channel concat of planar images copies one row per sample.
        // A constant with a singleton batch supplies the same row each time.
        let mut shared_rows = false;
        if let Some(batch) = self.batch
            && concat
            && ax == 1
            && rank == 4
            && !x.nhwc
        {
            for (key, d) in n.input.iter().zip(&mut inputs) {
                if self.stacked.contains(key) {
                    ensure!(
                        d.shape.starts_with(&[1, batch]),
                        "expected one plane per sample"
                    );
                    d.shape.swap(0, 1);
                }
                shared_rows |=
                    self.plan.slots[d.id].initial.is_none() && d.shape.first() == Some(&batch);
            }
            if shared_rows {
                x = inputs[0].clone();
                x.shape[0] = batch;
            }
        }
        let lengths = match n.op.as_str() {
            "Concat" => {
                for d in &inputs {
                    let shared = shared_rows && self.plan.slots[d.id].initial.is_some();
                    ensure!(
                        d.shape.len() == rank
                            && (0..rank).all(|i| i == ax
                                || d.shape[i] == x.shape[i]
                                || i == 0 && shared && d.shape[0] == 1),
                        "incompatible concat shapes"
                    )
                }
                inputs.iter().map(|d| d.shape[ax]).collect::<Dims>()
            }
            "Slice" => vec![stop - start],
            _ => {
                let lengths = if n.input.len() > 1 && !n.input[1].is_empty() {
                    dims(self.integers(n.arg(1)?)?)?
                } else if n.attr("split").is_some() {
                    dims(&n.list("split", &[]))?
                } else if let Some(count) = n.attr("num_outputs") {
                    let parts = n.output.len();
                    ensure!(count.i == parts as i64, "Split output count mismatch");
                    let width = x.shape[ax].div_ceil(parts);
                    let mut lengths = vec![width; parts];
                    lengths[parts - 1] = x.shape[ax].saturating_sub(width * (parts - 1));
                    lengths
                } else {
                    vec![x.shape[ax] / n.output.len(); n.output.len()]
                };
                ensure!(
                    lengths.len() == n.output.len()
                        && lengths.iter().all(|&l| l > 0 && l <= x.shape[ax])
                        && lengths.iter().sum::<usize>() == x.shape[ax],
                    "bad split"
                );
                lengths
            }
        };
        let (s, a) = if x.nhwc {
            let mut s = x.shape.clone();
            s[1..].rotate_left(1);
            (s, spatial_axes(rank, false)[ax])
        } else {
            (x.shape.clone(), ax)
        };
        let rows = s[..a].iter().product();
        let inner: usize = s[a + 1..].iter().product();
        let mut combined = x.clone();
        if concat {
            let mut shape = x.shape.clone();
            shape[ax] = lengths.iter().sum();
            combined = self.alloc(shape, x.nhwc)?;
            self.values.insert(n.output[0].clone(), combined.clone());
        }
        let pitch = combined.shape[ax] * inner;
        let mut offset = start * inner;
        for (i, len) in lengths.into_iter().enumerate() {
            let width = len * inner;
            if concat {
                if width == 0 {
                    continue;
                }
                self.emit(
                    &combined,
                    vec![inputs[i].id],
                    Op::Copy {
                        rows,
                        width,
                        from: 0,
                        to: offset,
                        src_pitch: if shared_rows && inputs[i].shape[0] == 1 {
                            0
                        } else {
                            width
                        },
                        dst_pitch: pitch,
                    },
                );
            } else {
                let mut shape = x.shape.clone();
                shape[ax] = len;
                let d = self.alloc(shape, x.nhwc)?;
                self.emit(
                    &d,
                    vec![x.id],
                    Op::Copy {
                        rows,
                        width,
                        from: offset,
                        to: 0,
                        src_pitch: pitch,
                        dst_pitch: width,
                    },
                );
                self.values.insert(n.output[i].clone(), d);
            }
            offset += width;
        }
        Ok(())
    }

    fn spatial(&mut self, n: &Node, x: Data, fuse: bool) -> Result<Data> {
        let x = self.nhwc(x)?;
        let input = channels_last(&x.shape)?;
        let [b, h, w, c] = input;
        let line = x.shape.len() == 3;
        let pair = |key: &str| -> Result<[usize; 2]> {
            match n.attr(key).map(|a| a.ints.as_slice()) {
                None => Ok([1, 1]),
                Some(&[v]) if line => Ok([1, v.try_into()?]),
                Some(&[u, v]) if !line => Ok([u.try_into()?, v.try_into()?]),
                _ => bail!("invalid {key}"),
            }
        };
        let ceil = n.int("ceil_mode", 0);
        let dilation = pair("dilations")?;
        ensure!(
            (dilation == [1, 1]
                || n.op == "Conv" && dilation.iter().all(|d| (1..=65536).contains(d)))
                && (ceil == 0 || ceil == 1 && n.op == "MaxPool"),
            "unsupported dilation or ceil mode"
        );
        let stride = pair("strides")?;
        let pool = matches!(n.op.as_str(), "MaxPool" | "AveragePool");
        let trans = n.op == "ConvTranspose";
        let auto = n.string("auto_pad", b"NOTSET");
        ensure!(
            auto == b"NOTSET"
                || !trans
                    && n.attr("pads").is_none()
                    && matches!(auto, b"VALID" | b"SAME_UPPER" | b"SAME_LOWER"),
            "invalid automatic padding"
        );
        let mut pads = if line {
            let p = dims(&n.list("pads", &[0; 2]))?;
            ensure!(p.len() == 2, "expected two pads");
            [0, p[0], 0, p[1]]
        } else {
            four(&dims(&n.list("pads", &[0; 4]))?)?
        };
        ensure!(
            !trans
                || n.attr("output_padding")
                    .is_none_or(|a| a.ints == [0, 0][line as usize..])
                    && n.attr("output_shape").is_none(),
            "unsupported ConvTranspose output controls"
        );
        let groups = usize::try_from(n.int("group", 1))?;
        ensure!(
            groups > 0
                && c % groups == 0
                && stride.iter().all(|&s| s > 0 && s <= 65536)
                && pads.iter().all(|&v| v <= MAX_PADDING),
            "invalid convolution attributes"
        );
        let (oc, kh, kw, weight) = if pool {
            ensure!(n.attr("kernel_shape").is_some(), "missing pool kernel");
            let [kh, kw] = pair("kernel_shape")?;
            (c, kh, kw, 0)
        } else {
            let wt = self.standard(self.get(n.arg(1)?)?)?;
            ensure!(wt.shape.len() == x.shape.len(), "weight rank mismatch");
            let [co, ci, kh, kw] = nchw(&wt.shape)?;
            ensure!(co > 0 && ci > 0, "empty convolution filter");
            ensure!(
                n.attr("kernel_shape").is_none() || pair("kernel_shape")? == [kh, kw],
                "weight shape mismatch"
            );
            if trans
                && groups == c
                && co == c
                && ci == 1
                && [kh, kw] == [4, 4]
                && stride == [2, 2]
                && pads == [1; 4]
                && n.input.len() == 2
            {
                let output = [b, h * 2, w * 2, c];
                let d = self.alloc(vec![b, c, h * 2, w * 2], true)?;
                self.emit(&d, vec![x.id, wt.id], Op::DepthTranspose { input, output });
                return Ok(d);
            }
            if trans {
                ensure!(
                    groups == 1 && co == c && [kh, kw] == stride && pads == [0; 4],
                    "requires non-overlapping ConvTranspose"
                );
                (ci, kh, kw, wt.id)
            } else {
                ensure!(ci == c / groups && co % groups == 0, "channel mismatch");
                (co, kh, kw, wt.id)
            }
        };
        ensure!(
            kh > 0 && kw > 0 && kh <= 65536 && kw <= 65536,
            "invalid kernel"
        );
        let [dy, dx] = dilation;
        let (height, width) = ((kh - 1) * dy + 1, (kw - 1) * dx + 1);
        ensure!(
            height.max(width) <= MAX_ELEMENTS,
            "dilated kernel too large"
        );
        if matches!(auto, b"SAME_UPPER" | b"SAME_LOWER") {
            // The final window starts at the last stride inside the input.
            for (axis, (dim, kernel)) in [(h, height), (w, width)].into_iter().enumerate() {
                let total = kernel.saturating_sub(1 + (dim - 1) % stride[axis]);
                pads[axis] = if auto == b"SAME_UPPER" {
                    total / 2
                } else {
                    total.div_ceil(2)
                };
                pads[axis + 2] = total - pads[axis];
            }
        }
        let [pt, pl, pb, pr] = pads;
        let pad = [pt, pl];
        ensure!(
            n.op != "AveragePool" || pads == [0; 4] || n.int("count_include_pad", 0) == 1,
            "padded AveragePool requires count_include_pad=1"
        );
        let (oh, ow) = if trans {
            (h * kh, w * kw)
        } else {
            let extent = |dim: usize,
                          before: usize,
                          after: usize,
                          window: usize,
                          step: usize|
             -> Result<usize> {
                // With ceil mode even the first window can be partial.
                let round = if ceil == 1 { step - 1 } else { 0 };
                let span = (dim + before + after + round)
                    .checked_sub(window)
                    .context("kernel too large")?;
                let count = span / step + 1;
                // Ignore a last window that starts entirely in the padding.
                Ok(if ceil == 1 {
                    count.min((dim + before).div_ceil(step))
                } else {
                    count
                })
            };
            (
                extent(h, pt, pb, height, stride[0])?,
                extent(w, pl, pr, width, stride[1])?,
            )
        };
        let shape = if line {
            vec![b, oc, ow]
        } else {
            vec![b, oc, oh, ow]
        };
        let output = [b, oh, ow, oc];
        let kernel = [kh, kw];
        if pool {
            let d = self.alloc(shape, true)?;
            self.emit(
                &d,
                vec![x.id],
                Op::MaxPool {
                    average: n.op == "AveragePool",
                    input,
                    output,
                    kernel,
                    stride,
                    pad,
                },
            );
            return Ok(d);
        }
        let bias = if n.input.len() > 2 && !n.input[2].is_empty() {
            let bias = self.get(n.arg(2)?)?;
            ensure!(bias.shape == [oc], "invalid bias shape");
            self.static_data(bias.id)?.to_vec()
        } else {
            vec![0.; oc]
        };
        let weights = self.static_data(weight)?;
        // An identity filter bank extracts overlapping audio frames. Avoid
        // multiplying each sample by a full row of zeros on every call.
        if !trans
            && dilation == [1, 1]
            && !fuse
            && c == 1
            && w == 1
            && ow == 1
            && kw == 1
            && pl == 0
            && kh == oc
            && !weights.is_empty()
            && bias.iter().all(|&v| v == 0.)
            && weights
                .iter()
                .enumerate()
                .all(|(i, &v)| v == if i % kh == i / kh { 1.0 } else { 0.0 })
        {
            let d = self.alloc(shape, true)?;
            self.emit(
                &d,
                vec![x.id],
                Op::Frames {
                    signal: h,
                    frames: oh,
                    len: kh,
                    hop: stride[0],
                    left: pt,
                },
            );
            return Ok(d);
        }
        let ic = c / groups;
        let w_id = if weights.is_empty() && self.plan.slots[weight].size != 0 {
            ensure!(
                !trans && self.private_weights.remove(&weight),
                crate::backend::Repack
            );
            weight
        } else {
            let packed = pack_filter(weights, ic, oc, kh * kw, trans);
            self.repack(weight, packed)
        };
        let b_id = self.buffer(if trans { bias.repeat(kh * kw) } else { bias });
        let activation = if fuse {
            Activation::Silu
        } else {
            Activation::Identity
        };
        let mut conv = Conv {
            input,
            output,
            kernel,
            stride,
            pad,
            groups,
            activation,
        };
        if trans {
            // A stride-sized kernel writes disjoint tiles. Compute all tile
            // values in a pointwise convolution, then interleave their rows.
            size(&shape)?;
            conv.kernel = [1, 1];
            conv.stride = [1, 1];
            conv.output = [b, h, w, kh * kw * oc];
            let t = self.alloc(vec![b, h, w, kh, kw, oc], false)?;
            self.emit(&t, vec![x.id, w_id, b_id], Op::Conv(conv));
            let mut d = self.permute(t, &[0, 1, 3, 2, 4, 5])?;
            d.shape = shape;
            d.nhwc = true;
            Ok(d)
        } else {
            let x = if dilation == [1, 1] {
                x
            } else {
                self.dilated_windows(x, &mut conv, dilation)?
            };
            let d = self.alloc(shape, true)?;
            self.emit(&d, vec![x.id, w_id, b_id], Op::Conv(conv));
            Ok(d)
        }
    }

    // Gather only the sampled taps, in filter order. A pointwise convolution
    // then reuses the ordinary packed kernels, even with separate groups.
    fn dilated_windows(&mut self, x: Data, conv: &mut Conv, [dy, dx]: [usize; 2]) -> Result<Data> {
        let [b, h, w, c] = conv.input;
        let [_, oh, ow, _] = conv.output;
        let [kh, kw] = conv.kernel;
        let inner = c / conv.groups;
        let shape = vec![b, oh, ow, size(&[kh, kw, c])?];
        let mut map = Vec::with_capacity(size(&shape)? / inner);
        for i in 0..b * oh * ow {
            let y = i / ow % oh * conv.stride[0];
            let x = i % ow * conv.stride[1];
            for group in 0..conv.groups {
                for r in 0..kh {
                    let v = (y + r * dy).wrapping_sub(conv.pad[0]);
                    for q in 0..kw {
                        let u = (x + q * dx).wrapping_sub(conv.pad[1]);
                        map.push(if v < h && u < w {
                            let pixel = (i / (oh * ow) * h + v) * w + u;
                            (pixel * conv.groups + group) as f32
                        } else {
                            -1.
                        });
                    }
                }
            }
        }
        conv.input = four(&shape)?;
        conv.kernel = [1, 1];
        conv.pad = [0; 2];
        conv.stride = [1, 1];
        self.remap(x, shape, map, inner)
    }
}
