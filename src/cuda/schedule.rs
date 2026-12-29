use crate::{
    Result,
    backend::{Activation, Binary, Map, Op, Plan, Reduction, Step},
};
use anyhow::bail;

pub(super) struct Launch {
    pub entry: &'static str,
    pub blocks: u32,
    pub threads: u32,
    pub buffers: Vec<usize>,
    pub params: Vec<u32>,
    pub layout: Option<usize>,
}

impl Launch {
    pub fn tensor(&self) -> bool {
        matches!(self.entry, "matmul_panels" | "panel_changes")
    }
}

// A finite FP32 number is exactly representable in BF16 when its lower
// 16 bits are zero. An OR reduction lets the compiler check several at once.
fn exact_bf16(values: &[f32]) -> bool {
    values.iter().fold(0u32, |bad, x| {
        bad | (x.to_bits() & 0xffff) | u32::from(!x.is_finite())
    }) == 0
}

// Each pair of rows becomes one row of packed words. Load a complete
// chunk before writing it, as the first output row overlaps its input.
fn pack_rows(weights: &mut Vec<f32>, n: usize) {
    for row in 0..weights.len() / (2 * n) {
        for col in (0..n).step_by(32) {
            let src = row * 2 * n + col;
            let low = &weights[src..][..32];
            let high = &weights[src + n..][..32];
            let packed: [f32; 32] = std::array::from_fn(|j| {
                f32::from_bits((low[j].to_bits() >> 16) | high[j].to_bits())
            });
            weights[row * n + col..][..32].copy_from_slice(&packed);
        }
    }
    weights.truncate(weights.len() / 2);
}

// Only rewrite exclusive constants in owned imported plans. Each task
// owns both the matrix and its launch and needs no second matrix buffer.
pub(super) fn pack(plan: &mut Plan, launches: &mut [Launch]) {
    use rayon::prelude::*;
    let uses = plan.uses();
    let mut candidates: Vec<_> = (0..plan.slots.len()).map(|_| None).collect();
    for op in launches {
        if op.entry != "matmul_pipeline" {
            continue;
        }
        let &[m, k, n, NO_BIAS] = op.params.as_slice() else {
            continue;
        };
        let id = op.buffers[1];
        let Some(weights) = &plan.slots[id].initial else {
            continue;
        };
        if uses[id] == 1
            && m >= 32
            && k.is_multiple_of(128)
            && n.is_multiple_of(32)
            && op.blocks == m.div_ceil(64) * n.div_ceil(64)
            && weights.len() >= 32
            && weights.len() == k as usize * n as usize
            && exact_bf16(&weights[..32])
        {
            candidates[id] = Some(op);
        }
    }
    if candidates.iter().all(Option::is_none) {
        return;
    }
    plan.slots
        .par_iter_mut()
        .zip(candidates)
        .for_each(|(slot, op)| {
            let Some(op) = op else { return };
            let weights = slot.initial.as_mut().unwrap();
            if !exact_bf16(&weights[32..]) {
                return;
            }
            let (m, n) = (op.params[0], op.params[2]);
            pack_rows(weights, n as usize);
            slot.size = weights.len();
            op.entry = "matmul_panels";
            op.blocks = m.div_ceil(16) * (n / 32);
            // Until the scratch pass selects a comparison, use the same
            // unused pointer as a plain product without a bias.
            op.params[3] = 0;
        });
}

// Plain products and pointwise convolutions use the same matrix tiles.
// The no-bias mode takes a dummy, read-only pointer in the bias position.
const NO_BIAS: u32 = 5;

// Combine three products only when all inputs can be read concurrently.
// The physical plan may have recycled a destination as a later source.
fn projections(a: &Launch, rest: &[Launch]) -> Option<Launch> {
    let [b, c, ..] = rest else { return None };
    if a.entry != "matmul_pipeline"
        || a.params[3] != NO_BIAS
        || [b, c].iter().any(|op| {
            op.entry != a.entry
                || op.blocks != a.blocks
                || op.params != a.params
                || op.buffers[0] != a.buffers[0]
        })
    {
        return None;
    }
    let mut buffers = vec![a.buffers[0], a.buffers[1], b.buffers[1], c.buffers[1]];
    for op in [a, b, c] {
        let dst = op.buffers[3];
        if buffers.contains(&dst) {
            return None;
        }
        buffers.push(dst);
    }
    Some(Launch {
        entry: "matmul_three",
        blocks: a.blocks * 3,
        threads: 128,
        buffers,
        params: a.params[..3].to_vec(),
        layout: None,
    })
}

// For long dot products with fewer tiles than multiprocessors, give each
// 256-term group its own block. The second launch adds the groups in their
// original order. All products on this stream share at most 8 MiB of scratch.
pub(super) fn split(
    launches: Vec<Launch>,
    scratch: usize,
    processors: u32,
) -> (Vec<Launch>, usize) {
    const LIMIT: u32 = 8 * 1024 * 1024 / size_of::<f32>() as u32;
    let mut result = Vec::with_capacity(launches.len());
    let mut workspace = 0;
    let mut previous = None;
    let mut iter = launches.into_iter();
    while let Some(mut op) = iter.next() {
        // A shared constant matrix maps bit-identical input tiles to the
        // same output. Scan the live input on every replay. Only adjacent
        // projections reading the same matrix can share the scan.
        if op.entry == "matmul_panels"
            && let &[m, k, n, _] = op.params.as_slice()
            && m >= 384
            && m.is_multiple_of(16)
            && k >= 384
            && n >= 256
        {
            let source = op.buffers[0];
            let identity = (source, m, k);
            if previous != Some(identity) {
                workspace = workspace.max(m / 4);
                result.push(Launch {
                    entry: "panel_changes",
                    blocks: m / 4,
                    threads: 128,
                    buffers: vec![source, scratch],
                    params: vec![k],
                    layout: None,
                });
            }
            previous = Some(identity);
            op.buffers[2] = scratch;
            op.params[3] = 1;
            result.push(op);
            continue;
        }
        previous = None;
        if let Some(triple) = projections(&op, iter.as_slice()) {
            result.push(triple);
            let _ = iter.nth(1);
            continue;
        }
        if op.entry == "matmul_pipeline"
            && op.blocks <= processors
            && let &[m, k, n, kind] = op.params.as_slice()
            && k >= 768
        {
            let batch = op.blocks / (m.div_ceil(64) * n.div_ceil(64));
            let len = batch * m * n;
            let parts = k.div_ceil(256);
            if len <= LIMIT / parts {
                workspace = workspace.max(len * parts);
                let finish = Launch {
                    entry: "matmul_finish",
                    blocks: len.div_ceil(512),
                    threads: 128,
                    buffers: vec![scratch, op.buffers[2], op.buffers[3]],
                    params: vec![len, k, n, kind],
                    layout: None,
                };
                op.entry = "matmul_split";
                op.blocks *= parts;
                op.buffers.truncate(2);
                op.buffers.push(scratch);
                op.params[3] = len;
                result.extend([op, finish]);
                continue;
            }
        }
        result.push(op);
    }
    (result, workspace as usize)
}

fn dense(step: &Step, m: u32, k: u32, n: u32, kind: Option<u32>) -> Option<Launch> {
    let batch = step.len as u32 / (m * n);
    let (entry, blocks) = if m <= 8 && k >= 32 {
        ("linear", batch * m * n.div_ceil(8))
    } else if m >= 16 && n >= 16 && k.is_multiple_of(8) && n.is_multiple_of(4) {
        let entry = if k.is_multiple_of(16) {
            "matmul_pipeline"
        } else {
            "matmul_narrow"
        };
        (entry, batch * m.div_ceil(64) * n.div_ceil(64))
    } else {
        return None;
    };
    Some(Launch {
        entry,
        blocks,
        threads: 128,
        buffers: vec![
            step.src[0],
            step.src[1],
            *step.src.get(2).unwrap_or(&step.src[0]),
            step.dst,
        ],
        params: vec![m, k, n, kind.unwrap_or(NO_BIAS)],
        layout: None,
    })
}

fn activation(kind: Activation) -> u32 {
    match kind {
        Activation::Identity => 0,
        Activation::Silu => 1,
        Activation::HardSwish => 2,
        Activation::Sigmoid => 3,
        Activation::Relu => 4,
    }
}

fn binary(kind: Binary) -> u32 {
    match kind {
        Binary::Add => 0,
        Binary::Sub => 1,
        Binary::Mul => 2,
        Binary::Div => 3,
        Binary::Max => 4,
        Binary::PRelu => 5,
        Binary::Equal => 6,
        Binary::Greater => 7,
        Binary::GreaterEqual => 8,
        Binary::Less => 9,
        Binary::And => 10,
        Binary::Xor => 11,
        Binary::IntDiv => 12,
        Binary::Pow => 13,
        Binary::IntPow => 14,
        Binary::Mod => 15,
        Binary::Fmod => 16,
    }
}

fn map(op: Map, len: u32) -> Vec<u32> {
    let mut args = [0.0; 4];
    let kind = match op {
        Map::Neg => 0,
        Map::Abs => 1,
        Map::Cos => 2,
        Map::Sin => 3,
        Map::Exp => 4,
        Map::Log => 5,
        Map::Sqrt => 6,
        Map::Reciprocal => 7,
        Map::Tanh => 8,
        Map::ClassIndex(k) => {
            args[0] = k as f32;
            9
        }
        Map::Floor => 10,
        Map::Ceil => 11,
        Map::Trunc => 12,
        Map::UInt8 => 13,
        Map::Erf => 14,
        Map::Gelu => 15,
        Map::TanhGelu => 16,
        Map::ErfGelu => 17,
        Map::Not => 18,
        Map::Bool => 19,
        Map::Clip(a, b) => {
            args[..2].copy_from_slice(&[a, b]);
            20
        }
        Map::HardSigmoid(a, b) => {
            args[..2].copy_from_slice(&[a, b]);
            21
        }
        Map::HardSwish => 22,
        Map::AffineHardSwish(abcd) => {
            args = abcd;
            23
        }
    };
    let [a, b, c, d] = args.map(f32::to_bits);
    vec![len, kind, a, b, c, d]
}

// A contiguous suffix repeated across leading broadcast axes is one
// modulo, including ordinary equal-sized inputs and scalar broadcasts.
fn period(shape: &[usize], strides: &[usize]) -> Option<u32> {
    let mut n = 1;
    let mut repeat = false;
    for (&d, &s) in shape.iter().zip(strides).rev() {
        if d == 1 {
            continue;
        }
        if s == 0 {
            repeat = true;
        } else if repeat || s != n {
            return None;
        } else {
            n *= d;
        }
    }
    Some(n as u32)
}

fn layout(words: &mut Vec<u32>, shape: &[usize], strides: &[&[usize]]) -> usize {
    let offset = words.len();
    for i in (0..shape.len()).rev() {
        words.push(shape[i] as u32);
        words.extend(strides.iter().map(|s| s[i] as u32));
    }
    if shape.is_empty() {
        words.push(1);
    }
    offset
}

pub(super) fn lower(plan: &Plan, lookups: &[(usize, usize)]) -> Result<(Vec<Launch>, Vec<u32>)> {
    let mut words = Vec::new();
    // A public plan may use only the filled prefix of a partial copy.
    // direct_io records that exact bound for every runtime index check.
    let mut checked = lookups.iter().copied().peekable();
    let ops = plan
        .steps
        .iter()
        .enumerate()
        .map(|(i, step)| {
            let width = checked.next_if(|&(j, _)| j == i).map(|(_, width)| width);
            launch(step, &mut words, plan, width)
        })
        .collect::<Result<_>>()?;
    Ok((ops, words))
}

fn launch(
    step: &Step,
    words: &mut Vec<u32>,
    plan: &Plan,
    checked: Option<usize>,
) -> Result<Launch> {
    // Both the importer and direct_io cap live tensors at 2^28 elements.
    let len = step.len as u32;
    let make = |entry, blocks, threads, params: Vec<u32>| Launch {
        entry,
        blocks,
        threads,
        params,
        layout: None,
        buffers: step.src.iter().copied().chain([step.dst]).collect(),
    };
    let linear = |entry, params| make(entry, len.div_ceil(256), 256, params);
    let warps = |entry, rows: u32, params| make(entry, rows.div_ceil(4), 128, params);
    Ok(match step.op {
        Op::Unary(kind) => linear("activation", vec![len, activation(kind)]),
        Op::Map(op) => linear("map_values", map(op, len)),
        Op::Gather {
            width,
            inner,
            indices,
        }
        | Op::GatherRows {
            width,
            inner,
            indices,
        }
        | Op::GatherElements {
            width,
            inner,
            count: indices,
        } => {
            let mode = match step.op {
                Op::Gather { .. } => 0,
                Op::GatherRows { .. } => 1,
                _ => 2,
            };
            linear(
                "gather",
                vec![len, width as u32, inner as u32, indices as u32, mode],
            )
        }
        Op::Remap { inner } => {
            // Imported maps and direct constants already have checked indices.
            let width = checked.unwrap_or(plan.slots[step.src[0]].size / inner);
            linear(
                "gather",
                vec![len, width as u32, inner as u32, len / inner as u32, 3],
            )
        }
        Op::Frames {
            signal,
            frames,
            len: width,
            hop,
            left,
        } => linear(
            "frames",
            vec![
                len,
                signal as u32,
                frames as u32,
                width as u32,
                hop as u32,
                left as u32,
            ],
        ),
        Op::Fourier {
            len: width,
            hop,
            frames,
            signal,
            window,
        } => {
            let entry = if window {
                "fourier_windowed"
            } else {
                "fourier"
            };
            let width = width as u32;
            make(
                entry,
                len / (width + 2),
                (width / 2).min(256),
                vec![width, hop as u32, frames as u32, signal as u32],
            )
        }
        Op::MaxProjection { rows, k, n } => {
            let n = n as u32;
            let (entry, width) = if (32..=64).contains(&rows)
                && k.is_multiple_of(16)
                && n >= 128
                && n.is_multiple_of(4)
            {
                ("max_projection_fast", 128)
            } else {
                ("max_projection", 64)
            };
            make(
                entry,
                len / n * n.div_ceil(width),
                256,
                vec![rows as u32, k as u32, n],
            )
        }
        Op::Rotary {
            width,
            period,
            prefix,
        } => make(
            "rotary",
            (len / 2).div_ceil(256),
            256,
            vec![
                len / 2,
                (width / 2) as u32,
                (period + prefix) as u32,
                prefix as u32,
            ],
        ),
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
        Op::Attention64 {
            tokens,
            queries,
            scale,
        } => {
            let queries = queries as u32;
            make(
                "attention64",
                len / 64 / queries * queries.div_ceil(8),
                256,
                vec![tokens as u32, queries, 1, scale.to_bits()],
            )
        }
        Op::MultiHeadAttention {
            tokens,
            heads,
            kv_heads,
            width,
            scale,
            ..
        } => {
            let rows = len / width as u32;
            let (entry, blocks) = if width == 256 && (32..=128).contains(&tokens) {
                (
                    "attention_short",
                    rows / tokens as u32 * (tokens as u32).div_ceil(4),
                )
            } else {
                ("attention", rows)
            };
            make(
                entry,
                blocks,
                256,
                vec![
                    tokens as u32,
                    heads as u32,
                    kv_heads as u32,
                    width as u32,
                    scale.to_bits(),
                ],
            )
        }
        Op::RotaryEmbedding {
            heads,
            width,
            positions,
        } => make(
            "rotary_embedding",
            (len / 2).div_ceil(256),
            256,
            vec![len / 2, heads as u32, width as u32, positions as u32],
        ),
        Op::CumSum { width, inner } => {
            let rows = len / width as u32;
            make(
                "cumsum",
                rows.div_ceil(256),
                256,
                vec![rows, width as u32, inner as u32],
            )
        }
        Op::Binary {
            kind,
            ref shape,
            ref a,
            ref b,
        } => {
            let k = binary(kind);
            if let (Some(x), Some(y)) = (period(shape, a), period(shape, b)) {
                linear("binary_rows", vec![len, k, x, y])
            } else {
                Launch {
                    layout: Some(layout(words, shape, &[a, b])),
                    ..linear("binary", vec![len, k, shape.len() as u32])
                }
            }
        }
        Op::Permute {
            ref shape,
            ref strides,
        } => Launch {
            layout: Some(layout(words, shape, &[strides])),
            ..linear("permute", vec![len, shape.len() as u32])
        },
        Op::Where {
            ref shape,
            strides: ref s,
        } => Launch {
            layout: Some(layout(words, shape, &[&s[0], &s[1], &s[2]])),
            ..linear("choose", vec![len, shape.len() as u32])
        },
        Op::Copy {
            rows,
            width,
            from,
            to,
            src_pitch,
            dst_pitch,
        } => {
            let count = (rows * width) as u32;
            make(
                "copy_rows",
                count.div_ceil(256),
                256,
                vec![
                    count,
                    width as u32,
                    from as u32,
                    to as u32,
                    src_pitch as u32,
                    dst_pitch as u32,
                ],
            )
        }
        Op::Reduce {
            kind: Reduction::L2,
            width: 2,
            inner: 1,
        } => linear("magnitude", vec![len]),
        Op::Reduce { kind, width, inner } => {
            let k = match kind {
                Reduction::Sum => 0,
                Reduction::Mean => 1,
                Reduction::L2 => 2,
                Reduction::Max => 3,
                Reduction::ArgMax => 4,
            };
            let args = vec![len, width as u32, inner as u32, k];
            if k <= 1 && inner >= 16 && width >= 32 {
                make("reduce_columns", len.div_ceil(8), 256, args)
            } else {
                warps("reduce", len, args)
            }
        }
        Op::GlobalAveragePool { spatial } => warps("reduce", len, vec![len, spatial as u32, 1, 1]),
        Op::Softmax { axis, inner } => {
            let rows = len / axis as u32;
            warps("softmax", rows, vec![rows, axis as u32, inner as u32])
        }
        Op::LayerNorm { width, epsilon } | Op::RmsNorm { width, epsilon } => {
            let rows = len / width as u32;
            let unroll = width.is_multiple_of(128) && width <= 1024;
            let name = match (matches!(step.op, Op::LayerNorm { .. }), unroll) {
                (true, true) => "layer_norm_unrolled",
                (false, true) => "rms_norm_unrolled",
                (true, false) => "layer_norm",
                (false, false) => "rms_norm",
            };
            warps(name, rows, vec![rows, width as u32, epsilon.to_bits()])
        }
        Op::Resize {
            input,
            scale: [y, x],
        } => linear(
            "resize",
            vec![
                len,
                (input[2] * x) as u32,
                input[3] as u32,
                y as u32,
                x as u32,
            ],
        ),
        Op::ResizeSum { output, ref scales } => {
            let mut args = vec![len, output[2] as u32, output[3] as u32];
            args.extend(scales.iter().flatten().map(|&s| s as u32));
            linear(
                if scales.len() == 2 {
                    "resize_sum2"
                } else {
                    "resize_sum3"
                },
                args,
            )
        }
        Op::MaxPool {
            input,
            output,
            kernel,
            stride,
            pad,
            average,
        } => {
            let [_, h, w, c] = input.map(|v| v as u32);
            let [_, oh, ow, _] = output.map(|v| v as u32);
            let [kh, kw] = kernel.map(|v| v as u32);
            let [sy, sx] = stride.map(|v| v as u32);
            let [py, px] = pad.map(|v| v as u32);
            linear(
                "pool",
                vec![len, h, w, c, oh, ow, kh, kw, sy, sx, py, px, average as u32],
            )
        }
        Op::Upsample { input, output }
        | Op::UpsampleAligned { input, output }
        | Op::UpsampleArgMax { input, output, .. } => {
            let [_, h, w, c] = input.map(|v| v as u32);
            let [_, oh, ow, _] = output.map(|v| v as u32);
            let aligned = matches!(
                step.op,
                Op::UpsampleAligned { .. }
                    | Op::UpsampleArgMax {
                        align_corners: true,
                        ..
                    }
            );
            let argmax = matches!(step.op, Op::UpsampleArgMax { .. });
            linear(
                "upsample",
                vec![len, h, w, c, oh, ow, aligned as u32, argmax as u32],
            )
        }
        Op::DepthTranspose { input, .. } => {
            let [_, h, w, c] = input.map(|v| v as u32);
            linear("depth_transpose", vec![len, h, w, c])
        }
        Op::Conv(c) => {
            let [_, h, w, ic] = c.input.map(|v| v as u32);
            let [_, oh, ow, oc] = c.output.map(|v| v as u32);
            let [kh, kw] = c.kernel.map(|v| v as u32);
            let [sy, sx] = c.stride.map(|v| v as u32);
            let [py, px] = c.pad.map(|v| v as u32);
            let pixels = len / oc;
            // Each nonoverlapping horizontal patch and its filter taps are
            // contiguous along [width, channel]. Flatten them into a single
            // channel range without copying either tensor.
            let (w, ic, kw, sx) = if c.groups == 1
                && kw > 1
                && sx == kw
                && px == 0
                && ow.checked_mul(kw) == Some(w)
            {
                (ow, ic * kw, 1, 1)
            } else {
                (w, ic, kw, sx)
            };
            if c.groups == 1
                && [kh, kw] == [1, 1]
                && [sy, sx] == [1, 1]
                && c.pad == [0, 0]
                && (h, w) == (oh, ow)
                && let Some(product) = dense(step, pixels, ic, oc, Some(activation(c.activation)))
            {
                return Ok(product);
            }
            let args = vec![
                pixels,
                h,
                w,
                ic,
                oh,
                ow,
                oc,
                kh,
                kw,
                sy,
                sx,
                py,
                px,
                c.groups as u32,
                activation(c.activation),
            ];
            let rows = pixels / ow;
            let three = [kh, kw] == [3, 3] && sy <= 2 && sx <= 2;
            let five = [kh, kw] == [5, 5] && sy <= 2 && sx <= 2;
            if (three || five) && c.groups == ic as usize && ic == oc && oc.is_multiple_of(4) {
                let span = if five && sx == 1 { 4 } else { 2 };
                let tiles = rows * ow.div_ceil(span) * (oc / 4);
                make("conv_depthwise", tiles.div_ceil(128), 128, args)
            } else if three
                && c.groups == 1
                && ic == 3
                && oc.is_multiple_of(4)
                && c.stride == [2, 2]
                && c.pad == [1, 1]
                && ow.is_multiple_of(4)
                && w == 2 * ow
            {
                make("conv_rgb", (len / 16).div_ceil(128), 128, args)
            } else if three
                && c.groups == 1
                && len < 128 * 1024
                && ic.is_multiple_of(32)
                && oc.is_multiple_of(16)
                && ow >= 4
                && px <= 1
                && (ow - 1) * sx + 2 <= w + px
            {
                // For short output grids split the nine taps across nine warps.
                make(
                    "conv_spatial_split",
                    rows * ow.div_ceil(4) * (oc / 16),
                    288,
                    args,
                )
            } else if three
                && c.groups == 1
                && ic.is_multiple_of(16)
                && oc.is_multiple_of(4)
                && oc >= 24
                && pixels >= 64
                && py <= 1
                && px <= 1
            {
                make(
                    "conv_pipeline",
                    pixels.div_ceil(64) * oc.div_ceil(64),
                    128,
                    args,
                )
            } else if three
                && c.groups == 1
                && c.stride == [1, 1]
                && ic.is_multiple_of(4)
                && oc.is_multiple_of(4)
                && oc >= 16
                && ow >= 6
                && px <= 1
                && ow < w + px
            {
                let tiles = rows * ow.div_ceil(6) * (oc / 4);
                make("conv_fast3", tiles.div_ceil(128), 128, args)
            } else if c.groups == 1 && ic >= 8 && oc >= 32 && pixels >= 16 {
                make(
                    "conv_tiled",
                    pixels.div_ceil(32) * oc.div_ceil(64),
                    128,
                    args,
                )
            } else {
                linear("conv", args)
            }
        }
        Op::MatMul { m, k, n } => {
            let (m, k, n) = (m as u32, k as u32, n as u32);
            if let Some(product) = dense(step, m, k, n, None) {
                return Ok(product);
            }
            let batch = len / (m * n);
            let args = vec![m, k, n];
            if m >= 16 && n >= 16 && k >= 8 {
                make("matmul", batch * m.div_ceil(64) * n.div_ceil(64), 256, args)
            } else {
                make("matmul_small", batch * (m * n).div_ceil(128), 128, args)
            }
        }
        _ => bail!("CUDA does not support {:?}", step.op),
    })
}
