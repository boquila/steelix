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
        self.entry == "matmul_panels"
    }
}

// Only rewrite exclusive constants in owned imported plans. A BF16 value
// is an FP32 number whose low 16 bits are zero. Packing these in pairs
// halves the transfer and resident memory without rounding any weight.
pub(super) fn pack(plan: &mut Plan, launches: &mut [Launch]) {
    use rayon::prelude::*;
    let uses = plan.uses();
    let mut widths = vec![0; plan.slots.len()];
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
        if uses[id] != 1
            || m < 32
            || !k.is_multiple_of(128)
            || !n.is_multiple_of(32)
            || weights.len() != k as usize * n as usize
            || !weights.iter().take(32).all(|x| x.to_bits() & 0xffff == 0)
            || !weights
                .iter()
                .all(|x| x.is_finite() && x.to_bits() & 0xffff == 0)
        {
            continue;
        }
        widths[id] = n as usize;
        op.entry = "matmul_panels";
        op.blocks = m.div_ceil(16) * (n / 32);
        op.buffers.remove(2);
        op.params.pop();
    }
    if widths.iter().any(|&width| width != 0) {
        plan.slots.par_iter_mut().zip(widths).for_each(|(slot, n)| {
            if n == 0 {
                return;
            }
            let data = slot.initial.as_mut().unwrap();
            for i in 0..data.len() / (2 * n) {
                for j in 0..n {
                    let a = data[2 * i * n + j].to_bits();
                    let b = data[(2 * i + 1) * n + j].to_bits();
                    data[i * n + j] = f32::from_bits(a >> 16 | b);
                }
            }
            data.truncate(data.len() / 2);
            slot.size = data.len();
        });
    }
}

// Plain products and pointwise convolutions use the same matrix tiles.
// The no-bias mode takes a dummy, read-only pointer in the bias position.
const NO_BIAS: u32 = 5;

fn dense(step: &Step, m: u32, k: u32, n: u32, kind: Option<u32>) -> Option<Launch> {
    let batch = step.len as u32 / (m * n);
    let (entry, blocks) = if m <= 8 && k >= 32 {
        ("linear", batch * m * n.div_ceil(8))
    } else if m >= 16 && n >= 16 && k.is_multiple_of(16) && n.is_multiple_of(4) {
        ("matmul_pipeline", batch * m.div_ceil(64) * n.div_ceil(64))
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
                    rows / tokens as u32 * (tokens as u32).div_ceil(2),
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
        Op::Reduce { kind, width, inner } => {
            let k = match kind {
                Reduction::Sum => 0,
                Reduction::Mean => 1,
                Reduction::L2 => 2,
                Reduction::Max => 3,
                Reduction::ArgMax => 4,
            };
            warps("reduce", len, vec![len, width as u32, inner as u32, k])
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
            if c.groups == 1
                && c.kernel == [1, 1]
                && c.stride == [1, 1]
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
            let three = c.kernel == [3, 3] && sy <= 2 && sx <= 2;
            if three && c.groups == ic as usize && ic == oc && oc.is_multiple_of(4) {
                let tiles = rows * ow.div_ceil(2) * (oc / 4);
                make("conv_depthwise", tiles.div_ceil(128), 128, args)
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
                && c.stride == [1, 1]
                && ic.is_multiple_of(4)
                && oc.is_multiple_of(4)
                && oc >= 24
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
