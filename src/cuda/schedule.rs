//! Lower each validated operator to a kernel and its launch dimensions.
use super::matrix::dense;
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
        matches!(
            self.entry,
            "matmul_panels"
                | "matmul_panels_group"
                | "matmul_gate_wide"
                | "matmul_panels_post"
                | "matmul_panels_wide"
                | "panel_error"
                | "matmul_panels_checked"
                | "panel_changes"
        )
    }

    pub fn needs_index_flag(&self) -> bool {
        matches!(self.entry, "gather" | "packed_gather")
    }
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

// Fusion matches these same operation codes in the lowered launch parameters.
pub(super) const ADD: u32 = 0;
pub(super) const MUL: u32 = 2;
pub(super) const DIV: u32 = 3;
pub(super) const GELU: u32 = 15;
pub(super) const TANH_GELU: u32 = 16;
pub(super) const ERF_GELU: u32 = 17;

fn binary(kind: Binary) -> u32 {
    match kind {
        Binary::Add => ADD,
        Binary::Sub => 1,
        Binary::Mul => MUL,
        Binary::Div => DIV,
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
        Map::Gelu => GELU,
        Map::TanhGelu => TANH_GELU,
        Map::ErfGelu => ERF_GELU,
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
        Op::GridSample {
            image: [c, h, w],
            points,
            align_corners,
        } => linear(
            "grid_sample",
            vec![
                len,
                c as u32,
                h as u32,
                w as u32,
                points as u32,
                u32::from(align_corners),
            ],
        ),
        // One winner has ArgMax's ordering, including ties and NaNs.
        Op::TopK { width, k: 1 } => warps("reduce", len, vec![len, width as u32, 1, 4]),
        Op::TopK { width, k } => make("topk", len / k as u32, 256, vec![width as u32, k as u32]),
        Op::PackedGather {
            width,
            inner,
            format,
        } => {
            use crate::backend::TableFormat;
            let mode = match format {
                TableFormat::Half { fp16 } => u32::from(fp16),
                TableFormat::Byte { signed } => 2 + u32::from(signed),
            };
            linear("packed_gather", vec![len, width as u32, inner as u32, mode])
        }
        Op::HalfProjection { k, n, fp16 } => {
            let m = len / n as u32;
            let panels = m * (n as u32).div_ceil(32);
            make(
                "half_projection",
                panels.div_ceil(8),
                128,
                vec![m, k as u32, n as u32, u32::from(fp16)],
            )
        }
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
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
        Op::BiasGelu { width, kind } => {
            let post = match kind {
                Map::Gelu => GELU,
                Map::ErfGelu => ERF_GELU,
                Map::TanhGelu => TANH_GELU,
                _ => bail!("invalid GELU activation"),
            };
            let x = step.src[0];
            let mut op = linear(
                "elementwise_chain",
                vec![len, ADD, width as u32, post, len, 0],
            );
            op.buffers = vec![x, step.src[1], x, x, step.dst];
            op
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
        Op::BiasResidual { width, scaled } => {
            let width = width as u32;
            let (post, period, z) = if scaled {
                (MUL, width, step.src[3])
            } else {
                (ADD, len, step.src[2])
            };
            let mut op = linear(
                "elementwise_chain",
                vec![len, ADD, width, post, period, u32::from(scaled)],
            );
            op.buffers = vec![step.src[0], step.src[1], z, step.src[2], step.dst];
            op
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
        Op::QuantizationRange { len: count } => {
            make("quantization_range", 1, 1024, vec![count as u32])
        }
        Op::LinearQuantization {
            width,
            inner,
            signed,
        } => {
            let mode = signed.map_or(0, |s| 1 + u32::from(s));
            linear(
                "linear_quantization",
                vec![len, width as u32, inner as u32, mode],
            )
        }
        Op::MatMulInteger {
            m,
            k,
            n,
            row_zero,
            column_zero,
        } => {
            let flags = u32::from(row_zero) | (u32::from(column_zero) << 1);
            linear(
                "matmul_integer",
                vec![len, m as u32, k as u32, n as u32, flags],
            )
        }
        Op::PackedMatMulInteger { k, n } => {
            let n = n as u32;
            let rows = len / n;
            warps(
                "packed_matmul_integer",
                rows * n.div_ceil(32),
                vec![rows, k as u32, n],
            )
        }
        Op::MaxProjection { rows, k, n } => {
            let n = n as u32;
            let batch = len / n;
            // Large shared projections have enough column tiles to reuse
            // weights across two complete 64-row groups per block.
            let (entry, blocks) = if rows == 64
                && batch.is_multiple_of(2)
                && k >= 128
                && k.is_multiple_of(8)
                && n >= 2048
                && n.is_multiple_of(4)
            {
                let entry = if k.is_multiple_of(16) {
                    "max_projection_pair16"
                } else {
                    "max_projection_pair"
                };
                (entry, batch / 2 * n.div_ceil(128))
            } else if (32..=64).contains(&rows)
                && k.is_multiple_of(16)
                && n >= 128
                && n.is_multiple_of(4)
            {
                ("max_projection_fast", batch * n.div_ceil(128))
            } else {
                ("max_projection", batch * n.div_ceil(64))
            };
            make(entry, blocks, 256, vec![rows as u32, k as u32, n])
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
                // Give every key a lane. The first eight warps also compute the values.
                (tokens as u32).max(256).next_multiple_of(32),
                vec![tokens as u32, queries, 1, scale.to_bits()],
            )
        }
        Op::CacheAppend(cache) => linear(
            "cache_append",
            vec![
                len,
                cache.tokens as u32,
                cache.total as u32,
                cache.heads as u32,
                cache.width as u32,
            ],
        ),
        Op::CausalAttention {
            cache,
            heads,
            scale,
            window,
            softcap,
        } => make(
            "causal_attention",
            len / cache.width as u32,
            256,
            vec![
                cache.tokens as u32,
                cache.total as u32,
                heads as u32,
                cache.heads as u32,
                cache.width as u32,
                window as u32,
                scale.to_bits(),
                softcap.to_bits(),
            ],
        ),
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
            let left = period(shape, a);
            if let (Some(x), Some(y)) = (left, period(shape, b)) {
                linear("binary_rows", vec![len, k, x, y])
            } else if matches!(kind, Binary::Mul)
                && left == Some(len)
                && let &[batch, .., channels] = shape.as_slice()
                && let &[stride, ref spatial @ .., 1] = b.as_slice()
                && stride == channels
                && channels.is_multiple_of(4)
                && spatial.iter().all(|&s| s == 0)
            {
                make(
                    "channel_scale",
                    len.div_ceil(1024),
                    256,
                    vec![len, len / batch as u32, channels as u32],
                )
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
        } => {
            if let Some([m, n, inner]) = super::transpose::dimensions(shape, strides) {
                if inner == 1 && m >= 16 && n >= 16 {
                    let tiles = len / (m * n) * m.div_ceil(32) * n.div_ceil(32);
                    return Ok(make("transpose_tiles", tiles, 256, vec![m, n]));
                }
                if inner >= 16 && inner.is_multiple_of(4) {
                    return Ok(make(
                        "transpose_vectors",
                        len.div_ceil(1024),
                        256,
                        vec![m, n, inner / 4, len],
                    ));
                }
            }
            Launch {
                layout: Some(layout(words, shape, &[strides])),
                ..linear("permute", vec![len, shape.len() as u32])
            }
        }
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
            let args = vec![
                count,
                width as u32,
                from as u32,
                to as u32,
                src_pitch as u32,
                dst_pitch as u32,
            ];
            if count >= 1024 && args.iter().all(|n| n.is_multiple_of(4)) {
                make("copy_vectors", count.div_ceil(1024), 256, args)
            } else {
                make("copy_rows", count.div_ceil(256), 256, args)
            }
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
                (true, true) if width <= 384 => "layer_norm_short",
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
            // Rows are independent signals. A single column has the same
            // contiguous layout when the filter spans only that column.
            let line = if kh == 1 && kw > 1 && sy == 1 && py == 0 && h == oh {
                Some([w, ow, kw, sx, px])
            } else if w == 1 && ow == 1 && kw == 1 && sx == 1 && px == 0 && kh > sy {
                Some([h, oh, kh, sy, py])
            } else {
                None
            };
            if c.groups == 1
                && let Some([span, width, taps, stride, pad]) = line
                && stride <= 2
                && pad <= taps
                && ic.is_multiple_of(16)
                && oc.is_multiple_of(4)
                && oc >= 32
                && pixels >= 64
            {
                return Ok(make(
                    "conv_line",
                    pixels.div_ceil(64) * oc.div_ceil(64),
                    128,
                    vec![
                        pixels,
                        span,
                        ic,
                        width,
                        oc,
                        taps,
                        stride,
                        pad,
                        activation(c.activation),
                    ],
                ));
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
            let seven = [kh, kw] == [7, 7] && sx == 1 && sy <= 2;
            let rgb = match ([kh, kw], c.stride, c.pad) {
                ([3, 3], [2, 2], [0..=1, 0..=1]) if w == 2 * ow => Some("conv_rgb"),
                ([6, 6], [2, 2], [2, 2]) if w == 2 * ow => Some("conv_rgb6"),
                ([7, 7], [1, 1], [3, 3]) if (h, w) == (oh, ow) => Some("conv_rgb7"),
                _ => None,
            };
            if (three || five || seven)
                && c.groups == ic as usize
                && ic == oc
                && oc.is_multiple_of(4)
            {
                let span = if (five || seven) && sx == 1 { 4 } else { 2 };
                let tiles = rows * ow.div_ceil(span) * (oc / 4);
                make(
                    if seven {
                        "conv_depthwise7"
                    } else {
                        "conv_depthwise"
                    },
                    tiles.div_ceil(128),
                    128,
                    args,
                )
            } else if c.groups == 1
                && len >= 1024
                && ic == 1
                && oc.is_multiple_of(4)
                && c.stride == [2, 2]
                && ((three && len >= 128 * 1024 && py <= 1 && px <= 1 && h.min(w) >= 3)
                    || ([kh, kw] == [7, 7]
                        && c.pad == [3, 3]
                        && (oh, ow) == (h.div_ceil(2), w.div_ceil(2))))
            {
                let tiles = rows * ow.div_ceil(4) * (oc / 4);
                let entry = if three { "conv_gray3" } else { "conv_gray7" };
                make(entry, tiles.div_ceil(128), 128, args)
            } else if let Some(entry) = rgb
                && c.groups == 1
                && ic == 3
                && oc.is_multiple_of(4)
                && ow.is_multiple_of(4)
            {
                let mut args = args;
                args[3] = 0; // Three channels are implicit. Use this word for the input layout.
                make(entry, (len / 16).div_ceil(128), 128, args)
            } else if three
                && c.groups == 1
                && oc == 8
                && c.stride == [1, 1]
                && c.pad == [1, 1]
                && (h, w) == (oh, ow)
                && ic.is_multiple_of(4)
                && pixels >= 16384
            {
                let lanes = pixels / h * h.div_ceil(4) * 2;
                make("conv_eight", lanes.div_ceil(128), 128, args)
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
                && (ic.is_multiple_of(16)
                    || (ic.is_multiple_of(8) && c.stride != [1, 1] && oc >= 32))
                && oc.is_multiple_of(4)
                && oc >= 24
                && pixels >= 64
                && py <= 1
                && px <= 1
            {
                let entry = if !ic.is_multiple_of(16) {
                    "conv_pipeline8"
                } else if oc <= 32 {
                    "conv_pipeline_narrow"
                } else {
                    "conv_pipeline"
                };
                make(entry, pixels.div_ceil(64) * oc.div_ceil(64), 128, args)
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
            } else if c.groups == 1
                && kh > 1
                && kh == sy
                && kw == 1
                && sx == 1
                && c.pad == [0, 0]
                && w == ow
                && oh.checked_mul(kh) == Some(h)
                && ic.is_multiple_of(16)
                && oc.is_multiple_of(4)
            {
                make(
                    "conv_patches",
                    pixels.div_ceil(32) * oc.div_ceil(32),
                    128,
                    args,
                )
            } else if c.groups == 1
                && [kh, kw] == [2, 2]
                && c.stride == [1, 1]
                && py <= 1
                && px <= 1
                && ic.is_multiple_of(16)
                && (16..=32).contains(&oc)
                && oc.is_multiple_of(4)
                && pixels >= 256
            {
                make("conv_square2", pixels.div_ceil(64), 128, args)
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
        Op::MatMulNBits {
            k,
            n,
            bits,
            block,
            zero_points,
        } => {
            // Blocks contain a power of two whole words, even for 2-bit weights.
            let shift = (block / (32 / bits)).ilog2();
            let mut op = warps(
                "matmul_nbits",
                len,
                vec![
                    len,
                    k as u32,
                    n as u32,
                    bits as u32,
                    shift,
                    u32::from(zero_points),
                ],
            );
            if !zero_points {
                // Supply a valid read-only pointer for the unused zero points.
                op.buffers.insert(3, step.src[2]);
            }
            op
        }
        Op::MatMul { m, k, n } => {
            let (m, k, n) = (m as u32, k as u32, n as u32);
            if let Some(product) = dense(step, m, k, n, None) {
                return Ok(product);
            }
            let batch = len / (m * n);
            make(
                "matmul",
                batch * m.div_ceil(64) * n.div_ceil(64),
                256,
                vec![m, k, n],
            )
        }
        _ => bail!("CUDA does not support {:?}", step.op),
    })
}
