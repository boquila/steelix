use crate::{backend::*, gpu::Wgpu, value::Tensor};

fn attention(tokens: usize, heads: usize, kv_heads: usize, width: usize) -> Op {
    Op::MultiHeadAttention {
        batch: 2,
        tokens,
        heads,
        kv_heads,
        width,
        scale: 0.0625,
    }
}

#[test]
fn transformer_shaders_validate() {
    use wgpu::naga::{front::wgsl, valid};
    for (op, inputs, len) in [
        (
            Op::Reduce {
                kind: Reduction::Sum,
                width: 513,
                inner: 3,
            },
            1,
            6,
        ),
        (Op::GlobalAveragePool { spatial: 257 }, 1, 3),
        (Op::MatMul { m: 3, k: 385, n: 7 }, 2, 42),
        (
            Op::MaxProjection {
                rows: 64,
                k: 128,
                n: 68,
            },
            2,
            136,
        ),
        (Op::Map(Map::TanhGelu), 1, 18),
        (Op::CumSum { width: 3, inner: 2 }, 1, 18),
        (
            Op::RmsNorm {
                width: 768,
                epsilon: 1e-6,
            },
            2,
            768,
        ),
        (
            Op::RmsNorm {
                width: 7,
                epsilon: 1e-5,
            },
            2,
            7 * 65536,
        ),
        (
            Op::RotaryEmbedding {
                heads: 2,
                width: 6,
                positions: 3,
            },
            4,
            12,
        ),
        (
            Op::RotaryEmbedding {
                heads: 3,
                width: 256,
                positions: 2048,
            },
            4,
            768,
        ),
        (attention(64, 3, 1, 256), 4, 2 * 64 * 3 * 256),
        (attention(128, 3, 1, 256), 4, 2 * 128 * 3 * 256),
        (attention(129, 4, 2, 7), 4, 2 * 129 * 4 * 7),
        (attention(131, 2, 2, 516), 4, 2 * 131 * 2 * 516),
    ] {
        let (source, grid) = super::generate(&Step {
            op,
            src: (0..inputs).collect(),
            dst: inputs,
            len,
        });
        assert!(grid.iter().all(|d| (1..=65535).contains(d)));
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}

// Use a single logical step to test the shader independently of importer
// rewrites. compile_imported also exercises the five-binding Vulkan layout.
fn check(op: Op, inputs: &[&[f32]], expected: &[f32]) {
    let len = expected.len();
    let dst = inputs.len();
    let mut slots: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| Slot {
            size: x.len(),
            initial: (i != 0).then(|| x.to_vec()),
        })
        .collect();
    slots.push(Slot {
        size: len,
        initial: None,
    });
    let plan = Plan {
        input: 0,
        input_shape: vec![inputs[0].len()],
        outputs: vec![dst],
        output_shapes: vec![vec![len]],
        slots,
        steps: vec![Step {
            op,
            src: (0..dst).collect(),
            dst,
            len,
        }],
    };
    let mut runner = Wgpu.compile_imported(ImportedPlan(plan)).unwrap();
    let mut out = [Tensor {
        name: "out".into(),
        shape: vec![len],
        data: vec![0.; len],
    }];
    runner.run(inputs[0], &mut out).unwrap();
    for (i, (&a, &b)) in out[0].as_slice().iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 2e-5 * (1. + b.abs()),
            "index {i}: got {a}, expected {b}"
        );
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn projection_upload_spans_two_pages_on_wgpu() {
    // At 1024 columns, row 2048 starts on the second 8 MiB upload page.
    let (k, n) = (2051, 1024);
    let mut weights = vec![0.; k * n];
    let mut expected = vec![0.; n];
    for row in [0, 2047, 2048, 2050] {
        for col in 0..n {
            let value = (row + col) as f32;
            weights[row * n + col] = value;
            expected[col] += value;
        }
    }
    check(
        Op::MatMul { m: 1, k, n },
        &[&vec![1.; k], &weights],
        &expected,
    );
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn transformer_ops_on_wgpu() {
    let x = [-1., 2., 3., 4., 1., 6., 0., -1., 1., 1., 2., 2.];
    check(
        Op::CumSum { width: 3, inner: 2 },
        &[&x],
        &[-1., 2., 2., 6., 3., 12., 0., -1., 1., 0., 3., 2.],
    );
    let gelu = x.map(|v| 0.5 * v * (1. + (0.797_884_6 * (v + 0.044715 * v.powi(3))).tanh()));
    check(Op::Map(Map::TanhGelu), &[&x], &gelu);
    for width in [6, 8] {
        let x: Vec<_> = (0..12 * width).map(|i| (i as f32 - 24.) / 8.).collect();
        let scale: Vec<_> = (0..width).map(|i| i as f32 / 4. - 1.).collect();
        let mut expected = Vec::new();
        for row in x.chunks_exact(width) {
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + 1e-6).sqrt();
            expected.extend(row.iter().zip(&scale).map(|(v, s)| v / rms * s));
        }
        check(
            Op::RmsNorm {
                width,
                epsilon: 1e-6,
            },
            &[&x, &scale],
            &expected,
        );
        let pos: [f32; 6] = [1., -1., 0., 2., 4., 1.];
        let half = width / 2;
        let cos: Vec<_> = (0..3 * half).map(|i| (i as f32).cos()).collect();
        let sin: Vec<_> = (0..3 * half).map(|i| (i as f32).sin()).collect();
        for (r, row) in x.chunks_exact(width).enumerate() {
            for j in 0..half {
                let i = pos[r / 2].clamp(0., 2.) as usize * half + j;
                expected[r * width + j] = row[j] * cos[i] - row[j + half] * sin[i];
                expected[r * width + j + half] = row[j + half] * cos[i] + row[j] * sin[i];
            }
        }
        check(
            Op::RotaryEmbedding {
                heads: 2,
                width,
                positions: 3,
            },
            &[&x, &pos, &cos, &sin],
            &expected,
        );
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn grouped_attention_on_wgpu() {
    for (t, h, kh, w) in [
        (64, 3, 1, 256),
        (85, 4, 2, 256),
        (129, 4, 2, 7),
        (7, 2, 2, 12),
        (5, 2, 1, 67),
    ] {
        let data = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed + i / 17) % 29) as f32 / 32. - 0.5)
                .collect::<Vec<_>>()
        };
        let q = data(2 * t * h * w, 7);
        let k = data(2 * t * kh * w, 9);
        let v = data(2 * t * kh * w, 13);
        let mut bias = data(2 * h * t * t, 19);
        for (i, x) in bias.iter_mut().enumerate() {
            if (t..2 * t).contains(&i) {
                *x = f32::NEG_INFINITY;
            } else if i < t || i % 11 == 0 {
                *x = f32::MIN;
            } else if i % t == 128 {
                *x += 5.;
            }
        }
        let mut out = vec![0.; q.len()];
        for r in 0..2 * t * h {
            let (batch, token, head) = (r / t / h, r / h % t, r % h);
            let kv = |j| ((batch * t + j) * kh + head / (h / kh)) * w;
            let mut scores: Vec<_> = (0..t)
                .map(|j| {
                    let dot = (0..w).map(|d| q[r * w + d] * k[kv(j) + d]).sum::<f32>();
                    dot * 0.0625 + bias[((batch * h + head) * t + token) * t + j]
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::MIN, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - peak).exp());
            let denom = scores.iter().sum::<f32>();
            if denom == 0. {
                continue;
            }
            for d in 0..w {
                out[r * w + d] = (0..t)
                    .map(|j| scores[j] / denom * v[kv(j) + d])
                    .sum::<f32>();
            }
        }
        check(attention(t, h, kh, w), &[&q, &k, &v, &bias], &out);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn long_parallel_reductions_and_independent_matrices_on_wgpu() {
    // Uneven reduction lengths and striding across three output channels.
    let x: Vec<_> = (0..6 * 513).map(|i| (i % 37) as f32 - 18.).collect();
    let sums: Vec<f32> = (0..6)
        .map(|i| (0..513).map(|j| x[(i / 3 * 513 + j) * 3 + i % 3]).sum())
        .collect();
    check(
        Op::Reduce {
            kind: Reduction::Sum,
            width: 513,
            inner: 3,
        },
        &[&x],
        &sums,
    );
    check(
        Op::Reduce {
            kind: Reduction::Mean,
            width: 513,
            inner: 3,
        },
        &[&x],
        &sums.iter().map(|n| n / 513.).collect::<Vec<_>>(),
    );
    let avg: Vec<_> = x
        .as_chunks::<513>()
        .0
        .iter()
        .map(|v| v.iter().sum::<f32>() / 513.)
        .collect();
    check(Op::GlobalAveragePool { spatial: 513 }, &[&x], &avg);
    let b: Vec<_> = (0..2 * 513 * 7).map(|i| (i % 11) as f32 - 5.).collect();
    let expected: Vec<f32> = (0..42)
        .map(|i| {
            (0..513)
                .map(|k| x[i / 7 * 513 + k] * b[(i / 21 * 513 + k) * 7 + i % 7])
                .sum()
        })
        .collect();
    check(Op::MatMul { m: 3, k: 513, n: 7 }, &[&x, &b], &expected);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn adjacent_wide_projections_pool_separately_on_wgpu() {
    // Partial final column tile. Every sample has its maximum at a
    // different end of the window in even and odd columns.
    let n = 4100;
    let x: Vec<_> = (0..4 * 64 * 128).map(|i| (i / 128) as f32).collect();
    let b: Vec<_> = (0..128 * n)
        .map(|i| if i % 2 == 0 { 1. } else { -1. })
        .collect();
    let expected: Vec<_> = (0..4 * n)
        .map(|i| {
            let start = (i / n * 64) as f32;
            if i % 2 == 0 {
                128. * (start + 63.)
            } else {
                -128. * start
            }
        })
        .collect();
    check(
        Op::MaxProjection {
            rows: 64,
            k: 128,
            n,
        },
        &[&x, &b],
        &expected,
    );
}

#[test]
fn attention32_shaders_validate() {
    use wgpu::naga::{front::wgsl, valid};
    for t in (32..=1024).step_by(32) {
        let heads = if t == 32 { 8192 } else { 3 };
        let (source, grid) = super::generate(&Step {
            op: Op::Attention32 { tokens: t },
            src: vec![0, 1, 2, 3],
            dst: 4,
            len: heads * t * 32,
        });
        let groups = heads * t / 4;
        let gx = groups.min(65535);
        assert_eq!(grid, [gx as u32, groups.div_ceil(gx) as u32]);
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn attention32_on_wgpu() {
    for (t, factor) in [(32, 0f32), (96, -0.25), (160, 0.125), (1024, 0.25)] {
        let len = 2 * t * 32;
        // Repeat query rows to keep the independent scalar reference cheap.
        // Distinct heads, channels and keys catch output layout mistakes.
        const PERIOD: usize = 13;
        let data = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed + i / 11) % 113) as f32 / 64. - 0.75)
                .collect::<Vec<_>>()
        };
        let mut q = data(len, 17);
        let mut k = data(len, 31);
        let v = data(len, 47);
        let mut expected = vec![0.; len];
        for h in 0..2 {
            let base = h * t * 32;
            for r in PERIOD..t {
                q.copy_within(
                    base + (r % PERIOD) * 32..base + (r % PERIOD + 1) * 32,
                    base + r * 32,
                );
            }
            k[base + t - 1] = 16.;
            let mut scores = vec![0.; t];
            for r in 0..PERIOD {
                for (j, p) in scores.iter_mut().enumerate() {
                    let mut dot = 0.;
                    for d in 0..32 {
                        dot = q[base + r * 32 + d].mul_add(k[base + d * t + j], dot);
                    }
                    *p = dot * factor;
                }
                let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|p| *p = (*p - peak).exp());
                let sum = scores.iter().sum::<f32>();
                for d in 0..32 {
                    let start = base + d * t;
                    let mut value = 0.;
                    for (j, p) in scores.iter().enumerate() {
                        value = v[start + j].mul_add(*p / sum, value);
                    }
                    for row in (r..t).step_by(PERIOD) {
                        expected[start + row] = value;
                    }
                }
            }
        }
        check(
            Op::Attention32 { tokens: t },
            &[&q, &k, &v, &[factor]],
            &expected,
        );
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn short_projection_tiles_do_not_cross_batch_edges() {
    // The final tile has a single valid row in each matrix.
    let (m, k, n) = (129, 384, 256);
    let x: Vec<_> = (0..2 * m * k).map(|i| (i / k) as f32).collect();
    let w: Vec<_> = (0..2 * k * n)
        .map(|i| if i < k * n { 1. } else { -2. })
        .collect();
    let expected: Vec<_> = (0..2 * m * n)
        .map(|i| (i / n * k) as f32 * if i < m * n { 1. } else { -2. })
        .collect();
    check(Op::MatMul { m, k, n }, &[&x, &w], &expected);
}
