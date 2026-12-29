//! Pack eligible constants and schedule matrix products and attention.
use super::schedule::Launch;
use crate::backend::{Plan, Step};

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
        // A constant matrix maps bit-identical rows to the same output.
        // Scan the live input on every replay. Only adjacent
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
        if op.entry == "attention_short" {
            // Fixed head width frees the width parameter for the reuse flag.
            // Smaller launches already run in a few waves, so skip the scan.
            let (tokens, heads) = (op.params[0], op.params[1]);
            let reuse = tokens.is_multiple_of(4) && op.blocks >= 256;
            if reuse {
                workspace = workspace.max(op.blocks);
                result.push(Launch {
                    entry: "query_changes",
                    blocks: op.blocks,
                    threads: 256,
                    buffers: vec![op.buffers[0], op.buffers[3], scratch],
                    params: vec![tokens, heads],
                    layout: None,
                });
            }
            op.buffers
                .insert(0, if reuse { scratch } else { op.buffers[0] });
            op.params[3] = u32::from(reuse);
            result.push(op);
            continue;
        }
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

pub(super) fn dense(step: &Step, m: u32, k: u32, n: u32, kind: Option<u32>) -> Option<Launch> {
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
