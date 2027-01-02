//! Pack eligible constants and schedule matrix products and attention.
use super::schedule::Launch;
use crate::backend::{Plan, Step};

// Match the reduction order and scratch layout of GROUP in tools/cuda/src/dense.rs.
pub(super) const DOT_GROUP: u32 = 256;
pub(super) const SPLIT_K_MIN: u32 = 768;

fn tiles_64(m: u32, n: u32) -> u32 {
    m.div_ceil(64) * n.div_ceil(64)
}

// The low 16 bits must be zero to preserve all weight bits in BF16.
// Keep subnormal weights and very large weights in FP32. Even if the
// input split loses 2^-126 per term, 2^23 terms with weights up to
// 2^64 contribute at most 2^-39 in total. The tensor size limit and
// the minimum of 32 columns cap the reduction length at 2^23.
pub(super) fn packable_bf16(values: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 1024 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports the vector instructions used in this scan.
        return unsafe { scan_avx2(values) };
    }
    scan_words(values)
}

#[inline(always)]
fn scan_words(values: &[f32]) -> bool {
    const MAX: u32 = (127 + 64) << 23;
    let bad = values.iter().fold(0u32, |bad, x| {
        let bits = x.abs().to_bits();
        let subnormal = (bits != 0) & (bits < f32::MIN_POSITIVE.to_bits());
        bad | bits | u32::from((bits > MAX) | subnormal)
    });
    bad & 0xffff == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_avx2(values: &[f32]) -> bool {
    scan_words(values)
}

// The shared row-selection pass can reduce a projection to a single
// row. Require tiled FP32 products so that a smaller grid never changes
// the original 256-term accumulation order or switches off Tensor Cores.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
pub(super) fn tiled_projections(plan: &Plan) -> bool {
    let mut found = false;
    for step in &plan.steps {
        let crate::backend::Op::MatMul { m, k, n } = step.op else {
            continue;
        };
        // On short sequences the extra selections cost more than the saved rows.
        if m < 128 || k < 32 || !k.is_multiple_of(16) || n < 16 || !n.is_multiple_of(4) {
            return false;
        }
        if k.is_multiple_of(128)
            && n.is_multiple_of(32)
            && step.len == m * n
            && plan.slots[step.src[1]].initial.as_deref().is_some_and(|w| {
                w.len() == k * n
                    && w.get(..32).is_some_and(packable_bf16)
                    && packable_bf16(&w[32..])
            })
        {
            return false;
        }
        found = true;
    }
    found
}

// Each pair of rows becomes one row of packed words. Load a complete
// chunk before writing it, as the first output row overlaps its input.
pub(super) fn pack_rows(weights: &mut Vec<f32>, n: usize) {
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

// Validate the physical layout after shape specialization and any join fusions.
pub(super) fn panel_shape(op: &Launch) -> Option<(usize, usize)> {
    let &[m, k, n, NO_BIAS] = op.params.as_slice() else {
        return None;
    };
    (op.entry == "matmul_pipeline"
        && m >= 32
        && k.is_multiple_of(128)
        && n.is_multiple_of(32)
        && op.blocks == tiles_64(m, n))
    .then_some((k as usize, n as usize))
}

fn use_panels(op: &mut Launch) {
    op.entry = "matmul_panels";
    op.blocks = op.params[0].div_ceil(16) * (op.params[2] / 32);
    // The scan pass replaces the dummy pointer if needed.
    op.params[3] = 0;
}

// Only the load path can request a copy of the packed words. If a
// changed layout needs FP32, restore the original bits in-place.
pub(super) fn install(
    uses: &[usize],
    plan: &mut Plan,
    ops: &mut [Launch],
    id: usize,
    n: usize,
    words: usize,
    download: impl FnOnce(&mut [f32]) -> crate::Result<()>,
) -> crate::Result<()> {
    let Some(slot) = plan.slots.get_mut(id) else {
        return Ok(());
    };
    if !slot.initial.as_ref().is_some_and(Vec::is_empty) {
        return Ok(());
    }
    anyhow::ensure!(
        n > 0
            && n.is_multiple_of(32)
            && slot.size.is_multiple_of(n)
            && (slot.size / n).is_multiple_of(128)
            && words == slot.size / 2 + n / 32,
        "invalid resident panel dimensions"
    );
    let k = slot.size / n;
    if uses[id] == 1
        && let Some(op) = ops
            .iter_mut()
            .find(|op| op.buffers.get(1) == Some(&id) && panel_shape(op) == Some((k, n)))
    {
        slot.size = words;
        use_panels(op);
    } else if uses[id] == 1
        && let Some(op) = ops.last_mut()
        && op.buffers.get(1) == Some(&id)
        && linear_shape(op) == Some((k, n))
    {
        // A terminal linear projection cannot acquire a trailing
        // bias or activation while fusing the remaining operations.
        slot.size = words;
        op.entry = "linear_packed";
    } else {
        let mut data = vec![0.; slot.size];
        download(&mut data[..slot.size / 2])?;
        for row in (0..k / 2).rev() {
            for col in 0..n {
                let bits = data[row * n + col].to_bits();
                data[2 * row * n + col] = f32::from_bits(bits << 16);
                data[(2 * row + 1) * n + col] = f32::from_bits(bits & 0xffff0000);
            }
        }
        slot.initial = Some(data);
    }
    Ok(())
}

// Only rewrite exclusive constants in owned imported plans. Each task
// owns both the matrix and its launch and needs no second matrix buffer.
pub(super) fn pack(uses: &[usize], plan: &mut Plan, launches: &mut [Launch]) {
    use rayon::prelude::*;
    let mut candidates: Vec<_> = (0..plan.slots.len()).map(|_| None).collect();
    for op in launches {
        let Some((k, n)) = panel_shape(op) else {
            continue;
        };
        let id = op.buffers[1];
        let Some(weights) = &plan.slots[id].initial else {
            continue;
        };
        if uses[id] == 1
            && weights.len() >= 32
            && weights.len() == k * n
            && packable_bf16(&weights[..32])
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
            if !packable_bf16(&weights[32..]) {
                return;
            }
            pack_rows(weights, op.params[2] as usize);
            slot.size = weights.len();
            use_panels(op);
        });
}

pub(super) fn linear_shape(op: &Launch) -> Option<(usize, usize)> {
    let &[m @ 1..=8, k, n, NO_BIAS] = op.params.as_slice() else {
        return None;
    };
    (op.entry == "linear"
        && k.is_multiple_of(128)
        && n.is_multiple_of(32)
        && op.blocks == m * n.div_ceil(8))
    .then_some((k as usize, n as usize))
}

// Run after fusion so a trailing bias and activation can still be folded
// into the original kernel. Only the weight storage changes, not the math.
pub(super) fn pack_linear(uses: &[usize], plan: &mut Plan, launches: &mut [Launch]) {
    for op in launches {
        let Some((k, n)) = linear_shape(op) else {
            continue;
        };
        let id = op.buffers[1];
        if uses[id] != 1 {
            continue;
        }
        let slot = &mut plan.slots[id];
        let Some(weights) = &mut slot.initial else {
            continue;
        };
        if weights.len() >= 32
            && weights.len() as u64 == k as u64 * n as u64
            && packable_bf16(&weights[..32])
            && packable_bf16(&weights[32..])
        {
            pack_rows(weights, n);
            slot.size = weights.len();
            op.entry = "linear_packed";
        }
    }
}

// Plain products and pointwise convolutions use the same matrix tiles.
// The no-bias mode takes a dummy, read-only pointer in the bias position.
pub(super) const NO_BIAS: u32 = 5;

// Combine three products only when all inputs can be read concurrently.
// The physical plan may have recycled a destination as a later source.
fn projections(a: &Launch, rest: &[Launch], processors: u32) -> Option<Launch> {
    use super::fuse::{BIAS_FIRST, NO_SKIP};
    let [b, c, ..] = rest else { return None };
    let &[m, k, n, kind] = a.params.as_slice() else {
        return None;
    };
    if !matches!(a.entry, "matmul_pipeline" | "matmul_post")
        || b.entry != "matmul_pipeline"
        || b.params != [m, k, n, NO_BIAS]
        || c.entry != a.entry
        || c.params != a.params
        || [b, c]
            .iter()
            .any(|op| op.blocks != a.blocks || op.buffers[0] != a.buffers[0])
    {
        return None;
    }
    let mut buffers = vec![a.buffers[0], a.buffers[1], b.buffers[1], c.buffers[1]];
    let mut params = vec![m, k, n];
    let mut blocks = a.blocks * 3;
    let entry = if a.entry == "matmul_post" {
        // A wider grid can replace three split reductions. Keep the
        // split path for long, narrow products with few columns.
        if kind & !BIAS_FIRST != NO_SKIP || m < 128 || k < SPLIT_K_MIN || k > n {
            return None;
        }
        buffers.extend([a.buffers[2], c.buffers[2]]);
        params.push(kind);
        // The tall tile does 50% more work per block. Require six full
        // waves and no extra work after rounding up to whole waves.
        let taller = blocks / m.div_ceil(64) * m.div_ceil(96);
        if n.is_multiple_of(64)
            && taller / 6 >= processors
            && 3 * taller.div_ceil(processors) <= 2 * blocks.div_ceil(processors)
        {
            blocks = taller;
            "matmul_three_bias_tall"
        } else {
            "matmul_three_bias"
        }
    } else if kind == NO_BIAS {
        "matmul_three"
    } else {
        return None;
    };
    for op in [a, b, c] {
        let dst = *op.buffers.last()?;
        if buffers.contains(&dst) {
            return None;
        }
        buffers.push(dst);
    }
    Some(Launch {
        entry,
        blocks,
        threads: 128,
        buffers,
        params,
        layout: None,
    })
}

// Batch two or three projections of a common input panel in the same grid.
// One block still owns one 16x32 tile of a single output. All weights are
// immutable, and no output may overlap another operand in the group.
fn panel_group(a: &Launch, rest: &[Launch]) -> Option<(Launch, usize)> {
    let source = a.buffers[0];
    let matches = |op: &Launch| {
        op.entry == "matmul_panels"
            && op.buffers[0] == source
            && op.params[..2] == a.params[..2]
            && scan_panels(&op.params) == scan_panels(&a.params)
    };
    let b = rest.first().filter(|op| matches(op))?;
    let c = rest.get(1).filter(|op| matches(op));
    let mut buffers = vec![
        source,
        a.buffers[2],
        a.buffers[1],
        b.buffers[1],
        c.unwrap_or(a).buffers[1],
    ];
    for op in [Some(a), Some(b), c].into_iter().flatten() {
        let dst = op.buffers[3];
        if buffers.contains(&dst) {
            return None;
        }
        buffers.push(dst);
    }
    // A pair's third column range is empty. Supply a valid unused pointer.
    if c.is_none() {
        buffers.push(a.buffers[3]);
    }
    let params = vec![
        a.params[0],
        a.params[1],
        a.params[2],
        b.params[2],
        c.map_or(0, |op| op.params[2]),
        a.params[3],
    ];
    Some((
        Launch {
            entry: "matmul_panels_group",
            blocks: a.blocks + b.blocks + c.map_or(0, |op| op.blocks),
            threads: 128,
            buffers,
            params,
            layout: None,
        },
        1 + usize::from(c.is_some()),
    ))
}

// Each block writes one byte for four rows. A product reads those
// bytes together as one 32-bit flag per panel of 16 rows.
fn panel_scan(m: u32, k: u32, src: usize, scratch: usize, workspace: &mut u32) -> Launch {
    *workspace = (*workspace).max(m / 16);
    Launch {
        entry: "panel_changes",
        blocks: m / 4,
        threads: 128,
        buffers: vec![src, scratch],
        params: vec![k],
        layout: None,
    }
}

// Compare the residual itself when it also feeds the next skip.
// Its normalization can turn different rows into equal ones. Equal
// residuals prove both paths equal through the next normalization.
fn shared_residual(before: &[Launch], tail: &[Launch], scratch: usize) -> Option<usize> {
    let first = before.last()?;
    let [pair, _, down, norm, triple, ..] = tail else {
        return None;
    };
    if first.entry != "rms_norm_next"
        || norm.entry != first.entry
        || triple.entry != "matmul_panels_group"
        || first.buffers.contains(&scratch)
        || tail[..5].iter().any(|op| op.buffers.contains(&scratch))
    {
        return None;
    }
    let shape = &pair.params[..2];
    let skip = first.buffers[4];
    (first.params[..2] == *shape
        && first.buffers[5] == pair.buffers[0]
        && down.params[2] == shape[1]
        && norm.params[..2] == *shape
        && norm.buffers[0] == down.buffers[3]
        && norm.buffers[2] == skip
        && !down.buffers.contains(&skip)
        && triple.params[..2] == *shape
        && triple.params[4] != 0
        && triple.params[5] == 0
        && triple.buffers[..2] == [norm.buffers[5]; 2])
        .then_some(skip)
}

// A private key can keep four adjacent channels in one aligned vector
// from its producer through every query tile. No extra storage or copy.
pub(super) fn pair_keys(ops: &mut [Launch], outputs: &[usize]) {
    for i in 1..ops.len() {
        let rows = match ops[i].entry {
            "attention64" => 8,
            "attention64_wide" => 16,
            _ => continue,
        };
        let (before, tail) = ops.split_at_mut(i - 1);
        let [prep, att, after @ ..] = tail else {
            unreachable!()
        };
        let &[tokens @ 128..=320, queries, heads, _] = att.params.as_slice() else {
            continue;
        };
        let &[q, key, v, dst] = att.buffers.as_slice() else {
            continue;
        };
        let groups = att.blocks / tokens.div_ceil(rows);
        let blocks = groups * tokens.div_ceil(16);
        if queries != tokens
            || heads == 0
            || groups == 0
            || !groups.is_multiple_of(heads)
            || groups * tokens.div_ceil(rows) != att.blocks
            || [q, v, dst].contains(&key)
            || outputs.contains(&key)
        {
            continue;
        }
        // Both producers check disjoint writes, scale order and strides
        // before scheduling. Only the key changes representation.
        let entry = match prep.entry {
            "rotary_pair"
                if prep.params[1] == tokens
                    && prep.blocks == blocks
                    && prep.buffers[4..] == [q, key] =>
            {
                "rotary_pair_packed"
            }
            "attention_inputs"
                if prep.params[..2] == [tokens, heads]
                    && prep.blocks == groups * tokens.div_ceil(32)
                    && prep.buffers[4..] == [q, key, v] =>
            {
                "attention_inputs_packed"
            }
            _ => continue,
        };
        if prep.buffers[..4].contains(&key)
            || before
                .iter()
                .chain(after.iter())
                .any(|op| op.buffers.contains(&key))
        {
            continue;
        }
        prep.entry = entry;
        att.entry = "attention64_packed";
        att.blocks = blocks;
    }
}

// Pair equal, private products feeding a GELU gate. After scan
// sharing the next projection either reads every row or skips exactly
// the same 16-row panels. No intervening launch can change the flags.
pub(super) fn private_gates(ops: &mut Vec<Launch>, outputs: &[usize], scratch: usize) -> usize {
    use super::schedule::{MUL, TANH_GELU};

    let mut words = 0;
    let mut i = 0;
    while i + 2 < ops.len() {
        let (before, tail) = ops.split_at(i);
        let [pair, act, down, after @ ..] = tail else {
            unreachable!()
        };
        i += 1;
        if pair.entry != "matmul_panels_group"
            || act.entry != "elementwise_chain"
            || down.entry != "matmul_panels"
        {
            continue;
        }
        let &[m, k, n, width, 0, reuse] = pair.params.as_slice() else {
            continue;
        };
        let &[x, flags, left, right, _, first, second, _] = pair.buffers.as_slice() else {
            continue;
        };
        let &[a, _, b, _, tmp] = act.buffers.as_slice() else {
            continue;
        };
        let len = m * n;
        let private = [first, second, tmp];
        if n != width
            || reuse > 1
            || act.params != [len, TANH_GELU, len, MUL, len, 0]
            || down.params[..2] != [m, n]
            || down.params[3] != reuse
            || down.buffers[0] != tmp
            || (reuse != 0 && down.buffers[2] != flags)
            || pair.buffers.contains(&tmp)
            || private.contains(&down.buffers[1])
            || private.contains(&down.buffers[3])
            || outputs.iter().any(|id| private.contains(id))
            || before
                .iter()
                .chain(after)
                .any(|op| op.buffers.iter().any(|id| private.contains(id)))
        {
            continue;
        }
        let (gate, other) = if (a, b) == (first, second) {
            (left, right)
        } else if (a, b) == (second, first) {
            (right, left)
        } else {
            continue;
        };
        let fused = Launch {
            entry: "matmul_gate_wide",
            blocks: m.div_ceil(16) * (n / 32),
            threads: 128,
            buffers: vec![x, gate, flags, other, tmp],
            params: vec![m, k, n, reuse],
            layout: None,
        };
        // A wide gate and its reduction amortize one comparison even
        // on shorter grids. Neither original product used the workspace.
        if reuse == 0 && (128..384).contains(&m) && m.is_multiple_of(16) && k >= 768 && n >= 1024 {
            let residual = shared_residual(before, tail, scratch);
            ops[i - 1] = panel_scan(m, k, residual.unwrap_or(x), scratch, &mut words);
            ops[i] = fused;
            ops[i].buffers[2] = scratch;
            ops[i].params[3] = 1;
            ops[i + 1].buffers[2] = scratch;
            ops[i + 1].params[3] = 1;
            if residual.is_some() {
                ops[i + 3].buffers[1] = scratch;
                ops[i + 3].params[5] = 1;
            }
            i += 1;
        } else {
            ops[i - 1] = fused;
            ops.remove(i);
        }
    }
    words as usize
}

fn scan_panels(params: &[u32]) -> bool {
    let (m, k, n) = (params[0], params[1], params[2]);
    m >= 384 && m.is_multiple_of(16) && k >= 384 && n >= 256
}

// Smaller row tiles expose more parallel work on small grids. Split
// products already distribute the dot product across blocks, so shrink
// those tiles only when this also avoids an empty half of the last tile.
fn compact_tile(op: &mut Launch, processors: u32) {
    let m = op.params[0];
    let small = op.params[1] > DOT_GROUP && op.blocks <= processors + processors / 2;
    op.entry = match op.entry {
        "matmul_post" if small => "matmul_compact_post",
        "matmul_three" if small => "matmul_compact_three",
        "matmul_split" if op.blocks <= 2 * processors && (1..=32).contains(&(m % 64)) => {
            "matmul_compact_split"
        }
        _ => return,
    };
    // Preserve batches, column tiles, projections and reduction groups.
    op.blocks = op.blocks / m.div_ceil(64) * m.div_ceil(32);
}

// On a short grid, four smaller blocks can run at once instead of
// leaving processors idle. Keep the 64-row tiles for larger products.
fn square_tile(op: &mut Launch, processors: u32) {
    let (m, k, n) = (op.params[0], op.params[1], op.params[2]);
    if op.blocks <= processors / 2 || (k <= 384 && op.blocks <= processors + processors / 2) {
        let batch = op.blocks / tiles_64(m, n);
        op.entry = if op.entry == "matmul_join" {
            "matmul_join_square"
        } else {
            "matmul_square"
        };
        op.blocks = batch * m.div_ceil(32) * n.div_ceil(32);
    }
}

// Two adjacent column tiles can share their input rows. A short last
// wave can cost more than the saved loads. The longer erf activation
// needs almost complete waves to benefit.
fn wide_post(op: &mut Launch, processors: u32) {
    use super::schedule::{ERF_GELU, GELU, MUL};
    // Each 96-row block computes 50% more outputs. Require enough
    // whole waves to cover the same outputs without extra work.
    let (m, k, n) = (op.params[0], op.params[1], op.params[2]);
    if n >= 384 && n.is_multiple_of(64) {
        let taller = op.blocks / m.div_ceil(64) * m.div_ceil(96);
        // Smaller widths need six full waves of nonexpanding products.
        // Leave GELU projections available to the wide tile below.
        let occupied = if n >= 1024 {
            k >= 1024 && taller >= processors
        } else {
            k >= n && taller / 6 >= processors && !matches!(op.params[3], GELU | ERF_GELU)
        };
        if occupied && 3 * taller.div_ceil(processors) <= 2 * op.blocks.div_ceil(processors) {
            op.entry = "matmul_stripe_post";
            op.blocks = taller;
            return;
        }
    }
    let blocks = op.blocks / 2;
    let waves = blocks.next_multiple_of(processors);
    let filled = 8 * blocks >= 7 * waves;
    let occupied = match op.params[3] {
        GELU => filled,
        // Keep scaled residuals on the wide tile only for one to four
        // nearly full waves. Split and taller grids already took priority.
        MUL => filled && n >= 384 && k >= n && (processors..=4 * processors).contains(&blocks),
        ERF_GELU => 32 * blocks >= 31 * waves,
        _ => false,
    };
    if occupied && op.params[1] > DOT_GROUP && op.params[2].is_multiple_of(128) {
        op.entry = "matmul_wide_post";
        op.threads = 256;
        op.blocks = blocks;
    }
}

// A zero flag certifies that a panel repeats the preceding row. The
// packed products copy that row exactly. Keep the same flags through
// row-wise operations only when every varying operand is covered.
fn share_scans(ops: &mut Vec<Launch>) {
    use super::schedule::{MUL, TANH_GELU};

    let mut same = std::collections::HashMap::new();
    let mut rows = 0;
    let mut norm = None;
    ops.retain_mut(|op| {
        let prior = norm.take();
        match (op.entry, &op.params[..], &op.buffers[..]) {
            ("panel_changes", &[k], &[x, _]) => {
                let m = op.blocks * 4;
                if m == rows && same.get(&x) == Some(&k) {
                    return false;
                }
                rows = m;
                same.clear();
                same.insert(x, k);
                // Check the input of a row norm so the flags also apply
                // to that input if it is later added as a residual.
                if let Some((src, dst, height, width)) = prior
                    && (x, m, k) == (dst, height, width)
                {
                    op.buffers[0] = src;
                    same.insert(src, k);
                }
            }
            ("rms_norm_unrolled", &[m, k, _], &[x, _, dst]) => {
                norm = Some((x, dst, m, k));
                if m == rows && same.get(&x) == Some(&k) {
                    same.insert(dst, k);
                } else {
                    same.clear();
                }
            }
            ("matmul_panels_group", &[m, k, n, p, 0, 1], &[x, _, _, _, _, a, b, _])
                if m == rows && same.get(&x) == Some(&k) =>
            {
                same.insert(a, n);
                same.insert(b, p);
            }
            ("elementwise_chain", &[len, TANH_GELU, _, MUL, width, 0], &[x, _, y, _, dst])
                if width == len
                    && rows != 0
                    && len.is_multiple_of(rows)
                    && same.get(&x) == Some(&(len / rows))
                    && same.get(&y) == Some(&(len / rows)) =>
            {
                same.insert(dst, len / rows);
            }
            ("matmul_panels", &[m, k, n, 1], &[x, _, _, dst])
                if m == rows && same.get(&x) == Some(&k) =>
            {
                same.insert(dst, n);
            }
            ("rms_norm_residual", &[m, k, _], &[x, _, skip, dst])
                if m == rows && same.get(&x) == Some(&k) && same.get(&skip) == Some(&k) =>
            {
                same.insert(dst, k);
            }
            // This also discards the proof on any other scratch use.
            _ => same.clear(),
        }
        true
    });
}

// Keep the residual for later readers as well as the next normalized
// result. The second pass may have a different scale and epsilon.
fn rms_pair(a: &mut Launch, b: &Launch) -> bool {
    if a.entry != "rms_norm_residual" || b.entry != "rms_norm_unrolled" {
        return false;
    }
    let (&[rows, width, _], &[r, w, eps]) = (a.params.as_slice(), b.params.as_slice()) else {
        return false;
    };
    let (&[x, scale, skip, residual], &[src, next, dst]) =
        (a.buffers.as_slice(), b.buffers.as_slice())
    else {
        return false;
    };
    if (r, w) != (rows, width)
        || residual != src
        || residual == dst
        || [x, scale, skip, next]
            .iter()
            .any(|&id| id == residual || id == dst)
    {
        return false;
    }
    a.entry = "rms_norm_next";
    a.buffers.insert(3, next);
    a.buffers.push(dst);
    a.params.push(eps);
    true
}

// For a long contraction, let the 96-row blocks fill complete waves.
// Split only the remaining rows into 256-term groups. Run those rows
// first so both existing split kernels start at the original pointers.
fn stripe_start(op: &Launch, processors: u32) -> Option<u32> {
    use super::fuse::{BIAS_FIRST, SKIP_FIRST};

    let &[m, k, n, post] = op.params.as_slice() else {
        return None;
    };
    if op.entry != "matmul_post"
        || post & !(BIAS_FIRST | SKIP_FIRST) != super::schedule::MUL
        || n < 512
        || !n.is_multiple_of(64)
        || k < 2048
        || k < n
        || op.blocks != tiles_64(m, n)
        || op.blocks <= 3 * processors
        || op.buffers.len() != 6
        || op.buffers[..5].contains(&op.buffers[5])
    {
        return None;
    }
    let columns = n / 64;
    let waves = m.div_ceil(96) * columns / processors;
    let full = waves * processors / columns;
    let short = m.checked_sub(full * 96)?;
    let blocks = tiles_64(short, n);
    // A regular tall grid may cost no more waves than the original.
    // Otherwise distribute at most 3/4 of a wave of short tiles.
    if short == 0
        || 3 * (waves + 1) <= 2 * op.blocks.div_ceil(processors)
        || blocks * 4 > processors * 3
    {
        return None;
    }
    Some(short)
}

// When a wide GELU projection leaves over an eighth of the available
// blocks idle, extra parallel work can pay for a second launch.
fn split_expansion(op: &Launch, processors: u32) -> bool {
    use super::schedule::{ERF_GELU, GELU};
    let &[m, k, n, kind] = op.params.as_slice() else {
        return false;
    };
    op.entry == "matmul_post"
        && matches!(kind & !super::fuse::BIAS_FIRST, GELU | ERF_GELU)
        && m >= 128
        && n / 2 >= k
        && n.is_multiple_of(64)
        && op.blocks <= 4 * processors
        && 8 * op.blocks < 7 * op.blocks.next_multiple_of(processors)
}

// Give each 256-term group its own block on short grids and underfilled
// expansions. The second launch adds the groups in their original order.
// The stream reuses at most 24 MiB of scratch.
pub(super) fn split(
    launches: Vec<Launch>,
    scratch: usize,
    processors: u32,
) -> (Vec<Launch>, usize) {
    const LIMIT: u32 = 24 * 1024 * 1024 / size_of::<f32>() as u32;
    let mut result = Vec::with_capacity(launches.len());
    let mut workspace = 0;
    let mut previous = None;
    let processors = processors.max(1);
    let mut iter = launches.into_iter();
    while let Some(mut op) = iter.next() {
        // A constant matrix maps bit-identical rows to the same output.
        // Scan the live input on every replay. Only adjacent
        // projections reading the same matrix can share the scan.
        if matches!(op.entry, "matmul_panels" | "matmul_panels_post") {
            if scan_panels(&op.params) {
                let (m, k) = (op.params[0], op.params[1]);
                let source = op.buffers[0];
                let identity = (source, m, k);
                if previous != Some(identity) {
                    result.push(panel_scan(m, k, source, scratch, &mut workspace));
                }
                previous = Some(identity);
                op.buffers[2] = scratch;
                op.params[3] = 1;
            } else {
                previous = None;
            }
            if op.entry == "matmul_panels"
                && let Some((group, consumed)) = panel_group(&op, iter.as_slice())
            {
                result.push(group);
                let _ = iter.nth(consumed - 1);
            } else {
                // Each wide block reuses the split input across twice as many
                // columns. Leave small grids and the repeated-row scan alone.
                if op.params[3] == 0
                    && op.params[2].is_multiple_of(64)
                    && op.blocks / 2 >= 9 * processors
                {
                    if op.entry == "matmul_panels" {
                        op.buffers.insert(2, op.buffers[0]);
                        op.params[3] = NO_BIAS;
                    } else {
                        op.buffers.remove(2);
                        op.params.remove(3);
                    }
                    op.entry = "matmul_panels_wide";
                    op.blocks /= 2;
                }
                result.push(op);
            }
            continue;
        }
        previous = None;
        if op.entry == "conv_depthwise"
            && let &[pixels, h, w, _, oh, ow, c, 3, 3, 1, 1, py, px, ..] = op.params.as_slice()
        {
            // Reuse vertical neighbors when at least seven of nine outputs
            // per tile are useful on average. Partial tiles need a larger
            // grid to cover the cost of the edge checks.
            let tiles = pixels / (oh * ow) * oh.div_ceil(3) * ow.div_ceil(3);
            let blocks = (tiles * (c / 2)).div_ceil(128);
            let waves = if pixels == 9 * tiles { 2 } else { 3 };
            if (h, w) == (oh, ow)
                && [py, px] == [1, 1]
                && pixels >= 7 * tiles
                && blocks / waves >= processors
            {
                op.entry = "conv_depthwise_box";
                op.blocks = blocks;
            } else if ow >= 4 && c >= 192 {
                let blocks = (pixels / ow * ow.div_ceil(4) * (c / 4)).div_ceil(128);
                if blocks / 4 >= processors {
                    op.entry = "conv_depthwise4";
                    op.blocks = blocks;
                }
            }
        }
        // Share keys and values across more queries once there are
        // enough blocks to fill the device with the wider tile.
        if op.entry == "attention64" && op.blocks >= 4 * processors {
            let queries = op.params[1];
            if queries >= 16 {
                op.blocks = op.blocks / queries.div_ceil(8) * queries.div_ceil(16);
                op.entry = "attention64_wide";
            }
        }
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
        if let Some(mut triple) = projections(&op, iter.as_slice(), processors) {
            compact_tile(&mut triple, processors);
            result.push(triple);
            let _ = iter.nth(1);
            continue;
        }
        if matches!(op.entry, "matmul_pipeline" | "matmul_join")
            && let &[m, k, n, ..] = op.params.as_slice()
            && k <= DOT_GROUP
        {
            // Keep tiny products on 16-row tiles. With more work per
            // block, a 64x32 tile reuses inputs across four times as many
            // rows and needs just one group of accumulators. On large
            // grids use it only if it saves at least 1/4 of the columns.
            let small = op.blocks <= processors;
            let half_width = if small {
                k >= 128 && op.blocks >= processors.div_ceil(4)
            } else {
                op.blocks <= processors + processors / 2 || 2 * n.div_ceil(32) <= 3 * n.div_ceil(64)
            };
            if op.entry == "matmul_pipeline" && half_width {
                op.entry = "matmul_half_width";
                op.blocks = op.blocks / n.div_ceil(64) * n.div_ceil(32);
            } else if op.entry == "matmul_pipeline" && n >= 128 && op.blocks / 8 >= processors {
                // Large grids can reuse the single-group reduction without
                // doubling the number of blocks across full-width rows.
                op.entry = "matmul_one_group";
            } else if small {
                let batch = op.blocks / tiles_64(m, n);
                op.entry = if op.entry == "matmul_join" {
                    "matmul_join_short"
                } else {
                    "matmul_short"
                };
                op.blocks = batch * m.div_ceil(16) * n.div_ceil(32);
            }
        }
        let short = stripe_start(&op, processors);
        // Split a gated product while at least one quarter of
        // the second wave would be idle.
        let gated = op.entry == "matmul_gated_residual";
        let limit = if gated {
            7 * processors / 4
        } else {
            processors + processors / 2
        };
        if (gated || matches!(op.entry, "matmul_pipeline" | "matmul_post"))
            && let &[m, k, n, kind] = op.params.as_slice()
            && k >= SPLIT_K_MIN
            && (op.blocks <= limit || short.is_some() || split_expansion(&op, processors))
        {
            let batch = op.blocks / tiles_64(m, n);
            let len = batch * short.unwrap_or(m) * n;
            let parts = k.div_ceil(DOT_GROUP);
            if len <= LIMIT / parts {
                workspace = workspace.max(len * parts);
                if gated {
                    // The gate belongs to the input. Finish with bias + skip
                    // only, preserving the existing 256-term accumulation.
                    let &[_, _, _, bias, skip, dst] = op.buffers.as_slice() else {
                        unreachable!()
                    };
                    op.entry = "matmul_gated_split";
                    op.blocks *= parts;
                    op.buffers.truncate(3);
                    op.buffers.push(scratch);
                    result.push(op);
                    result.push(Launch {
                        entry: "matmul_finish_post",
                        blocks: len.div_ceil(512),
                        threads: 128,
                        buffers: vec![scratch, bias, bias, skip, dst],
                        params: vec![len, k, n, super::schedule::ADD],
                        layout: None,
                    });
                    continue;
                }
                // Only shorten the original product once the split is
                // accepted and the scratch budget covers every group.
                let stripe = short.map(|start| {
                    op.params[0] = start;
                    op.blocks = tiles_64(start, n);
                    Launch {
                        entry: "matmul_stripe_tail",
                        blocks: (m - start) / 96 * (n / 64),
                        threads: 128,
                        buffers: op.buffers.clone(),
                        params: vec![m - start, k, n, kind, start],
                        layout: None,
                    }
                });
                let finish = Launch {
                    entry: if op.entry == "matmul_post" {
                        "matmul_finish_post"
                    } else {
                        "matmul_finish"
                    },
                    blocks: len.div_ceil(512),
                    threads: 128,
                    buffers: std::iter::once(scratch)
                        .chain(op.buffers[2..].iter().copied())
                        .collect(),
                    params: vec![len, k, n, kind],
                    layout: None,
                };
                op.entry = "matmul_split";
                op.blocks *= parts;
                op.buffers.truncate(2);
                op.buffers.push(scratch);
                op.params[3] = len;
                compact_tile(&mut op, processors);
                result.extend([op, finish]);
                result.extend(stripe);
                continue;
            }
        }
        if op.entry == "matmul_post" {
            compact_tile(&mut op, processors);
        }
        match op.entry {
            "matmul_post" => wide_post(&mut op, processors),
            "matmul_pipeline" | "matmul_join" => square_tile(&mut op, processors),
            "wino_fused" | "wino_wide" | "wino_short" | "wino_short_add" | "wino_fused_add"
            | "wino_wide_add" => super::winograd::tune(&mut op, processors),
            _ => {}
        }
        result.push(op);
    }
    if workspace != 0 {
        share_scans(&mut result);
    }
    // Scan sharing relies on the individual normalization steps.
    result.dedup_by(|b, a| rms_pair(a, b));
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
        (entry, batch * tiles_64(m, n))
    } else if kind.is_some()
        && batch == 1
        && m >= 16
        && n >= 32
        && n.is_multiple_of(4)
        && k >= 28
        && k % 16 == 12
    {
        // Preserve the bias-first reduction of the general convolution.
        ("matmul_pointwise", tiles_64(m, n))
    } else if kind.is_none() && (m < 16 || n < 16 || k < 8) {
        ("matmul_small", batch * (m * n).div_ceil(128))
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
