mod channel;
mod long;

use super::{
    matrix::{DOT_GROUP, NO_BIAS},
    schedule::{ADD, DIV, ERF_GELU, GELU, Launch, MUL, TANH_GELU},
};
use crate::backend::Plan;

// The packing passes inspect uses by slot. Fusion needs each step's
// output count in launch order. Both include retained outputs.
pub(super) fn consumers(plan: &Plan) -> (Vec<usize>, Vec<usize>) {
    let uses = plan.uses();
    let counts = plan.steps.iter().map(|s| uses[s.dst]).collect();
    (uses, counts)
}

// Upload NCHW pixels into the slot that would have held the permuted RGB
// data. Discard the permutation only if both logical values have one consumer.
pub(super) fn planar_rgb(plan: &mut Plan, ops: &mut Vec<Launch>) {
    use crate::backend::Op;
    let [first, second, ..] = &plan.steps[..] else {
        return;
    };
    let (Op::Permute { shape, strides }, Op::Conv(c)) = (&first.op, &second.op) else {
        return;
    };
    let [permute, conv, ..] = &mut ops[..] else {
        return;
    };
    let &[batch, h, w, 3] = shape.as_slice() else {
        return;
    };
    if permute.entry != "permute"
        || first.src != [plan.input]
        || second.src[0] != first.dst
        || conv.buffers.first() != Some(&first.dst)
        || strides.as_slice() != [3 * h * w, w, 1, h * w]
    {
        return;
    }
    match conv.entry {
        "conv_rgb" | "conv_rgb6" | "conv_rgb7" if shape.as_slice() == c.input => {
            conv.params[3] = 1;
        }
        "conv_patches" => {
            // Lowering folds each complete horizontal strip into channels.
            // Use the resulting launch dimensions for either an ordinary
            // RGB convolution or a graph that already folded those strips.
            let (cols, channels) = (conv.params[2], conv.params[3]);
            let kw = channels / 3;
            let (pixels, n) = (conv.params[0], conv.params[6]);
            if (c.input[0], c.input[1]) != (batch, h)
                || !channels.is_multiple_of(48)
                || cols.checked_mul(kw) != Some(w as u32)
                || pixels < 512
                || n < 256
            {
                return;
            }
            conv.entry = "conv_patches_rgb";
            conv.blocks = pixels.div_ceil(32) * n.div_ceil(64);
            conv.params = vec![
                pixels,
                h as u32,
                w as u32,
                c.kernel[0] as u32,
                kw,
                n,
                conv.params[14],
            ];
        }
        _ => return,
    }
    plan.input = first.dst;
    ops.remove(0);
}

// Only the selected 64x32 tile owns four adjacent rows per lane.
// Track the most recent touch in the retained prefix. This also covers
// independent work scheduled between a projection and its transpose.
pub(super) fn transpose_products(uses: &[usize], ops: &mut Vec<Launch>) {
    if !ops.iter().any(|op| op.entry == "transpose_tiles") {
        return;
    }
    let mut last = vec![usize::MAX; uses.len()];
    let mut kept = 0;
    for i in 0..ops.len() {
        let (prefix, rest) = ops.split_at_mut(i);
        let op = &rest[0];
        if op.entry == "transpose_tiles"
            && let &[src, dst] = op.buffers.as_slice()
            && uses.get(src) == Some(&1)
            && last.get(dst) == Some(&usize::MAX)
            && let Some(product) = prefix.get_mut(last[src])
            && product.entry == "matmul_half_width"
            && product.buffers.last() == Some(&src)
            && let &[spatial, n] = op.params.as_slice()
            && let &[m, _, width, _] = product.params.as_slice()
            && width == n
            && spatial >= 16
            && spatial.is_multiple_of(4)
            && m.is_multiple_of(spatial)
            // Only a single right operand may span multiple images.
            && product.blocks == m.div_ceil(64) * n.div_ceil(32)
            && op.blocks == m / spatial * spatial.div_ceil(32) * n.div_ceil(32)
        {
            product.entry = "matmul_half_transpose";
            product.buffers[3] = dst;
            product.params.push(spatial);
            last[dst] = last[src];
            last[src] = usize::MAX;
            continue;
        }
        for &id in &op.buffers {
            // Split products can also name the extra workspace slot.
            if let Some(position) = last.get_mut(id) {
                *position = kept;
            }
        }
        ops.swap(i, kept);
        kept += 1;
    }
    ops.truncate(kept);
}

// The column mean uses the same warp sum and rounded FP32 division.
// Only consume a private sum divided by its exact constant width.
pub(super) fn column_means(plan: &Plan, uses: &[usize], ops: &mut Vec<Launch>) {
    ops.dedup_by(|divide, sum| {
        if sum.entry == "reduce_columns"
            && divide.entry == "binary_rows"
            && let &[len, width, _, 0] = sum.params.as_slice()
            && let &[x, tmp] = sum.buffers.as_slice()
            && let &[src, divisor, dst] = divide.buffers.as_slice()
            && src == tmp
            && dst != x
            && divide.params == [len, DIV, len, 1]
            && plan.slots[divisor].initial.as_deref() == Some(&[width as f32][..])
            && uses[tmp] == 1
        {
            sum.params[3] = 1;
            sum.buffers[1] = dst;
            true
        } else {
            false
        }
    });
}

// Check the actual descriptors, not just the input lengths. In reversed
// axis order, the left source advances contiguously, while the right
// source stays fixed inside a row and advances once per complete row.
fn row_broadcast(op: &Launch, words: &[u32], kind: u32, len: u32, width: u32) -> Option<()> {
    if len == width {
        return (op.entry == "binary_rows" && op.params == [len, kind, len, 1]).then_some(());
    }
    let &[n, k, rank] = op.params.as_slice() else {
        return None;
    };
    if op.entry != "binary" || n != len || k != kind {
        return None;
    }
    let layout = words
        .get(op.layout?..)?
        .get(..(rank as usize).checked_mul(3)?)?;
    let mut stride = 1u32;
    for axis in layout.as_chunks::<3>().0 {
        if axis[0] == 1 {
            continue;
        }
        let next = stride.checked_mul(axis[0])?;
        if axis[1] != stride || axis[2] != stride / width || (stride < width && next > width) {
            return None;
        }
        stride = next;
    }
    (stride == len).then_some(())
}

fn decomposed_norm(plan: &Plan, uses: &[usize], words: &[u32], ops: &[Launch]) -> Option<Launch> {
    let [mean, sub, pow, var, add, sqrt, div, affine, ..] = ops else {
        return None;
    };
    let &[rows, width @ 2..=1024, 1, 1] = mean.params.as_slice() else {
        return None;
    };
    let len = rows.checked_mul(width)?;
    if mean.entry != "reduce"
        || len == 0
        || len as usize > crate::backend::MAX_ELEMENTS
        || pow.entry != "binary_rows"
        || pow.params != [len, 13, len, 1]
        || var.entry != "reduce"
        || var.params != mean.params
        || add.entry != "binary_rows"
        || add.params != [rows, ADD, rows, 1]
        || sqrt.entry != "map_values"
        || sqrt.params != [rows, 6, 0, 0, 0, 0]
        || affine.entry != "elementwise_chain"
        || affine.params != [len, MUL, width, ADD, width, 0]
    {
        return None;
    }
    row_broadcast(sub, words, 1, len, width)?;
    row_broadcast(div, words, DIV, len, width)?;
    let (&[x, mu], &[_, _, centered], &[_, power, square], &[_, variance]) = (
        mean.buffers.as_slice(),
        sub.buffers.as_slice(),
        pow.buffers.as_slice(),
        var.buffers.as_slice(),
    ) else {
        return None;
    };
    let (&[_, eps, shifted], &[_, root], &[_, _, normalized], &[_, scale, bias, _, dst]) = (
        add.buffers.as_slice(),
        sqrt.buffers.as_slice(),
        div.buffers.as_slice(),
        affine.buffers.as_slice(),
    ) else {
        return None;
    };
    if sub.buffers != [x, mu, centered]
        || pow.buffers[0] != centered
        || var.buffers[0] != square
        || add.buffers[0] != variance
        || sqrt.buffers[0] != shifted
        || div.buffers != [centered, root, normalized]
        || affine.buffers != [normalized, scale, bias, normalized, dst]
        || plan.slots[power].initial.as_deref() != Some(&[2.][..])
    {
        return None;
    }
    let &[epsilon] = plan.slots[eps].initial.as_deref()? else {
        return None;
    };
    if !epsilon.is_finite() || epsilon < 0. {
        return None;
    }
    let writes = [
        mu, centered, square, variance, shifted, root, normalized, dst,
    ];
    for (i, &id) in writes.iter().enumerate() {
        if [x, power, eps, scale, bias].contains(&id)
            || writes[..i].contains(&id)
            || (id != dst && uses[id] != if id == centered { 2 } else { 1 })
        {
            return None;
        }
    }
    Some(Launch {
        entry: if width <= 384 {
            "decomposed_norm_short"
        } else {
            "decomposed_norm_full"
        },
        blocks: rows.div_ceil(4),
        threads: 128,
        buffers: vec![x, scale, bias, dst],
        params: vec![rows, width, epsilon.to_bits()],
        layout: None,
    })
}

// Run after the final Mul and Add have become an elementwise_chain.
// Compact the launches in place, keeping all other operators in order.
pub(super) fn decomposed_norms(plan: &Plan, uses: &[usize], words: &[u32], ops: &mut Vec<Launch>) {
    let (mut read, mut write) = (0, 0);
    while read < ops.len() {
        if ops[read].entry == "reduce"
            && let Some(norm) = decomposed_norm(plan, uses, words, &ops[read..])
        {
            ops[write] = norm;
            read += 8;
        } else {
            if read != write {
                ops.swap(read, write);
            }
            read += 1;
        }
        write += 1;
    }
    ops.truncate(write);
}

// A frame with zero left offset and one output window can append zeros
// to each row or each image. Keep the pool in place across an independent
// branch. The caller checked both padded tensors have a single consumer.
fn padded_pool(a: &Launch, rest: &mut [Launch]) -> Option<()> {
    let [b, tail @ ..] = rest else {
        return None;
    };
    let (&[x, rows], &[src, images]) = (a.buffers.as_slice(), b.buffers.as_slice()) else {
        return None;
    };
    let pool = match tail {
        [p, ..] if p.entry == "pool" => p,
        [other, p, ..] if other.buffers.last() != Some(&x) => p,
        _ => return None,
    };
    let &[len, ph, pw, c, h, w, 2, 2, 1, 1, 0, 0, 0] = pool.params.as_slice() else {
        return None;
    };
    let &[input, dst] = pool.buffers.as_slice() else {
        return None;
    };
    let row = w.checked_mul(c)?;
    let wide = pw.checked_mul(c)?;
    let plane = h.checked_mul(wide)?;
    let padded = ph.checked_mul(wide)?;
    let size = h.checked_mul(row)?;
    let batch = len.checked_div(size)?;
    if b.entry != "frames"
        || pool.entry != "pool"
        || src != rows
        || input != images
        || dst == x
        || !c.is_multiple_of(4)
        || len == 0
        || batch * size != len
        || ph != h.checked_add(1)?
        || pw != w.checked_add(1)?
        || a.params != [batch.checked_mul(plane)?, row, 1, wide, wide, 0]
        || b.params != [batch.checked_mul(padded)?, plane, 1, padded, padded, 0]
    {
        return None;
    }
    pool.entry = "pool_trailing";
    pool.blocks = (len / 4).div_ceil(256);
    pool.params = vec![len, h, w, c / 4];
    pool.buffers[0] = x;
    Some(())
}

// Run while each original step still corresponds to exactly one launch.
pub(super) fn fuse(counts: &[usize], ops: Vec<Launch>) -> Vec<Launch> {
    if ops.len() != counts.len() {
        return ops;
    }

    let mut result = Vec::with_capacity(ops.len());
    let mut iter = ops.into_iter();
    while let Some(op) = iter.next() {
        let i = counts.len() - iter.len() - 1;
        if op.entry == "frames"
            && counts[i..].starts_with(&[1, 1])
            && padded_pool(&op, iter.as_mut_slice()).is_some()
        {
            let _ = iter.next();
            continue;
        }
        // A private activation can move before an unrelated pool if its
        // destination does not overlap either side of the pool.
        if let [pool, next, ..] = iter.as_slice()
            && pool.entry == "pool_trailing"
            && counts[i] == 1
            && let Some(fused) = activated(&op, next)
            && !pool.buffers.contains(fused.buffers.last().unwrap())
        {
            result.push(fused);
            result.push(iter.next().unwrap());
            let _ = iter.next();
            continue;
        }
        if let Some((fused, chain)) = channel::pattern(&op, iter.as_slice(), &counts[i..]) {
            for (j, other) in iter.by_ref().take(chain[3] + 1).enumerate() {
                if !chain.contains(&j) {
                    result.push(other);
                }
            }
            result.push(fused);
            continue;
        }
        // Some graphs normalize two heads before rotating either of them.
        // Each private normalized result is consumed by its own rotation.
        if let [other, first, second, ..] = iter.as_slice()
            && counts[i] == 1
            && counts[i + 1] == 1
            && let Some(a) = normalized_rotation(&op, first)
            && let Some(b) = normalized_rotation(other, second)
            && !other.buffers.contains(a.buffers.last().unwrap())
        {
            result.extend([a, b]);
            let _ = iter.nth(2);
        } else if let Some((fused, count)) = chain(&op, iter.as_slice(), &counts[i..]) {
            result.push(fused);
            let _ = iter.nth(count - 1);
        } else {
            result.push(op);
        }
    }
    result
}

// A 256-channel row fits in eight registers per lane, including the
// elements paired by rotation. Preserve the FP32 rounding between steps.
fn normalized_rotation(norm: &Launch, rotation: &Launch) -> Option<Launch> {
    if norm.entry != "rms_norm_unrolled" || rotation.entry != "rotary_embedding" {
        return None;
    }
    let &[rows, 256, epsilon] = norm.params.as_slice() else {
        return None;
    };
    let &[pairs, heads, 256, positions] = rotation.params.as_slice() else {
        return None;
    };
    let &[x, scale, tmp] = norm.buffers.as_slice() else {
        return None;
    };
    let &[src, pos, cos, sin, dst] = rotation.buffers.as_slice() else {
        return None;
    };
    if src != tmp || pairs != rows * 128 || [x, scale, pos, cos, sin].contains(&dst) {
        return None;
    }
    Some(Launch {
        entry: "rms_rotary_embedding",
        blocks: norm.blocks,
        threads: norm.threads,
        buffers: vec![x, scale, pos, cos, sin, dst],
        params: vec![rows, heads, positions, epsilon],
        layout: None,
    })
}

// layout::apply has validated each 64-wide head. Match a plain query
// and transposed key with identical tables, batch count and scale bits.
fn rotary_pair(q: &Launch, k: &Launch) -> Option<Launch> {
    let &[heads, tokens, prefix, flags @ (0 | 2), scale] = q.params.as_slice() else {
        return None;
    };
    let &[x, cos, sin, queries] = q.buffers.as_slice() else {
        return None;
    };
    let &[y, c, s, keys] = k.buffers.as_slice() else {
        return None;
    };
    if heads == 0
        || prefix >= tokens
        || k.blocks != q.blocks
        || k.params != [heads, tokens, prefix, flags | 1, scale]
        || (cos, sin) != (c, s)
        || queries == keys
        || [queries, keys]
            .iter()
            .any(|id| [x, y, cos, sin].contains(id))
    {
        return None;
    }
    Some(Launch {
        entry: "rotary_pair",
        blocks: q.blocks,
        threads: 128,
        buffers: vec![x, y, cos, sin, queries, keys],
        params: q.params.clone(),
        layout: None,
    })
}

// A private pointwise convolution can store each half-row into a
// separate buffer, or write [batch, 2, width, channels] directly.
// Keep short products on the small-grid path and require a complete
// partition so a four-float store never straddles the two groups.
fn paired_outputs(op: &Launch, rest: &[Launch], uses: usize) -> Option<(Launch, usize)> {
    let &[m, k, n, kind] = op.params.as_slice() else {
        return None;
    };
    let &[x, weights, bias, tmp] = op.buffers.as_slice() else {
        return None;
    };
    if op.blocks < 96 || kind == NO_BIAS || !n.is_multiple_of(8) {
        return None;
    }
    let half = n / 2;
    let first = rest.first()?;
    // The pair kernel preserves the 256-term groups. For longer dots,
    // fold only large transposes that would keep the original 64x64 tile.
    if k > DOT_GROUP
        && (first.entry != "transpose_vectors"
            || op.blocks < 512
            || k >= super::matrix::SPLIT_K_MIN)
    {
        return None;
    }
    let &[src, left] = first.buffers.as_slice() else {
        return None;
    };
    if src != tmp || op.buffers.contains(&left) {
        return None;
    }
    let (right, width) = match (uses, first.entry) {
        (1, "transpose_vectors") => {
            let &[w, 2, inner, len] = first.params.as_slice() else {
                return None;
            };
            if w == 0 || !m.is_multiple_of(w) || inner != half / 4 || len != m * n {
                return None;
            }
            (left, w)
        }
        (2, "copy_vectors") => {
            let other = rest.get(1)?;
            let &[src, right] = other.buffers.as_slice() else {
                return None;
            };
            if other.entry != "copy_vectors"
                || src != tmp
                || right == left
                || op.buffers.contains(&right)
                || first.params != [m * half, half, 0, 0, n, half]
                || other.params != [m * half, half, half, 0, n, half]
            {
                return None;
            }
            (right, 0)
        }
        _ => return None,
    };
    Some((
        Launch {
            entry: "matmul_pair",
            blocks: op.blocks,
            threads: op.threads,
            buffers: vec![x, weights, bias, left, right],
            params: vec![m, k, n, kind, width],
            layout: None,
        },
        uses,
    ))
}

// layout::joined already verified contiguous 16-channel groups, no
// broadcasting, a private concatenation and a single pointwise product.
// Keep short grids eligible for the smaller matrix tiles in matrix::split.
fn resized_join(resize: &Launch, join: &Launch) -> Option<Launch> {
    let &[len, ow, c, 2, 2] = resize.params.as_slice() else {
        return None;
    };
    let &[src, tmp] = resize.buffers.as_slice() else {
        return None;
    };
    let &[m, k, n, kind, first, second] = join.params.as_slice() else {
        return None;
    };
    let &[left, right, third, weights, bias, dst] = join.buffers.as_slice() else {
        return None;
    };
    if join.blocks < 128
        || left != tmp
        || third != tmp
        || first.checked_add(second)? != k
        || first != c
        || m.checked_mul(first)? != len
        || ow == 0
        || !ow.is_multiple_of(2)
        || !m.is_multiple_of(ow.checked_mul(2)?)
        || [src, right, weights, bias, dst].contains(&tmp)
        || [src, right, weights, bias].contains(&dst)
    {
        return None;
    }
    Some(Launch {
        entry: "matmul_join_resize",
        blocks: join.blocks,
        threads: join.threads,
        buffers: vec![src, right, weights, bias, dst],
        params: vec![m, k, n, kind, first, ow],
        layout: None,
    })
}

// Fold a private output into kernels that already implement the same
// activation after their last rounded sum. A convolution has one bias
// per channel. A plain matrix product instead uses NO_BIAS, never zero.
fn activated(a: &Launch, b: &Launch) -> Option<Launch> {
    let (len, kind) = match (b.entry, b.params.as_slice()) {
        ("activation", &[len, kind @ 1..=4]) => (len, kind),
        ("map_values", &[len, kind @ (GELU | TANH_GELU | ERF_GELU), ..])
            if a.entry == "conv_line" =>
        {
            (len, kind)
        }
        _ => return None,
    };
    let &[src, dst] = b.buffers.as_slice() else {
        return None;
    };
    if a.buffers.len() < 4
        || a.buffers.last() != Some(&src)
        || a.buffers.contains(&dst)
        || a.layout.is_some()
    {
        return None;
    }
    let index = match (a.entry, a.params.as_slice()) {
        ("linear" | "matmul_pipeline" | "matmul_narrow" | "matmul_pointwise", &[m, _, n, 0])
            if m.checked_mul(n) == Some(len) =>
        {
            3
        }
        ("matmul_join" | "matmul_uniform", &[m, _, n, 0, ..]) if m.checked_mul(n) == Some(len) => 3,
        ("conv_line", &[pixels, _, _, _, n, _, _, _, 0]) if pixels.checked_mul(n) == Some(len) => 8,
        (
            "conv"
            | "conv_rgb"
            | "conv_rgb6"
            | "conv_rgb7"
            | "conv_gray3"
            | "conv_gray7"
            | "conv_tiled"
            | "conv_pipeline"
            | "conv_pipeline8"
            | "conv_square2"
            | "conv_pipeline_narrow"
            | "conv_depthwise"
            | "conv_depthwise7"
            | "conv_fast3"
            | "conv_eight"
            | "conv_patches"
            | "conv_spatial_split",
            &[pixels, _, _, _, _, _, n, _, _, _, _, _, _, _, 0],
        ) if pixels.checked_mul(n) == Some(len) => 14,
        ("wino_short" | "wino_fused" | "wino_wide", &[tiles, h, w, _, n, 0]) => {
            let frame = h.checked_mul(w)?.checked_mul(n)?;
            if frame == 0
                || !len.is_multiple_of(frame)
                || (len / frame)
                    .checked_mul(h.div_ceil(2))?
                    .checked_mul(w.div_ceil(2))?
                    != tiles
            {
                return None;
            }
            5
        }
        _ => return None,
    };
    let mut params = a.params.clone();
    params[index] = kind;
    let mut buffers = a.buffers.clone();
    *buffers.last_mut()? = dst;
    Some(Launch {
        entry: a.entry,
        threads: a.threads,
        blocks: a.blocks,
        buffers,
        params,
        layout: None,
    })
}

// Apply the row bias and gate to a small table instead of every looked-up row.
// ClassIndex maps all out-of-range values to -1. Ordinary Gather wraps that
// index to the extra row, which starts at zero like Remap's padding.
pub(super) fn class_tables(plan: &mut Plan, uses: &[usize], ops: &mut [Launch]) {
    for i in 0..ops.len() {
        let [index, gather, add, gate, ..] = &mut ops[i..] else {
            break;
        };
        if index.entry != "map_values"
            || gather.entry != "gather"
            || add.entry != "binary_rows"
            || gate.entry != "cubic_tanh"
        {
            continue;
        }
        let &[len, rows @ 1..=16_777_216, width @ 1..=u32::MAX, count, 3] =
            gather.params.as_slice()
        else {
            continue;
        };
        let (&[table, ids, selected], &[x, bias, shifted], &[y, _, _, _, _, out]) =
            (&gather.buffers[..], &add.buffers[..], &gate.buffers[..])
        else {
            continue;
        };
        if count < 16 * rows || count.checked_mul(width) != Some(len)
            || index.params != [count, 9, (rows as f32).to_bits(), 0, 0, 0]
            || index.buffers.last() != Some(&ids)
            || add.params != [len, ADD, len, width] || gate.params != [len]
            || x != selected || y != shifted
            || uses[table] != 1 || uses[selected] != 1
            // The unfused cubic gate reads its input five times.
            || uses[shifted] != 5 || plan.slots[bias].initial.is_none()
        {
            continue;
        }
        // The extra row still fits inside the original activation length.
        let small = (rows + 1) * width;
        let Some(weights) = &mut plan.slots[table].initial else {
            continue;
        };
        if weights.len() != (rows * width) as usize
            || weights.try_reserve_exact(width as usize).is_err()
        {
            continue;
        }
        weights.resize(small as usize, 0.);
        for id in [table, shifted, selected] {
            plan.slots[id].size = small as usize;
        }
        add.buffers[0] = table;
        add.params[0] = small;
        add.params[2] = small;
        add.blocks = small.div_ceil(256);
        gate.buffers[5] = selected;
        gate.params[0] = small;
        gate.blocks = add.blocks;
        gather.buffers[0] = selected;
        gather.buffers[2] = out;
        gather.params[1] = rows + 1;
        gather.params[4] = 0;
        ops[i + 1..i + 4].rotate_left(1);
    }
}

// Match the expanded cubic tanh gate without requiring fixed coefficients.
// Each scalar may be computed on device. Keep every input live until the gate.
fn cubic_tanh(first: &Launch, rest: &[Launch], counts: &[usize]) -> Option<Launch> {
    let [square, cube, sum, scale, tanh, offset, gain, out, ..] = rest else {
        return None;
    };
    let &[len, MUL, 1, n] = first.params.as_slice() else {
        return None;
    };
    if len != n || len <= 1 || !counts.starts_with(&[1; 8]) {
        return None;
    }
    // The left operand is either x or a broadcast scalar.
    let binary = |op: &Launch, kind, input: Option<usize>, prev| {
        let &[left, right, dst] = op.buffers.as_slice() else {
            return None;
        };
        let period = if input.is_some() { len } else { 1 };
        (op.entry == "binary_rows"
            && op.layout.is_none()
            && op.params == [len, kind, period, len]
            && input.is_none_or(|x| left == x)
            && right == prev)
            .then_some((left, dst))
    };
    let x = *first.buffers.get(1)?;
    let (a, t1) = binary(first, MUL, None, x)?;
    let (_, t2) = binary(square, MUL, Some(x), t1)?;
    let (_, t3) = binary(cube, MUL, Some(x), t2)?;
    let (_, t4) = binary(sum, ADD, Some(x), t3)?;
    let (b, t5) = binary(scale, MUL, None, t4)?;
    let &[arg, t6] = tanh.buffers.as_slice() else {
        return None;
    };
    if tanh.entry != "map_values"
        || tanh.layout.is_some()
        || tanh.params != [len, 8, 0, 0, 0, 0]
        || arg != t5
    {
        return None;
    }
    let (c, t7) = binary(offset, ADD, None, t6)?;
    let (d, t8) = binary(gain, MUL, None, t7)?;
    let (_, dst) = binary(out, MUL, Some(x), t8)?;
    let writes = [t1, t2, t3, t4, t5, t6, t7, t8, dst];
    for (i, id) in writes.iter().enumerate() {
        if [x, a, b, c, d].contains(id) || writes[..i].contains(id) {
            return None;
        }
    }
    Some(Launch {
        entry: "cubic_tanh",
        threads: 256,
        blocks: len.div_ceil(256),
        buffers: vec![x, a, b, c, d, dst],
        params: vec![len],
        layout: None,
    })
}

// Two row biases feed (a * sigmoid(a)) * b. Both reads of a and
// every other temporary must be private to these five operations.
fn biased_gate(left: &Launch, rest: &[Launch], counts: &[usize]) -> Option<Launch> {
    let [right, sigmoid, gate, mul, ..] = rest else {
        return None;
    };
    let &[len, ADD, period, width] = left.params.as_slice() else {
        return None;
    };
    if !counts.starts_with(&[2, 1, 1, 1])
        || len == 0
        || period != len
        || width == 0
        || !len.is_multiple_of(width)
        || [left, right, sigmoid, gate, mul]
            .iter()
            .any(|op| op.layout.is_some())
        || right.entry != "binary_rows"
        || right.params != left.params
        || sigmoid.entry != "activation"
        || sigmoid.params != [len, 3]
        || gate.entry != "binary_rows"
        || gate.params != [len, MUL, len, len]
        || mul.entry != "binary_rows"
        || mul.params != gate.params
    {
        return None;
    }
    let &[x, bias, a] = left.buffers.as_slice() else {
        return None;
    };
    let &[y, offset, b] = right.buffers.as_slice() else {
        return None;
    };
    let s = *sigmoid.buffers.last()?;
    let t = *gate.buffers.last()?;
    let dst = *mul.buffers.last()?;
    if sigmoid.buffers != [a, s] || gate.buffers != [a, s, t] || mul.buffers != [t, b, dst] {
        return None;
    }
    let writes = [a, b, s, t, dst];
    for (i, id) in writes.iter().enumerate() {
        if [x, bias, y, offset].contains(id) || writes[..i].contains(id) {
            return None;
        }
    }
    // CUDA storage aligns each slot to 256 bytes. A four-float load
    // cannot cross a row. Keep small grids at one value per lane.
    let vector = width.is_multiple_of(4) && len >= 1 << 18;
    Some(Launch {
        entry: if vector {
            "biased_gate4"
        } else {
            "biased_gate"
        },
        threads: 256,
        blocks: len.div_ceil(if vector { 1024 } else { 256 }),
        buffers: vec![x, bias, y, offset, dst],
        params: vec![len, width],
        layout: None,
    })
}

fn chain(a: &Launch, rest: &[Launch], counts: &[usize]) -> Option<(Launch, usize)> {
    let b = rest.first()?;
    if a.entry == "rotary_heads" && b.entry == "rotary_heads" {
        return rotary_pair(a, b).map(|op| (op, 1));
    }
    if a.entry == "matmul_pipeline" && matches!(b.entry, "copy_vectors" | "transpose_vectors") {
        return paired_outputs(a, rest, counts[0]);
    }
    if a.entry == "binary_rows"
        && let Some(gate) = biased_gate(a, rest, counts)
    {
        return Some((gate, 4));
    }
    if counts[0] != 1 {
        return None;
    }
    if a.entry == "binary_rows"
        && let Some(gate) = cubic_tanh(a, rest, counts)
    {
        return Some((gate, 8));
    }
    // The layout pass has already checked the split and both scales.
    // The row bias repeats per sample, even for token-major input.
    if a.entry == "binary_rows"
        && b.entry == "split_heads64"
        && let &[tokens @ 128..=320, stride, heads] = b.params.as_slice()
        && let Some(groups) = b.blocks.checked_div(tokens.div_ceil(32))
        && groups * tokens.div_ceil(32) == b.blocks
        && (stride == groups || stride == heads)
        && heads != 0
        && groups != 0
        && groups.is_multiple_of(heads)
        && let &[len, ADD, period, right] = a.params.as_slice()
        && len == tokens.checked_mul(groups)?.checked_mul(3 * 64)?
        && (period, right) == (3 * heads * 64, len)
        && let &[bias, raw, tmp] = a.buffers.as_slice()
        && let &[src, qs, ks, q, k, v] = b.buffers.as_slice()
        && src == tmp
        && ![raw, bias, qs, ks].contains(&tmp)
        && q != k
        && k != v
        && q != v
        && ![q, k, v]
            .iter()
            .any(|id| [raw, bias, qs, ks, tmp].contains(id))
    {
        return Some((
            Launch {
                entry: "attention_inputs",
                blocks: b.blocks,
                threads: b.threads,
                buffers: vec![raw, bias, qs, ks, q, k, v],
                params: b.params.clone(),
                layout: None,
            },
            1,
        ));
    }
    if a.entry == "matmul_pipeline" && b.entry == "softmax" && counts[1] == 1 {
        return long::pattern(a, b, rest.get(1)?).map(|op| (op, 2));
    }
    if let Some(op) = activated(a, b) {
        return Some((op, 1));
    }
    // A residual on the original image can be read directly through
    // the same aligned pointer, without changing the order of addition.
    if a.entry == "conv_fast3"
        && b.entry == "binary_rows"
        && let &[pixels, h, w, k, oh, ow, n, 3, 3, 1, 1, _, _, 1, kind] = a.params.as_slice()
        && (h, w, k) == (oh, ow, n)
        && kind <= 4
        && let &[x, weights, bias, tmp] = a.buffers.as_slice()
        && let &[left, right, dst] = b.buffers.as_slice()
        && ((left, right) == (tmp, x) || (left, right) == (x, tmp))
        && ![x, weights, bias, tmp].contains(&dst)
        && x != tmp
        && b.params == [pixels * n, ADD, pixels * n, pixels * n]
    {
        let mut params = a.params.clone();
        params[14] |= 256 | if left == x { 512 } else { 0 };
        return Some((
            Launch {
                entry: a.entry,
                blocks: a.blocks,
                threads: a.threads,
                buffers: vec![x, weights, bias, dst],
                params,
                layout: None,
            },
            1,
        ));
    }
    if a.entry == "resize" && b.entry == "matmul_join" {
        return resized_join(a, b).map(|op| (op, 1));
    }
    // Narrow layers can also fold a skip into a four-tile block.
    // Leave wider expansions available to the dual-panel scheduler.
    if b.entry == "binary_rows"
        && matches!(a.entry, "wino_short" | "wino_fused" | "wino_wide")
        && let &[tiles, h, w, k, n, _] = a.params.as_slice()
        && ((a.blocks >= 512 && k > 32) || (k <= 64 && (n <= 32 || n <= k)))
        && let &[len, ADD, left, right] = b.params.as_slice()
        && len == left
        && len == right
        && len.is_multiple_of(h * w * n)
        && len / (h * w * n) * h.div_ceil(2) * w.div_ceil(2) == tiles
        && let &[x, weights, bias, tmp] = a.buffers.as_slice()
        && let &[skip, src, dst] = b.buffers.as_slice()
        && src == tmp
        && skip != tmp
        && ![x, weights, bias, skip, tmp].contains(&dst)
    {
        let entry = match a.entry {
            "wino_short" => "wino_short_add",
            "wino_fused" => "wino_fused_add",
            _ => "wino_wide_add",
        };
        return Some((
            Launch {
                entry,
                blocks: a.blocks,
                threads: a.threads,
                buffers: vec![x, weights, bias, skip, dst],
                params: a.params.clone(),
                layout: None,
            },
            1,
        ));
    }
    if counts[1] == 1
        && b.entry == "matmul_pipeline"
        && let Some(add) = rest.get(1)
        && let Some(gated) = gated_projection(a, b, add)
    {
        return Some((gated, 2));
    }
    if a.entry == "rms_norm_unrolled" {
        if let Some(fused) = normalized_rotation(a, b) {
            return Some((fused, 1));
        }
        let &[x, scale, tmp] = a.buffers.as_slice() else {
            return None;
        };
        let &[skip, norm, dst] = b.buffers.as_slice() else {
            return None;
        };
        let len = a.params[0] * a.params[1];
        if b.entry != "binary_rows"
            || b.params != [len, ADD, len, len]
            || norm != tmp
            || skip == tmp
            || dst == scale
        {
            return None;
        }
        return Some((
            Launch {
                entry: "rms_norm_residual",
                blocks: a.blocks,
                threads: a.threads,
                buffers: vec![x, scale, skip, dst],
                params: a.params.clone(),
                layout: None,
            },
            1,
        ));
    }
    // A single column tile can apply a full residual in registers. Leave
    // widths up to 32 to the half-width scheduler and keep the add order.
    if a.entry == "matmul_pipeline"
        && a.blocks >= 128
        && let &[m, k, n @ 33..=64, 0] = a.params.as_slice()
        && k <= DOT_GROUP
        && let &[x, weights, bias, tmp] = a.buffers.as_slice()
        && b.entry == "binary_rows"
        && b.params == [m * n, ADD, m * n, m * n]
        && let &[src, skip, dst] = b.buffers.as_slice()
        && src == tmp
        && skip != tmp
        && ![x, weights, bias, skip].contains(&dst)
    {
        let op = Launch {
            entry: "matmul_post",
            blocks: a.blocks,
            threads: a.threads,
            buffers: vec![x, weights, bias, bias, skip, dst],
            params: vec![m, k, n, ADD],
            layout: None,
        };
        return Some((op, 1));
    }
    if a.entry == "matmul_pipeline"
        && b.entry == "binary_rows"
        && let Some((op, consumed)) = projection_bias(a, b, rest.get(1))
        // A bias-only projection still writes the complete biased result.
        // Only a subsequent scale needs that intermediate to be private.
        && (consumed == 1 || counts[1] == 1)
    {
        return Some((op, consumed));
    }
    if a.entry == "matmul_pipeline" && b.entry == "elementwise_chain" {
        return projection(a, b).map(|op| (op, 1));
    }
    if matches!(
        a.entry,
        "matmul_pipeline" | "matmul_panels" | "linear" | "matmul_small"
    ) && b.entry == "binary_rows"
        && counts[1] == 1
    {
        let (tail, consumed) = elementwise(
            b,
            &rest[1..],
            &counts[1..],
            matches!(a.entry, "matmul_pipeline" | "matmul_panels"),
        )?;
        return projection(a, &tail).map(|op| (op, 1 + consumed));
    }
    elementwise(a, rest, counts, false)
}

// Only projection kernels consume these bits. Standalone elementwise
// chains keep their existing operand layout and post-operation codes.
pub(super) const BIAS_FIRST: u32 = 32;
pub(super) const SKIP_FIRST: u32 = 64;

pub(super) const NO_SKIP: u32 = 128;

// Leave small, short products on the compact tiles. Large FP32
// grids can avoid another pass over the entire expanded result.
fn projection_grid(product: &Launch, k: u32) -> bool {
    k > DOT_GROUP || (product.entry == "matmul_pipeline" && product.blocks >= 512)
}

// A private product may end with a row bias alone or a row bias followed
// by scalar scaling. Leave full activation and residual tails to projection.
fn projection_bias(a: &Launch, b: &Launch, next: Option<&Launch>) -> Option<(Launch, usize)> {
    let &[m, k, n, NO_BIAS] = a.params.as_slice() else {
        return None;
    };
    let &[x, weights, _, tmp] = a.buffers.as_slice() else {
        return None;
    };
    let &[len, ADD, left, right] = b.params.as_slice() else {
        return None;
    };
    let &[u, v, biased] = b.buffers.as_slice() else {
        return None;
    };
    if !projection_grid(a, k)
        || len != m * n
        || a.blocks != m.div_ceil(64) * n.div_ceil(64)
        || u == v
    {
        return None;
    }
    let (bias, order) = if (u, left, right) == (tmp, len, n) {
        (v, 0)
    } else if (v, left, right) == (tmp, n, len) {
        (u, BIAS_FIRST)
    } else {
        return None;
    };
    let (post, scale, dst, consumed) = match next {
        Some(op) if op.entry == "binary_rows" => {
            let &[src, factor, dst] = op.buffers.as_slice() else {
                return None;
            };
            if src != biased || op.params != [len, MUL, len, 1] || [tmp, biased].contains(&factor) {
                return None;
            }
            (MUL, factor, dst, 2)
        }
        Some(op) if matches!(op.entry, "activation" | "map_values" | "elementwise_chain") => {
            return None;
        }
        _ => (ADD, bias, biased, 1),
    };
    if [x, weights, bias, scale].contains(&dst) {
        return None;
    }
    Some((
        Launch {
            entry: "matmul_post",
            blocks: a.blocks,
            threads: a.threads,
            buffers: vec![x, weights, bias, scale, bias, dst],
            params: vec![m, k, n, NO_SKIP | order | post],
            layout: None,
        },
        consumed,
    ))
}

fn elementwise(
    a: &Launch,
    rest: &[Launch],
    counts: &[usize],
    projected: bool,
) -> Option<(Launch, usize)> {
    let b = rest.first()?;
    let mut order = 0;
    let (len, kind, x, y, period, tmp) = match (a.entry, &a.params[..], &a.buffers[..]) {
        ("binary_rows", &[n, k @ (ADD | MUL), left, w], &[x, y, t]) if left == n => {
            (n, k, x, y, w, t)
        }
        ("binary_rows", &[n, ADD, w, right], &[y, x, t]) if projected && right == n => {
            order = BIAS_FIRST;
            (n, ADD, x, y, w, t)
        }
        ("map_values", &[n, TANH_GELU, ..], &[x, t]) => (n, TANH_GELU, x, x, n, t),
        _ => return None,
    };
    if b.params.first() != Some(&len) {
        return None;
    }
    let (post, z, width, mut dst) = match (b.entry, &b.params[..], &b.buffers[..]) {
        ("activation", &[_, k], &[src, dst]) if src == tmp => (k + 3, x, len, dst),
        ("map_values", &[_, k @ (GELU | TANH_GELU | ERF_GELU), ..], &[src, dst]) if src == tmp => {
            (k, x, len, dst)
        }
        ("binary_rows", &[_, k @ (ADD | MUL), left, w], &[src, z, dst])
            if src == tmp && left == len && z != tmp =>
        {
            (k, z, w, dst)
        }
        ("binary_rows", &[_, ADD, left, right], &[z, src, dst])
            if projected && src == tmp && z != tmp && left == len && right == len =>
        {
            order |= SKIP_FIRST;
            (ADD, z, len, dst)
        }
        _ => return None,
    };
    let mut residual = None;
    if let Some(c) = rest.get(1)
        && counts[1] == 1
        && post == MUL
        && c.entry == "binary_rows"
        && c.params == [len, ADD, len, len]
        && let &[left, right, out] = c.buffers.as_slice()
        && left != right
        && (left == dst && right != tmp || projected && right == dst && left != tmp)
    {
        residual = Some(if left == dst {
            right
        } else {
            order |= SKIP_FIRST;
            left
        });
        dst = out;
    }
    // A lane can replace its own element, but never an operand broadcast
    // to other lanes.
    if (dst == y && period != len) || (dst == z && width != len) {
        return None;
    }
    let add = u32::from(residual.is_some());
    let op = Launch {
        entry: "elementwise_chain",
        blocks: a.blocks,
        threads: a.threads,
        buffers: vec![x, y, z, residual.unwrap_or(x), dst],
        params: vec![len, kind, period, post | order, width, add],
        layout: None,
    };
    Some((op, 1 + add as usize))
}

// A row bias and either activation or per-channel scaling plus a residual can
// run on the product held in registers. Do not overwrite any input that
// another tile could still be reading.
fn projection(product: &Launch, tail: &Launch) -> Option<Launch> {
    let &[m, k, n, kind] = product.params.as_slice() else {
        return None;
    };
    let packed = product.entry == "matmul_panels";
    if kind != if packed { 0 } else { NO_BIAS } {
        return None;
    }
    let &[x, weights, _, tmp] = product.buffers.as_slice() else {
        return None;
    };
    let &[src, bias, scale, skip, dst] = tail.buffers.as_slice() else {
        return None;
    };
    let len = m * n;
    if src != tmp || [x, weights, bias].contains(&dst) {
        return None;
    }
    if matches!(product.entry, "linear" | "matmul_small") {
        let &[size, ADD, width, post @ 3..=7, period, 0] = tail.params.as_slice() else {
            return None;
        };
        if (size, width, period) != (len, n, len) {
            return None;
        }
        // A convolution starts the linear reduction with its bias.
        // MatMul adds it after completing the product on either kernel.
        let activation = post - 3;
        let kind = if product.entry == "linear" {
            6 + activation
        } else {
            activation
        };
        return Some(Launch {
            entry: product.entry,
            blocks: product.blocks,
            threads: product.threads,
            buffers: vec![x, weights, bias, dst],
            params: vec![m, k, n, kind],
            layout: None,
        });
    }
    if !projection_grid(product, k) {
        return None;
    }
    let &[size, ADD, width, post, period, add] = tail.params.as_slice() else {
        return None;
    };
    if size != len || width != n {
        return None;
    }
    let (scale, skip) = match (post & !(BIAS_FIRST | SKIP_FIRST), add) {
        (GELU | ERF_GELU, 0) if period == len && post & SKIP_FIRST == 0 => (bias, bias),
        // For a direct add the third operand is the entire residual.
        (ADD, 0) if period == len && scale != tmp && scale != dst => (bias, scale),
        (MUL, 1) if period == n && ![scale, skip].contains(&dst) => (scale, skip),
        _ => return None,
    };
    if packed {
        // Preserve the third operand and fourth parameter for panel_changes.
        if post & 31 == MUL {
            return None;
        }
        return Some(Launch {
            entry: "matmul_panels_post",
            blocks: product.blocks,
            threads: product.threads,
            buffers: vec![x, weights, x, bias, skip, dst],
            params: vec![m, k, n, 0, post],
            layout: None,
        });
    }
    Some(Launch {
        entry: "matmul_post",
        blocks: product.blocks,
        threads: product.threads,
        buffers: vec![x, weights, bias, scale, skip, dst],
        params: vec![m, k, n, post],
        layout: None,
    })
}

// Read the per-sample gate while loading a matrix tile. A tile may span
// multiple samples. Long products can also split the reduction across blocks.
fn gated_projection(scale: &Launch, product: &Launch, add: &Launch) -> Option<Launch> {
    let &[m, k, n, 0] = product.params.as_slice() else {
        return None;
    };
    let (len, sample, channels) = match (scale.entry, scale.params.as_slice()) {
        ("channel_scale", &[len, sample, channels]) => (len, sample, channels),
        // A single channel vector repeated over the entire input has one
        // gate for all m rows. Leave short dots to the small-grid scheduler.
        ("binary_rows", &[len, MUL, left, channels])
            if left == len && k >= super::matrix::SPLIT_K_MIN =>
        {
            (len, len, channels)
        }
        _ => return None,
    };
    if (product.blocks < 128 && k < super::matrix::SPLIT_K_MIN)
        || k != channels
        || m * k != len
        || !sample.is_multiple_of(k)
        || add.entry != "binary_rows"
        || add.params != [m * n, ADD, m * n, m * n]
    {
        return None;
    }
    let &[x, gate, scaled] = scale.buffers.as_slice() else {
        return None;
    };
    let &[input, weights, bias, projected] = product.buffers.as_slice() else {
        return None;
    };
    let &[src, skip, dst] = add.buffers.as_slice() else {
        return None;
    };
    // Matrix reads overlap other blocks' stores. Require a disjoint output
    // and a residual that survives removal of the two intermediates.
    if input != scaled
        || src != projected
        || [scaled, projected].contains(&skip)
        || [x, gate, weights, bias, skip].contains(&dst)
    {
        return None;
    }
    Some(Launch {
        entry: "matmul_gated_residual",
        blocks: product.blocks,
        threads: product.threads,
        buffers: vec![x, gate, weights, bias, skip, dst],
        params: vec![m, k, n, sample / k],
        layout: None,
    })
}

// Select rows only after proving both projections use packed panels. Even
// one selected row keeps the four-warp reduction and the fused operand order.
pub(super) fn select_panels(plan: &mut Plan, uses: &[usize], ops: &mut [Launch]) {
    for end in 4..ops.len() {
        if ops[end].entry != "gather" {
            continue;
        }
        let (before, tail) = ops.split_at_mut(end - 4);
        let (chain, after) = tail.split_at_mut(5);
        let [first, up, down, last, pick] = chain else {
            unreachable!()
        };
        if !matches!(first.entry, "layer_norm_short" | "layer_norm_unrolled")
            || first.entry != last.entry
            || up.entry != "matmul_panels_post"
            || down.entry != up.entry
        {
            continue;
        }
        let &[len, tokens, width, count, 0] = pick.params.as_slice() else {
            continue;
        };
        let &[rows, k, hidden, 0, gelu] = up.params.as_slice() else {
            continue;
        };
        let &[r, h, n, 0, post] = down.params.as_slice() else {
            continue;
        };
        if rows < 256
            || count == 0
            || count > tokens / 2
            || !rows.is_multiple_of(tokens)
            || k != width
            || (r, h, n) != (rows, hidden, width)
            || first.params[..2] != [rows, width]
            || last.params[..2] != [rows, width]
            || !matches!(gelu & !BIAS_FIRST, GELU | ERF_GELU)
            || post & !(BIAS_FIRST | SKIP_FIRST) != ADD
        {
            continue;
        }
        let keep = rows / tokens * count;
        let x = first.buffers[0];
        let a = first.buffers[3];
        let b = up.buffers[5];
        let c = down.buffers[5];
        let d = last.buffers[3];
        let selected = pick.buffers[2];
        // The extra pointers are the unused comparison flags and, on GELU,
        // the unused residual. Both norm parameters and biases are per channel.
        let fixed = |id: usize, n: u32| {
            plan.slots[id]
                .initial
                .as_ref()
                .is_some_and(|v| v.len() == n as usize)
        };
        if len != keep * width
            || [up.buffers[0], up.buffers[2], up.buffers[4]] != [a, a, up.buffers[3]]
            || [down.buffers[0], down.buffers[2], down.buffers[4]] != [b, b, x]
            || last.buffers[0] != c
            || pick.buffers[0] != d
            || !fixed(up.buffers[3], hidden)
            || !fixed(down.buffers[3], width)
            || [
                first.buffers[1],
                first.buffers[2],
                last.buffers[1],
                last.buffers[2],
            ]
            .iter()
            .any(|&id| !fixed(id, width))
        {
            continue;
        }
        let index = &plan.slots[pick.buffers[1]];
        if !index.initial.as_ref().is_some_and(|ids| {
            ids.len() == count as usize
                && ids.iter().all(|v| {
                    v.fract() == 0.
                        && f64::from(*v) >= -f64::from(tokens)
                        && f64::from(*v) < f64::from(tokens)
                })
        }) {
            continue;
        }
        let private = [a, b, c, d];
        if private
            .iter()
            .any(|&id| uses[id] != 1 || plan.slots[id].initial.is_some())
            || private.contains(&x)
            || private.contains(&selected)
            || before
                .iter()
                .chain(after.iter())
                .any(|op| op.buffers.iter().any(|id| private.contains(id)))
        {
            continue;
        }
        // Use the private final norm slot for the selected input. Both
        // consumers, including the skip, now see the identical sequence.
        pick.buffers[0] = x;
        pick.buffers[2] = d;
        first.buffers[0] = d;
        down.buffers[4] = d;
        last.buffers[3] = selected;
        for norm in [first, last] {
            norm.params[0] = keep;
            norm.blocks = keep.div_ceil(4);
        }
        for op in [up, down] {
            op.params[0] = keep;
            op.blocks = keep.div_ceil(16) * (op.params[2] / 32);
        }
        for id in private {
            plan.slots[id].size = (keep * if id == b { hidden } else { width }) as usize;
        }
        chain.rotate_right(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Binary, ImportedPlan, Op, Slot, Step},
        cuda::{Cuda, schedule, storage},
    };

    // Two rows share bias and scale. The residual is the original input.
    fn residual() -> Plan {
        let mut slots = vec![
            Slot {
                size: 6,
                initial: None
            };
            6
        ];
        for (i, values) in [(1, [2., -1., 3.]), (2, [2., 4., -1.])] {
            slots[i] = Slot {
                size: 3,
                initial: Some(values.to_vec()),
            };
        }
        let binary = |kind, x, y, dst| Step {
            op: Op::Binary {
                kind,
                shape: vec![2, 3],
                a: vec![3, 1],
                b: vec![if y == 0 { 3 } else { 0 }, 1],
            },
            src: vec![x, y],
            dst,
            len: 6,
        };
        Plan {
            slots,
            input: 0,
            input_shape: vec![2, 3],
            outputs: vec![5],
            output_shapes: vec![vec![2, 3]],
            steps: vec![
                binary(Binary::Add, 0, 1, 3),
                binary(Binary::Mul, 3, 2, 4),
                binary(Binary::Add, 4, 0, 5),
            ],
        }
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn planar_input_can_reuse_a_slot_unless_it_is_retained() -> Result<()> {
        use crate::backend::{Activation, Conv};
        let (b, h, w) = (2, 5, 24);
        let input = [b, h, w, 3];
        let output = [b, 3, 12, 4];
        let src_len = input.iter().product();
        let len = output.iter().product();
        let mut weights = vec![0.; 27 * 4];
        // Select a different channel at the center of each patch.
        for j in 0..4 {
            weights[(12 + j % 3) * 4 + j] = 1.;
        }
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let constant = |v: Vec<f32>| Slot {
            size: v.len(),
            initial: Some(v),
        };
        let x: Vec<_> = (0..src_len).map(|i| i as f32).collect();
        let original = Plan {
            slots: vec![
                empty(src_len),
                empty(src_len),
                constant(weights),
                constant(vec![0.; 4]),
                empty(len),
            ],
            input: 0,
            input_shape: vec![b, 3, h, w],
            outputs: vec![4],
            output_shapes: vec![output.to_vec()],
            steps: vec![
                Step {
                    op: Op::Permute {
                        shape: input.to_vec(),
                        strides: vec![3 * h * w, w, 1, h * w],
                    },
                    src: vec![0],
                    dst: 1,
                    len: src_len,
                },
                Step {
                    op: Op::Conv(Conv {
                        input,
                        output,
                        kernel: [3, 3],
                        stride: [2, 2],
                        pad: [1, 1],
                        groups: 1,
                        activation: Activation::Identity,
                    }),
                    src: vec![1, 2, 3],
                    dst: 4,
                    len,
                },
            ],
        };
        for (keep_input, keep_permuted) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut plan = original.clone();
            if keep_input {
                plan.outputs.push(0);
                plan.output_shapes.push(plan.input_shape.clone());
            }
            if keep_permuted {
                plan.outputs.push(1);
                plan.output_shapes.push(input.to_vec());
            }
            let (uses, counts) = consumers(&plan);
            assert_eq!(
                (uses[plan.input] == 1, counts[0]),
                (!keep_input, 1 + usize::from(keep_permuted))
            );
            let mut out = plan
                .output_shapes
                .iter()
                .map(|shape| Tensor::from_array((shape.clone(), vec![0.; shape.iter().product()])))
                .collect::<Result<Vec<_>>>()?;
            Cuda.compile_imported(ImportedPlan(plan))?
                .run(&x, &mut out)?;
            for (i, &v) in out[0].as_slice().iter().enumerate() {
                let row = i / 4 / 12;
                let plane = row / 3 * 3 + i % 4 % 3;
                let offset = plane * h * w + row % 3 * 2 * w + i / 4 % 12 * 2;
                assert_eq!(v, x[offset]);
            }
            if keep_input {
                assert_eq!(out[1].as_slice(), x);
            }
            if keep_permuted {
                assert_eq!(out.last().unwrap().as_slice()[1], x[h * w]);
            }
        }
        Ok(())
    }

    fn patch_plan(b: usize, oh: usize, ow: usize, kw: usize, n: usize) -> Plan {
        use crate::backend::{Activation, Conv};
        let (h, w) = (oh * 3, ow * kw);
        let len = b * h * w * 3;
        let output = [b, oh, ow, n];
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let weights = |size| Slot {
            size,
            initial: Some((0..size).map(|i| (i % 103) as f32 / 119. - 0.4).collect()),
        };
        Plan {
            slots: vec![
                empty(len),
                empty(len),
                weights(9 * kw * n),
                weights(n),
                empty(b * oh * ow * n),
            ],
            input: 0,
            input_shape: vec![b, 3, h, w],
            outputs: vec![4],
            output_shapes: vec![output.to_vec()],
            steps: vec![
                Step {
                    op: Op::Permute {
                        shape: vec![b, h, w, 3],
                        strides: vec![3 * h * w, w, 1, h * w],
                    },
                    src: vec![0],
                    dst: 1,
                    len,
                },
                Step {
                    op: Op::Conv(Conv {
                        input: [b, h, w, 3],
                        output,
                        kernel: [3, kw],
                        stride: [3, kw],
                        pad: [0, 0],
                        groups: 1,
                        activation: Activation::Silu,
                    }),
                    src: vec![1, 2, 3],
                    dst: 4,
                    len: b * oh * ow * n,
                },
            ],
        }
    }

    #[test]
    fn planar_patch_projection_requires_complete_aligned_strips_and_a_large_grid() -> Result<()> {
        use crate::cuda::{KERNELS, abi};
        let lower = |mut p: Plan| -> Result<_> {
            let mut ops = schedule::lower(&p, &[])?.0;
            planar_rgb(&mut p, &mut ops);
            abi::verify(&[KERNELS], &ops)?;
            Ok((p.input, ops))
        };
        let (id, ops) = lower(patch_plan(3, 13, 15, 32, 260))?;
        assert_eq!((id, ops.len()), (1, 1));
        assert_eq!(ops[0].entry, "conv_patches_rgb");
        assert_eq!(ops[0].buffers, [1, 2, 3, 4]);
        assert_eq!(ops[0].params, [585, 39, 480, 3, 32, 260, 1]);
        assert_eq!((ops[0].blocks, ops[0].threads), (95, 128));
        assert_eq!(lower(patch_plan(2, 16, 16, 16, 256))?.0, 1);
        let mut folded = patch_plan(2, 16, 16, 16, 256);
        let Op::Conv(c) = &mut folded.steps[1].op else {
            unreachable!()
        };
        c.input = [2, 48, 16, 48];
        c.kernel[1] = 1;
        c.stride[1] = 1;
        assert_eq!(lower(folded)?.1[0].entry, "conv_patches_rgb");
        assert_eq!(lower(patch_plan(1, 7, 73, 16, 256))?.0, 0);
        assert_eq!(lower(patch_plan(2, 16, 16, 16, 252))?.0, 0);
        // Same word count and channel stride, but folding across image rows.
        let mut crossed = patch_plan(2, 16, 16, 16, 256);
        let Op::Permute { shape, strides } = &mut crossed.steps[0].op else {
            unreachable!()
        };
        shape[1] *= 2;
        shape[2] /= 2;
        strides[1] /= 2;
        assert_eq!(lower(crossed)?.0, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn planar_patch_projection_matches_retained_permutation_bit_for_bit() -> Result<()> {
        // Odd image height, two strips per patch row, partial M and N tiles.
        let mut p = patch_plan(3, 13, 15, 32, 260);
        let mut direct = Cuda.compile_imported(ImportedPlan(p.clone()))?;
        p.outputs.push(1);
        p.output_shapes.push(vec![3, 39, 480, 3]);
        let mut x = (0..p.slots[0].size)
            .map(|i| (i % 127) as f32 / 151. - 0.5)
            .collect::<Vec<_>>();
        let output = || Tensor::from_array(([3, 13, 15, 260], vec![f32::NAN; 585 * 260]));
        let mut actual = [output()?];
        let mut expected = [
            output()?,
            Tensor::from_array(([3, 39, 480, 3], vec![f32::NAN; x.len()]))?,
        ];
        let mut separate = Cuda.compile_imported(ImportedPlan(p))?;
        for _ in 0..2 {
            direct.run(&x, &mut actual)?;
            separate.run(&x, &mut expected)?;
            assert_eq!(expected[1].as_slice()[1], x[39 * 480]);
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            x.reverse();
        }
        Ok(())
    }

    #[test]
    fn folds_only_through_unretained_intermediates() -> Result<()> {
        for retain_scale in [false, true] {
            let mut plan = residual();
            if retain_scale {
                plan.outputs.push(4);
                plan.output_shapes.push(vec![2, 3]);
            }
            let (_, counts) = consumers(&plan);
            assert_eq!(counts, [1, 1 + usize::from(retain_scale), 1]);
            let plan = storage::prepare(ImportedPlan(plan))?;
            let ops = fuse(&counts, schedule::lower(&plan, &[])?.0);
            assert_eq!(ops.len(), plan.outputs.len());
            assert_eq!(ops[0].entry, "elementwise_chain");
            assert_eq!(ops[0].params, [6, 0, 3, 2, 3, u32::from(!retain_scale)]);
            assert_eq!(ops[0].buffers[4], *plan.outputs.last().unwrap());
            if retain_scale {
                assert_eq!(ops[1].entry, "binary_rows");
                assert_eq!(
                    ops[1].buffers,
                    [plan.outputs[1], plan.input, plan.outputs[0]]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_broadcast_left_inputs_and_aliased_broadcast_writes() -> Result<()> {
        let plan = residual();
        let (_, counts) = consumers(&plan);
        let (mut ops, _) = schedule::lower(&plan, &[])?;
        for i in [0, 1] {
            ops[i].params[2] = 3;
            assert!(chain(&ops[0], &ops[1..], &counts).is_none());
            ops[i].params[2] = 6;
        }
        for dst in [1, 2] {
            ops[2].buffers[2] = dst;
            assert!(chain(&ops[0], &ops[1..], &counts).is_none());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn fused_bias_scale_residual_matches_row_arithmetic() -> Result<()> {
        let mut program = Cuda.compile_imported(ImportedPlan(residual()))?;
        let mut outputs = [Tensor::from_array(([2, 3], vec![f32::NAN; 6]))?];
        program.run(&[1., 2., -3., 4., -5., 6.], &mut outputs)?;
        assert_eq!(outputs[0].as_slice(), [7., 6., -3., 16., -29., -3.]);
        Ok(())
    }

    #[test]
    fn fast3_fuses_only_a_private_matching_residual() {
        let conv = Launch {
            entry: "conv_fast3",
            blocks: 12,
            threads: 128,
            buffers: vec![1, 2, 3, 4],
            params: vec![54, 3, 9, 20, 3, 9, 20, 3, 3, 1, 1, 1, 1, 1, 4],
            layout: None,
        };
        let mut add = Launch {
            entry: "binary_rows",
            blocks: 5,
            threads: 256,
            buffers: vec![4, 1, 5],
            params: vec![1080, ADD, 1080, 1080],
            layout: None,
        };
        let select =
            |add: &Launch, n| chain(&conv, std::slice::from_ref(add), &[n, 0]).map(|(op, _)| op);
        assert!(select(&add, 2).is_none());
        let op = select(&add, 1).unwrap();
        assert_eq!(op.params[14], 260);
        assert_eq!(op.buffers, [1, 2, 3, 5]);
        add.buffers.swap(0, 1);
        assert_eq!(select(&add, 1).unwrap().params[14], 772);
        add.buffers[2] = 1;
        assert!(select(&add, 1).is_none());
        add.buffers[2] = 5;
        add.params[2] = 20;
        assert!(select(&add, 1).is_none());
    }
}
