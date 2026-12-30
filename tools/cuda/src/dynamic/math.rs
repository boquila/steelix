//! Device-side shapes and arithmetic for the dynamic plan.
use super::*;
use cuda_device::float;
mod product;
use product::multiply;

#[inline(always)]
fn rows(a: Tensor) -> u32 {
    if a.rank < 2 { 1 } else { a.dim(a.rank - 2) }
}

#[inline(always)]
fn cols(b: Tensor) -> u32 {
    if b.rank < 2 { 1 } else { b.dim(b.rank - 1) }
}

#[inline(always)]
fn batch(c: Context, mut t: Tensor, rank: u32) -> Tensor {
    t.rank = rank.saturating_sub(2);
    t.len = c.product(t, 0, t.rank);
    t
}

#[inline(always)]
fn broadcasts(x: Tensor, y: Tensor) -> bool {
    if x.kind != F32 || x.rank > y.rank {
        return false;
    }
    for j in 0..x.rank {
        if x.dim(j) != 1 && x.dim(j) != y.dim(y.rank - x.rank + j) {
            return false;
        }
    }
    true
}

#[device]
fn prepare_product(c: Context, a: Tensor, b: Tensor) {
    if a.kind != F32
        || b.kind != F32
        || a.rank == 0
        || b.rank == 0
        || a.dim(a.rank - 1) != b.dim(b.rank.saturating_sub(2))
        || (c.op == op::MATMUL && c.inputs() != 2)
        || (c.op == op::GEMM && (a.rank != 2 || b.rank != 2 || c.inputs() > 3))
    {
        c.fail();
        return;
    }
    // Drop the temporary singleton axes introduced by vector promotion.
    let mut y = ops::broadcast(c, batch(c, a, a.rank), batch(c, b, b.rank));
    if y.rank > 6 {
        c.fail();
        return;
    }
    if a.rank > 1 {
        y.set(y.rank, rows(a));
        y.rank += 1;
    }
    if b.rank > 1 {
        y.set(y.rank, cols(b));
        y.rank += 1;
    }
    let bias = c.arg(2);
    if bias.kind != 0 && !broadcasts(bias, y) {
        c.fail();
        return;
    }
    if c.error() == 0 {
        c.dispatch(c.alloc(0, y).len);
    }
}

#[device]
fn axes(c: Context, rank: u32) -> u32 {
    if c.op == op::ARGMAX {
        return 1 << c.axis(c.attr(0), rank).min(7);
    }
    let list = c.arg(1);
    let n = if list.kind == 0 {
        c.attr(10) as u32
    } else {
        list.len
    };
    if n > rank || (list.kind != 0 && list.kind != I64) {
        c.fail();
        return 0;
    }
    if n == 0 {
        return if c.attr(7) & 32 == 0 {
            (1 << rank) - 1
        } else {
            0
        };
    }
    let mut mask = 0;
    for i in 0..n {
        let axis = if list.kind == I64 {
            c.read_i(list, i)
        } else {
            c.attr(11 + i) as i64
        };
        if axis < -(rank as i64) || axis >= rank as i64 {
            c.fail();
            return 0;
        }
        let bit = 1 << c.axis(axis as i32, rank).min(7);
        if mask & bit != 0 {
            c.fail();
            return 0;
        }
        mask |= bit;
    }
    mask
}

// The difference is a virtual tensor. Reject an oversized broadcast just
// as we would for materialized Sub, including strides on empty tensors.
#[device]
fn difference(c: Context, a: Tensor, b: Tensor) -> Tensor {
    if a.kind != F32 || b.kind != F32 {
        c.fail();
        return Tensor::empty();
    }
    let mut shape = ops::broadcast(c, a, b);
    shape.len = c.product(shape, 0, shape.rank);
    if !index::valid(shape) {
        c.fail();
        return Tensor::empty();
    }
    shape
}

#[device]
pub(super) fn prepare_math(c: Context) {
    let n = c.inputs();
    if n == 0 || n > 5 || c.outputs() != 1 {
        c.fail();
        return;
    }
    for j in 0..n {
        let input = c.arg(j);
        if input.kind != 0 && !index::valid(input) {
            c.fail();
            return;
        }
    }
    let a = c.arg(0);
    match c.op {
        op::MATMUL | op::GEMM => prepare_product(c, a, c.arg(1)),
        op::LAYERNORMALIZATION | op::SOFTMAX => {
            let d = c.axis(c.attr(0), a.rank);
            if a.kind != F32
                || a.dim(d) == 0
                || n > 3
                || c.error() != 0
                || (n > 1 && (c.op == op::SOFTMAX || d + 1 != a.rank))
            {
                c.fail();
                return;
            }
            for j in 1..n {
                if !broadcasts(c.arg(j), a) {
                    c.fail();
                    return;
                }
            }
            c.dispatch(c.alloc(0, a).len);
        }
        op::BATCHNORMALIZATION => {
            if a.kind != F32 || a.rank < 2 || n != 5 {
                c.fail();
                return;
            }
            for j in 1..5 {
                let v = c.arg(j);
                if v.kind != F32 || v.len != a.dim(1) {
                    c.fail();
                    return;
                }
            }
            c.dispatch(c.alloc(0, a).len);
        }
        op::REDUCESUM
        | op::REDUCEMEAN
        | op::REDUCEL2
        | op::REDUCEMAX
        | op::REDUCEMIN
        | op::ARGMAX => {
            let squared = c.op == op::REDUCESUM && n == 3;
            let a = if squared {
                difference(c, a, c.arg(2))
            } else {
                a
            };
            if !matches!(a.kind, I64 | F32 | F64)
                || (n > 2 && !squared)
                || (c.op == op::ARGMAX && n != 1)
            {
                c.fail();
                return;
            }
            let mask = axes(c, a.rank);
            // An empty selection preserves every input bit, including -0.
            // ReduceL2 still squares each element and takes the root.
            if mask == 0 && !squared && c.op != op::REDUCEL2 && c.error() == 0 {
                c.view(0, a);
                c.dispatch(0);
                return;
            }
            let mut y = Tensor::scalar(if c.op == op::ARGMAX { I64 } else { a.kind });
            for i in 0..a.rank {
                let reduced = mask & (1 << i) != 0;
                if reduced && a.dim(i) == 0 && matches!(c.op, op::ARGMAX | op::REDUCEMEAN) {
                    c.fail();
                    return;
                }
                if !reduced || c.attr(1) != 0 {
                    y.set(y.rank, if reduced { 1 } else { a.dim(i) });
                    y.rank += 1;
                }
            }
            if c.error() == 0 {
                c.dispatch(c.alloc(0, y).len);
            }
        }
        _ => c.fail(),
    }
}

// The first warp combines 64-apart and then 32-apart values. Its shuffle
// reduction finishes the same binary tree as the 128-lane WGPU reduction.
#[device]
pub(super) fn fold(value: f32, maximum: bool) -> f32 {
    static mut PARTS: SharedArray<f32, 128> = SharedArray::UNINIT;
    let p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTS) };
    let t = lane() as usize;
    // SAFETY: this kernel always has 128 lanes and only lanes 0..32
    // address the other three warp regions.
    unsafe { *p.add(t) = value };
    thread::sync_threads();
    if t < 32 {
        let (a, b, d) = unsafe { (*p.add(t + 32), *p.add(t + 64), *p.add(t + 96)) };
        let total = if maximum {
            warp::reduce_max_f32(value.max(b).max(a.max(d)))
        } else {
            warp::reduce_sum_f32((value + b) + (a + d))
        };
        if t == 0 {
            unsafe { *p = total };
        }
    }
    thread::sync_threads();
    let result = unsafe { *p };
    // Do not let a faster warp overwrite a partial before the last read.
    thread::sync_threads();
    result
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    float::ex2_approx_f32(x * core::f32::consts::LOG2_E)
}

// One warp per contiguous row. Keep the four independent sums of
// the 128-thread fold, including the 64-apart then 32-apart additions.
#[inline(always)]
fn layer_sum(x: [f32; 4]) -> f32 {
    warp::reduce_sum_f32((x[0] + x[2]) + (x[1] + x[3]))
}

#[device]
fn warp_layer(c: Context, a: Tensor, y: Tensor, width: u32, scale: Tensor, bias: Tensor, eps: f32) {
    let lane = warp::lane_id();
    let mut row = global() / 32;
    let rows = a.len / width;
    if row >= rows {
        return;
    }
    let mut gains = [0.0; 16];
    let mut shifts = [0.0; 16];
    #[unroll]
    for i in 0..16 {
        let j = lane + i as u32 * 32;
        if j < width {
            gains[i] = c.read_f(scale, j);
            shifts[i] = c.read_f(bias, j);
        }
    }
    while row < rows {
        let start = row * width;
        let mut values = [0.0; 16];
        let mut sums = [0.0; 4];
        #[unroll]
        for i in 0..16 {
            let j = lane + i as u32 * 32;
            if j < width {
                let v = c.read_f(a, start + j);
                values[i] = v;
                sums[i % 4] += v;
            }
        }
        let mean = float::div_rn_f32(layer_sum(sums), width as f32);
        let mut squares = [0.0; 4];
        #[unroll]
        for i in 0..16 {
            if lane + i as u32 * 32 < width {
                let v = values[i] - mean;
                values[i] = v;
                squares[i % 4] += float::mul_rn_f32(v, v);
            }
        }
        let variance = float::div_rn_f32(layer_sum(squares), width as f32);
        let denom = float::sqrt_rn_f32(variance + eps);
        #[unroll]
        for i in 0..16 {
            let j = lane + i as u32 * 32;
            if j < width {
                let v = float::div_rn_f32(values[i], denom);
                let out = float::mul_rn_f32(v, gains[i]) + shifts[i];
                c.put_f(y, start + j, out);
            }
        }
        row += blocks() * 4;
    }
}

#[device]
fn normalize(c: Context, a: Tensor, y: Tensor) {
    let d = c.axis(c.attr(0), a.rank);
    let width = a.dim(d).max(1);
    let inner = c.product(a, d + 1, a.rank).max(1);
    let softmax = c.op == op::SOFTMAX;
    let scale = c.arg(1);
    let bias = c.arg(2);
    let eps = f32::from_bits(c.attr(5) as u32);
    if !softmax
        && d + 1 == a.rank
        && width <= 512
        && scale.rank == 1
        && scale.len == width
        && bias.rank == 1
        && bias.len == width
    {
        return warp_layer(c, a, y, width, scale, bias, eps);
    }
    let mut row = block();
    while row < a.len / width {
        let base = row / inner * width * inner + row % inner;
        let mut total = if softmax { f32::NEG_INFINITY } else { 0.0 };
        let mut j = lane();
        while j < width {
            let v = c.read_f(a, base + j * inner);
            total = if softmax { total.max(v) } else { total + v };
            j += 128;
        }
        let first = fold(total, softmax);
        let center = if softmax {
            first
        } else {
            float::div_rn_f32(first, width as f32)
        };
        total = 0.0;
        j = lane();
        while j < width {
            let v = c.read_f(a, base + j * inner) - center;
            total += if softmax {
                exp(v)
            } else {
                float::mul_rn_f32(v, v)
            };
            j += 128;
        }
        let second = fold(total, false);
        let denom = if softmax {
            second
        } else {
            float::sqrt_rn_f32(float::div_rn_f32(second, width as f32) + eps)
        };
        j = lane();
        while j < width {
            let i = base + j * inner;
            let v = c.read_f(a, i) - center;
            let mut out = float::div_rn_f32(if softmax { exp(v) } else { v }, denom);
            if scale.kind != 0 {
                let at = if scale.rank == 1 && scale.len == width {
                    j
                } else {
                    ops::index(c, scale, y, i)
                };
                out = float::mul_rn_f32(out, c.read_f(scale, at));
            }
            if bias.kind != 0 {
                let at = if bias.rank == 1 && bias.len == width {
                    j
                } else {
                    ops::index(c, bias, y, i)
                };
                out += c.read_f(bias, at);
            }
            c.put_f(y, i, out);
            j += 128;
        }
        row += blocks();
    }
}

#[device]
fn batch_norm(c: Context, a: Tensor, y: Tensor) {
    let scale = c.arg(1);
    let bias = c.arg(2);
    let mean = c.arg(3);
    let variance = c.arg(4);
    let eps = f32::from_bits(c.attr(5) as u32);
    let inner = c.product(a, 2, a.rank).max(1);
    let mut i = global();
    while i < y.len {
        let channel = i / inner % a.dim(1).max(1);
        let v = c.read_f(a, i) - c.read_f(mean, channel);
        let denom = float::sqrt_rn_f32(c.read_f(variance, channel) + eps);
        let z = float::mul_rn_f32(float::div_rn_f32(v, denom), c.read_f(scale, channel));
        c.put_f(y, i, z + c.read_f(bias, channel));
        i += blocks() * 128;
    }
}

// Deposit the output index and the reduction index into separate axes.
// Normal contiguous axis ranges use one stride instead.
#[device]
fn offset(a: Tensor, mask: u32, mut p: u32, mut q: u32) -> u32 {
    let mut pos = 0;
    let mut stride = 1;
    let mut d = a.rank;
    while d > 0 {
        d -= 1;
        let n = a.dim(d).max(1);
        if mask & (1 << d) == 0 {
            pos += p % n * stride;
            p /= n;
        } else {
            pos += q % n * stride;
            q /= n;
        }
        stride *= n;
    }
    pos
}

// An ordered extremum over a contiguous piece of a row. The largest
// tensor has 2^28 elements, leaving a bit free to mark a NaN reset.
#[derive(Clone, Copy)]
struct Choice {
    bits: u64,
    index: u32,
}

const RESET: u32 = 1 << 31;

impl Choice {
    const EMPTY: Self = Self {
        bits: 0,
        index: u32::MAX,
    };

    #[inline(always)]
    fn combine(self, mut next: Self, kind: u32, op: u32, last: bool) -> Self {
        if next.index == u32::MAX {
            return self;
        }
        if self.index == u32::MAX || next.index & RESET != 0 {
            return next;
        }
        let (lt, eq, gt) = if kind == I64 {
            let (a, b) = (self.bits as i64, next.bits as i64);
            (a < b, a == b, a > b)
        } else {
            let (a, b) = (f64::from_bits(self.bits), f64::from_bits(next.bits));
            (a < b, a == b, a > b)
        };
        let keep = match op {
            op::ARGMAX => !(lt || last && eq),
            op::REDUCEMIN => lt,
            _ => gt,
        };
        if keep {
            self
        } else {
            next.index |= self.index & RESET;
            next
        }
    }
}

// One block per output. Combining adjacent intervals in input order
// preserves signed-zero ties, NaN handling and ArgMax's selected index.
#[device]
fn extrema(c: Context, a: Tensor, y: Tensor, count: u32, step: u32, last: bool) {
    static mut BITS: SharedArray<u64, 128> = SharedArray::UNINIT;
    static mut INDEX: SharedArray<u32, 128> = SharedArray::UNINIT;
    let bits = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BITS) };
    let index = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INDEX) };
    let lane = lane();
    let chunk = count.div_ceil(128);
    let begin = lane * chunk;
    let end = (begin + chunk).min(count);
    let mut i = block();
    while i < y.len {
        let base = i / step * count * step + i % step;
        let mut pick = Choice::EMPTY;
        for j in begin..end {
            let p = base + j * step;
            let mut item = Choice { bits: 0, index: j };
            if a.kind == I64 {
                item.bits = c.read_i(a, p) as u64;
            } else {
                let v = if a.kind == F64 {
                    c.read_d(a, p)
                } else {
                    c.read_f(a, p) as f64
                };
                item.bits = v.to_bits();
                if v.is_nan() {
                    if c.op == op::ARGMAX {
                        // Only the very first value can make ArgMax stick to NaN.
                        if j != 0 {
                            continue;
                        }
                    } else {
                        // A new NaN discards every preceding candidate.
                        item.index |= RESET;
                    }
                }
            }
            pick = pick.combine(item, a.kind, c.op, last);
        }
        let mut gap = 1;
        while gap < 128 {
            // SAFETY: active right halves publish to their own lane.
            // Active left halves read their partner only after the barrier.
            if lane % (2 * gap) == gap {
                unsafe {
                    *bits.add(lane as usize) = pick.bits;
                    *index.add(lane as usize) = pick.index;
                }
            }
            thread::sync_threads();
            if lane % (2 * gap) == 0 {
                let j = (lane + gap) as usize;
                let right = unsafe {
                    Choice {
                        bits: *bits.add(j),
                        index: *index.add(j),
                    }
                };
                pick = pick.combine(right, a.kind, c.op, last);
            }
            gap *= 2;
        }
        thread::sync_threads();
        if lane == 0 {
            if c.op == op::ARGMAX {
                c.put_i(y, i, pick.index as i64);
            } else if a.kind == I64 {
                c.put_i(y, i, pick.bits as i64);
            } else if a.kind == F64 {
                c.put_d(y, i, f64::from_bits(pick.bits));
            } else {
                c.put_f(y, i, f64::from_bits(pick.bits) as f32);
            }
        }
        i += blocks();
    }
}

#[device]
fn reduce(c: Context, a: Tensor, y: Tensor) {
    let mask = axes(c, a.rank);
    let count = a.len / y.len.max(1);
    let end = 32 - mask.leading_zeros();
    let strided = mask != 0 && mask.trailing_zeros() + mask.count_ones() != end;
    let step = c.product(a, end, a.rank).max(1);
    let last = c.attr(7) & 4 != 0;
    if !strided && count >= 128 && matches!(c.op, op::ARGMAX | op::REDUCEMAX | op::REDUCEMIN) {
        extrema(c, a, y, count, step, last);
        return;
    }
    let mut i = global();
    while i < y.len {
        let base = i / step * count * step + i % step;
        let mut selected = 0;
        let mut number = 0i64;
        let mut real = 0.0f64;
        if c.op == op::REDUCEMIN {
            number = i64::MAX;
            real = f64::INFINITY;
        } else if c.op == op::REDUCEMAX {
            number = i64::MIN;
            real = f64::NEG_INFINITY;
        }
        for j in 0..count {
            let p = if strided {
                offset(a, mask, i, j)
            } else {
                base + j * step
            };
            if a.kind == I64 {
                let v = c.read_i(a, p);
                match c.op {
                    op::ARGMAX => {
                        if j == 0 || v > number || (last && v == number) {
                            selected = j;
                            number = v;
                        }
                    }
                    op::REDUCEMIN => number = number.min(v),
                    op::REDUCEMAX => number = number.max(v),
                    op::REDUCEL2 => number = number.wrapping_add(v.wrapping_mul(v)),
                    _ => number = number.wrapping_add(v),
                }
            } else {
                let v = if a.kind == F64 {
                    c.read_d(a, p)
                } else {
                    c.read_f(a, p) as f64
                };
                match c.op {
                    op::ARGMAX => {
                        if j == 0 || v > real || (last && v == real) {
                            selected = j;
                            real = v;
                        }
                    }
                    // The CPU fold takes the new value for ties and unordered pairs.
                    op::REDUCEMIN => real = if real < v { real } else { v },
                    op::REDUCEMAX => real = if real > v { real } else { v },
                    op::REDUCEL2 => real += float::mul_rn_f64(v, v),
                    _ => real += v,
                }
            }
        }
        if c.op == op::ARGMAX {
            c.put_i(y, i, selected as i64);
        } else if a.kind == I64 {
            if c.op == op::REDUCEMEAN {
                number /= count.max(1) as i64;
            } else if c.op == op::REDUCEL2 {
                // Correct rounding at the upper edge of an integer bin.
                let root = float::sqrt_rn_f64(number.max(0) as f64) as i64;
                number = if root > 0 && root > number / root.max(1) {
                    root - 1
                } else {
                    root
                };
            }
            c.put_i(y, i, number);
        } else {
            if c.op == op::REDUCEMEAN {
                real = float::div_rn_f64(real, count.max(1) as f64);
            } else if c.op == op::REDUCEL2 {
                real = float::sqrt_rn_f64(real);
            }
            if a.kind == F64 {
                c.put_d(y, i, real);
            } else {
                c.put_f(y, i, real as f32);
            }
        }
        i += blocks() * 128;
    }
}

// Three operands encode ReduceSum((a - b)^2, axes). Keep both FP32
// roundings before the existing ordered FP64 accumulation. In particular
// do not contract a square with the running sum or use a norm identity.
#[device]
fn squared_distance(c: Context, a: Tensor, y: Tensor) {
    let b = c.arg(2);
    let shape = difference(c, a, b);
    let mask = axes(c, shape.rank);
    let count = shape.len / y.len.max(1);
    let last = shape.rank.saturating_sub(1);
    let rows = shape.rank != 0 && mask == 1 << last;
    let direct = rows && a.len == shape.len && b.rank == 1 && b.len == count;
    let mut i = global();
    while i < y.len {
        let mut sum = 0.0f64;
        for j in 0..count {
            let (left, right) = if direct {
                (i * count + j, j)
            } else {
                let p = offset(shape, mask, i, j);
                (ops::index(c, a, shape, p), ops::index(c, b, shape, p))
            };
            let delta = c.read_f(a, left) - c.read_f(b, right);
            sum += float::mul_rn_f32(delta, delta) as f64;
        }
        c.put_f(y, i, sum as f32);
        i += blocks() * 128;
    }
}

#[device]
// Make the loop path independent of tiled matmul's shared panels.
pub(super) fn run_math<const NESTED: bool>(c: Context) {
    // Only immutable descriptors determine the control flow around barriers.
    // A lane reporting an error still participates in every block operation.
    if c.tasks() == 0 {
        return;
    }
    let a = c.arg(0);
    let y = c.dst(0);
    if !index::valid(a) || !index::valid(y) || blocks() == 0 || blocks() > 1 << 20 {
        c.fail();
        return;
    }
    if y.len == 0 {
        return;
    }
    match c.op {
        op::GEMM | op::MATMUL => {
            let b = c.arg(1);
            if index::valid(b) {
                multiply::<NESTED>(c, a, b, y);
            } else {
                c.fail();
            }
        }
        op::SOFTMAX | op::LAYERNORMALIZATION => normalize(c, a, y),
        op::BATCHNORMALIZATION => batch_norm(c, a, y),
        op::REDUCESUM if c.inputs() == 3 => squared_distance(c, a, y),
        op::REDUCESUM
        | op::REDUCEMEAN
        | op::REDUCEL2
        | op::REDUCEMAX
        | op::REDUCEMIN
        | op::ARGMAX => reduce(c, a, y),
        _ => c.fail(),
    }
}
