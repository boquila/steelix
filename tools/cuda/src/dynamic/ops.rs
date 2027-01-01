//! Dynamic views, indexing and elementwise operators. Dimensions are
//! checked while preparing a step. Only materialized results need tasks.
use super::*;
mod pointwise;
use pointwise::{affine_snake, copy_rows, evaluate, gather_rows, pair, permute, pointwise, select};

const MAX: u32 = 1 << 28;

#[inline(always)]
fn extent(c: Context, n: i64) -> u32 {
    if n < 0 || n > MAX as i64 {
        c.fail();
        return 0;
    }
    n as u32
}

// Keep a zero extent separate. The remaining dimensions must still
// admit valid strides when a later operation consumes an empty view.
#[device]
fn size(c: Context, t: Tensor) -> u32 {
    let mut n = 1u32;
    let mut empty = false;
    if t.rank > 8 {
        c.fail();
        return 0;
    }
    for j in 0..t.rank {
        let d = t.dim(j);
        if d > MAX / n.max(1) {
            c.fail();
            return 0;
        }
        n *= d.max(1);
        empty |= d == 0;
    }
    if empty { 0 } else { n }
}

#[inline(always)]
fn bound(x: i64, width: i64) -> i64 {
    if x < 0 { x + width } else { x }
}

#[inline(always)]
fn axis(c: Context, v: i64, rank: u32) -> u32 {
    let d = bound(v, rank as i64);
    if d < 0 || d >= rank as i64 || d >= 8 {
        c.fail();
        return 0;
    }
    d as u32
}

#[device]
pub(super) fn broadcast(c: Context, a: Tensor, b: Tensor) -> Tensor {
    let mut t = a;
    t.rank = a.rank.max(b.rank);
    if t.rank > 8 {
        c.fail();
        return Tensor::empty();
    }
    for k in 0..t.rank {
        let x = if k < a.rank { a.dim(a.rank - 1 - k) } else { 1 };
        let y = if k < b.rank { b.dim(b.rank - 1 - k) } else { 1 };
        if x != 1 && y != 1 && x != y {
            c.fail();
            return Tensor::empty();
        }
        t.set(t.rank - 1 - k, if x == 1 { y } else { x });
    }
    t
}

#[device]
pub(super) fn index(c: Context, a: Tensor, y: Tensor, i: u32) -> u32 {
    if a.rank > y.rank || y.rank > 8 || i >= y.len {
        c.fail();
        return 0;
    }
    if a.len == y.len {
        return i;
    }
    if a.len == 1 {
        return 0;
    }
    let mut src = 0;
    let mut rem = i;
    let mut stride = 1;
    for k in 0..a.rank {
        let w = a.dim(a.rank - 1 - k);
        let n = y.dim(y.rank - 1 - k).max(1);
        if w != 1 {
            src += rem % n * stride;
        }
        stride *= w;
        rem /= n;
    }
    src
}

#[device]
fn view(c: Context, a: Tensor, b: Tensor) {
    let mut t = a;
    match c.op {
        op::FLATTEN => {
            let d = c.attr(0);
            let d = if d == a.rank as i32 {
                a.rank
            } else {
                c.axis(d, a.rank)
            };
            t.rank = 2;
            t.set(0, c.product(a, 0, d));
            t.set(1, c.product(a, d, a.rank));
        }
        op::RESHAPE => {
            if b.kind != I64 || b.len > 8 {
                c.fail();
                return;
            }
            t.rank = b.len;
            let mut infer = 8;
            for j in 0..b.len {
                let d = c.read_i(b, j);
                if d == -1 {
                    if infer != 8 {
                        c.fail();
                        return;
                    }
                    infer = j;
                    t.set(j, 1);
                } else if d == 0 && c.attr(7) & 16 == 0 {
                    if j >= a.rank {
                        c.fail();
                        return;
                    }
                } else {
                    t.set(j, extent(c, d));
                }
            }
            if infer != 8 {
                let n = size(c, t);
                if n == 0 {
                    c.fail();
                    return;
                }
                t.set(infer, a.len / n);
            }
        }
        op::SQUEEZE | op::UNSQUEEZE => {
            let add = c.op == op::UNSQUEEZE;
            if b.len > 8 || ((add || b.kind != 0) && b.kind != I64) {
                c.fail();
                return;
            }
            let rank = if add { a.rank + b.len } else { a.rank };
            if rank > 8 || b.len > rank {
                c.fail();
                return;
            }
            let mut mask = 0;
            for j in 0..b.len {
                let d = axis(c, c.read_i(b, j), rank);
                let flag = 1 << (d & 7);
                if mask & flag != 0 || (!add && a.dim(d) != 1) {
                    c.fail();
                    return;
                }
                mask |= flag;
            }
            let mut src = 0;
            t.rank = 0;
            for j in 0..rank {
                let marked = mask & (1 << (j & 7)) != 0;
                if !add && (marked || (b.kind == 0 && a.dim(j) == 1)) {
                    src += 1;
                    continue;
                }
                if add && marked {
                    t.set(t.rank, 1);
                } else {
                    t.set(t.rank, a.dim(src));
                    src += 1;
                }
                t.rank += 1;
            }
        }
        _ => {}
    }
    if size(c, t) != a.len {
        c.fail();
        return;
    }
    if c.error() == 0 {
        c.view(0, t);
    }
}

#[inline(always)]
fn perm(c: Context, rank: u32, j: u32) -> u32 {
    if c.attr(10) == 0 {
        rank - 1 - j
    } else {
        c.attr(11 + j) as u32
    }
}

#[inline(always)]
fn slice_axis(c: Context, rank: u32, j: u32) -> u32 {
    let axes = c.arg(3);
    if axes.kind == 0 {
        j
    } else {
        axis(c, c.read_i(axes, j), rank)
    }
}

// Clamp INT64_MIN/MAX before forming the signed interval. The result is
// (first, stride, count), also for a reversed or empty slice.
#[device]
fn interval(c: Context, width: u32, j: u32) -> (i64, i64, u32) {
    let step = c.arg(4);
    let s = if step.kind == 0 { 1 } else { c.read_i(step, j) };
    if s == 0 {
        c.fail();
        return (0, 1, 0);
    }
    if width == 0 {
        return (0, 1, 0);
    }
    let w = width as i64;
    let s = s.max(-w).min(w);
    let neg = (s < 0) as i64;
    let first = bound(c.read_i(c.arg(1), j), w).max(0).min(w - neg);
    let end = bound(c.read_i(c.arg(2), j), w).max(-neg).min(w);
    let delta = if s > 0 { end - first } else { first - end };
    let step = s.unsigned_abs() as u32;
    (first, s, (delta.max(0) as u32).div_ceil(step.max(1)))
}

#[device]
fn range_len(c: Context, a: Tensor, b: Tensor, step: Tensor) -> u32 {
    if c.inputs() != 3
        || !matches!(a.kind, I64 | F32 | F64)
        || b.kind != a.kind
        || step.kind != a.kind
        || a.len != 1
        || b.len != 1
        || step.len != 1
    {
        c.fail();
        return 0;
    }
    if a.kind != I64 {
        // Compute in the original precision. For example, 1 / 0.01f32
        // rounds to 100 in FP32, but promoting before division gives 101
        // elements after the ceiling.
        let n = if a.kind == F32 {
            let (x, y, s) = (c.read_f(a, 0), c.read_f(b, 0), c.read_f(step, 0));
            if s == 0.0 || !x.is_finite() || !y.is_finite() || !s.is_finite() {
                c.fail();
                return 0;
            }
            cuda_device::float::div_rn_f32(y - x, s) as f64
        } else {
            let (x, y, s) = (c.read_d(a, 0), c.read_d(b, 0), c.read_d(step, 0));
            if s == 0.0 || !x.is_finite() || !y.is_finite() || !s.is_finite() {
                c.fail();
                return 0;
            }
            cuda_device::float::div_rn_f64(y - x, s)
        };
        if n > MAX as f64 {
            c.fail();
            return 0;
        }
        let whole = n.max(0.0) as u32;
        return whole + (n > whole as f64) as u32;
    }
    let x = c.read_i(a, 0);
    let y = c.read_i(b, 0);
    let s = c.read_i(step, 0);
    if s == 0 {
        c.fail();
        return 0;
    }
    if (s > 0 && x >= y) || (s < 0 && x <= y) {
        return 0;
    }
    // The full signed interval fits in a u64, including a MIN step.
    let delta = if s > 0 {
        y.wrapping_sub(x)
    } else {
        x.wrapping_sub(y)
    } as u64;
    let n = 1 + (delta - 1) / s.unsigned_abs().max(1);
    if n > MAX as u64 {
        c.fail();
        return 0;
    }
    n as u32
}

#[device]
fn split(c: Context, a: Tensor, b: Tensor) {
    let count = c.outputs();
    let d = c.axis(c.attr(0), a.rank);
    if count == 0 || count > MAX || (b.kind != 0 && (b.len != count || b.kind != I64)) {
        c.fail();
        return;
    }
    let mut left = a.dim(d);
    let default = left.div_ceil(count.max(1));
    for j in 0..count {
        let n = if b.kind != 0 {
            extent(c, c.read_i(b, j))
        } else if j + 1 == count {
            left
        } else {
            default
        };
        if n > left {
            c.fail();
            return;
        }
        let mut t = a;
        t.set(d, n);
        if c.error() != 0 {
            return;
        }
        c.alloc(j, t);
        left -= n;
    }
    if left != 0 {
        c.fail();
        return;
    }
    if c.error() == 0 {
        c.dispatch(a.len);
    }
}

#[inline(always)]
pub(super) fn shape(c: Context, a: Tensor, t: Tensor) {
    let n = a.rank as i64;
    let start = bound(c.attr(8) as i64, n).max(0).min(n);
    write_shape(c, a, t, start as u32);
}

#[inline(always)]
fn write_shape(c: Context, a: Tensor, t: Tensor, start: u32) {
    for j in 0..t.len.min(8) {
        c.put_i(t, j, a.dim(start + j) as i64);
    }
}

#[device]
pub(super) fn prepare_ops(c: Context) {
    c.dispatch(0);
    if c.inputs() == 0 || c.inputs() > MAX || (c.op != op::SPLIT && c.outputs() != 1) {
        c.fail();
        return;
    }
    let a = c.arg(0);
    let b = c.arg(1);
    let z = c.arg(2);
    if !super::index::valid(a)
        || (b.kind != 0 && !super::index::valid(b))
        || (z.kind != 0 && !super::index::valid(z))
    {
        c.fail();
        return;
    }
    let mut t = a;
    match c.op {
        op::IDENTITY | op::FLATTEN | op::RESHAPE | op::SQUEEZE | op::UNSQUEEZE => {
            view(c, a, b);
            return;
        }
        op::SHAPE => {
            let n = a.rank as i64;
            let start = bound(c.attr(8) as i64, n).max(0).min(n);
            let end = bound(c.attr(9) as i64, n).max(start).min(n);
            t.kind = I64;
            t.rank = 1;
            t.set(0, (end - start) as u32);
            t = c.alloc(0, t);
            write_shape(c, a, t, start as u32);
            return;
        }
        op::CONSTANTOFSHAPE | op::EXPAND => {
            let fill = c.op == op::CONSTANTOFSHAPE;
            let dims = if fill { a } else { b };
            if dims.kind != I64 || dims.len > 8 {
                c.fail();
                return;
            }
            t.rank = dims.len;
            for j in 0..dims.len {
                t.set(j, extent(c, c.read_i(dims, j)));
            }
            if fill {
                if b.kind != 0 && b.len != 1 {
                    c.fail();
                    return;
                }
                t.kind = if b.kind == 0 { F32 } else { b.kind };
            } else {
                t = broadcast(c, a, t);
            }
        }
        op::RANGE => {
            t.rank = 1;
            t.set(0, range_len(c, a, b, z));
        }
        op::CAST => {
            t.kind = c.attr(2) as u32;
            if !matches!(t.kind, F32 | I64 | F64 | BOOL) {
                c.fail();
                return;
            }
            if t.kind == a.kind {
                c.view(0, a);
                return;
            }
        }
        op::CONCAT => {
            let d = c.axis(c.attr(0), a.rank);
            for j in 1..c.inputs() {
                let p = c.arg(j);
                if p.rank != a.rank || p.kind != a.kind || (j > 2 && !super::index::valid(p)) {
                    c.fail();
                    return;
                }
                for k in 0..a.rank {
                    if k != d && a.dim(k) != p.dim(k) {
                        c.fail();
                        return;
                    }
                }
                t.set(d, extent(c, t.dim(d) as i64 + p.dim(d) as i64));
                if c.error() != 0 {
                    return;
                }
            }
        }
        op::SPLIT => {
            split(c, a, b);
            return;
        }
        op::GATHER | op::GATHERELEMENTS => {
            if a.rank == 0 || b.kind != I64 {
                c.fail();
                return;
            }
            let d = c.axis(c.attr(0), a.rank);
            if c.op == op::GATHERELEMENTS {
                if a.rank != b.rank {
                    c.fail();
                    return;
                }
                for j in 0..a.rank {
                    if j != d && b.dim(j) > a.dim(j) {
                        c.fail();
                        return;
                    }
                }
                t.dims = b.dims;
            } else {
                t.rank = a.rank - 1 + b.rank;
                if t.rank > 8 {
                    c.fail();
                    return;
                }
                for j in d..t.rank {
                    let width = if j < d + b.rank {
                        b.dim(j - d)
                    } else {
                        a.dim(j + 1 - b.rank)
                    };
                    t.set(j, width);
                }
            }
        }
        op::TRANSPOSE => {
            let explicit = c.attr(10) != 0 || c.attr(7) & (1 << 10) != 0;
            if explicit && c.attr(10) != a.rank as i32 {
                c.fail();
                return;
            }
            let mut seen = 0;
            for j in 0..a.rank {
                let d = perm(c, a.rank, j);
                let flag = 1 << (d & 7);
                if d >= a.rank || seen & flag != 0 {
                    c.fail();
                    return;
                }
                seen |= flag;
                t.set(j, a.dim(d));
            }
        }
        op::SLICE => {
            let axes = c.arg(3);
            let steps = c.arg(4);
            if b.len > a.rank
                || b.kind != I64
                || z.kind != I64
                || z.len != b.len
                || (axes.kind != 0 && (axes.len != b.len || axes.kind != I64))
                || (steps.kind != 0 && (steps.len != b.len || steps.kind != I64))
            {
                c.fail();
                return;
            }
            let mut seen = 0;
            for j in 0..b.len {
                let d = slice_axis(c, a.rank, j);
                let flag = 1 << (d & 7);
                if seen & flag != 0 {
                    c.fail();
                    return;
                }
                seen |= flag;
                t.set(d, interval(c, a.dim(d), j).2);
            }
        }
        op::TILE => {
            if b.kind != I64 || b.len != a.rank {
                c.fail();
                return;
            }
            for j in 0..a.rank {
                let repeat = extent(c, c.read_i(b, j));
                t.set(j, extent(c, a.dim(j) as i64 * repeat as i64));
            }
        }
        op::PAD => t = pad_shape(c, a, b, z),
        op::SNAKE if c.inputs() == 5 => {
            let f = c.arg(3);
            let gain = c.arg(4);
            if a.kind != F32
                || b.kind != F32
                || z.kind != F32
                || f.kind != F32
                || gain.kind != F32
                || !super::index::valid(f)
                || !super::index::valid(gain)
            {
                c.fail();
                return;
            }
            let product = broadcast(c, a, b);
            size(c, product);
            let shifted = broadcast(c, product, z);
            size(c, shifted);
            t = broadcast(c, broadcast(c, shifted, f), gain);
        }
        op::SNAKE => {
            if c.inputs() != 3 || a.kind != F32 || b.kind != F32 || z.kind != F32 {
                c.fail();
                return;
            }
            t = broadcast(c, broadcast(c, a, b), z);
        }
        op::WHERE => {
            if a.kind != BOOL || b.kind == 0 || b.kind != z.kind {
                c.fail();
                return;
            }
            t = broadcast(c, broadcast(c, b, z), a);
        }
        op::TRILU => {
            if a.rank < 2 || (b.kind != 0 && (b.len != 1 || b.kind != I64)) {
                c.fail();
                return;
            }
        }
        op::CLIP => {
            if !matches!(a.kind, F32 | I64)
                || (b.kind != 0 && (b.kind != a.kind || b.len != 1))
                || (z.kind != 0 && (z.kind != a.kind || z.len != 1))
            {
                c.fail();
                return;
            }
        }
        op::NOT if a.kind == BOOL => {}
        op::FLOOR if a.kind == F64 => {}
        op::RELU
        | op::LEAKYRELU
        | op::SIGMOID
        | op::COS
        | op::SIN
        | op::ERF
        | op::NEG
        | op::FLOOR
        | op::EXP
        | op::ATAN
        | op::ROUND
        | op::TANH
        | op::SQRT
            if a.kind == F32 => {}
        op::ADD
        | op::SUB
        | op::MUL
        | op::DIV
        | op::MOD
        | op::MIN
        | op::MAX
        | op::POW
        | op::AND
        | op::OR
        | op::EQUAL
        | op::LESS
        | op::GREATER
        | op::LESSOREQUAL
        | op::GREATEROREQUAL => {
            if c.inputs() != 2 || a.kind != b.kind {
                c.fail();
                return;
            }
            t = broadcast(c, a, b);
            match c.op {
                op::AND | op::OR if a.kind == BOOL => {}
                op::EQUAL => t.kind = BOOL,
                op::LESS | op::GREATER | op::LESSOREQUAL | op::GREATEROREQUAL if a.kind != BOOL => {
                    t.kind = BOOL
                }
                op::MOD if a.kind == I64 => {}
                op::POW if a.kind == F32 => {}
                op::ADD | op::SUB | op::MUL | op::DIV | op::MIN | op::MAX if a.kind != BOOL => {}
                _ => {
                    c.fail();
                    return;
                }
            }
        }
        _ => {
            c.fail();
            return;
        }
    }
    if c.error() == 0 {
        c.dispatch(c.alloc(0, t).len);
    }
}

// Each lane owns one element of the whole tensor. Split reverses the
// direction without assigning any destination to two different lanes.
#[device]
fn join(c: Context, a: Tensor, t: Tensor, i: u32) {
    let split = c.op == op::SPLIT;
    let whole = if split { a } else { t };
    let d = c.axis(c.attr(0), whole.rank);
    let inner = c.product(whole, d + 1, whole.rank);
    let width = (whole.dim(d) * inner).max(1);
    let mut col = i % width;
    let count = if split { c.outputs() } else { c.inputs() };
    for k in 0..count {
        let part = if split { c.dst(k) } else { c.arg(k) };
        let n = part.dim(d) * inner;
        if col < n {
            let j = (i / width) * n + col;
            if split {
                c.copy_elem(part, j, whole, i);
            } else {
                c.copy_elem(whole, i, part, j);
            }
            return;
        }
        col -= n;
    }
    c.fail();
}

#[device]
fn gather(c: Context, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    let elements = c.op == op::GATHERELEMENTS;
    let d = c.axis(c.attr(0), a.rank);
    let inner = c.product(a, d + 1, a.rank).max(1);
    let n = a.dim(d);
    let k = if elements {
        i
    } else {
        i / inner % b.len.max(1)
    };
    let pos = bound(c.read_i(b, k), n as i64);
    if pos < 0 || pos >= n as i64 {
        c.fail();
        return;
    }
    let mut src = pos as u32 * inner;
    if elements {
        let mut rem = i;
        let mut stride = 1;
        for k in 0..a.rank {
            let j = a.rank - 1 - k;
            let len = b.dim(j).max(1);
            if j != d {
                src += rem % len * stride;
            }
            rem /= len;
            stride *= a.dim(j);
        }
    } else {
        src += i / inner / b.len.max(1) * n * inner + i % inner;
    }
    c.copy_elem(t, i, a, src);
}

#[device]
fn remap(c: Context, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    let mut src = 0;
    let mut rem = i;
    for k in 0..a.rank {
        let d = a.rank - 1 - k;
        let dim = if c.op == op::TRANSPOSE {
            perm(c, a.rank, d)
        } else {
            d
        };
        if dim >= a.rank {
            c.fail();
            return;
        }
        let width = t.dim(d).max(1);
        let mut col = rem % width;
        rem /= width;
        if c.op == op::TILE {
            col %= a.dim(dim).max(1);
        } else if c.op == op::SLICE {
            for j in 0..b.len.min(8) {
                if slice_axis(c, a.rank, j) == d {
                    let (first, step, _) = interval(c, a.dim(d), j);
                    let pos = first + col as i64 * step;
                    if pos < 0 || pos >= a.dim(d) as i64 {
                        c.fail();
                        return;
                    }
                    col = pos as u32;
                    break;
                }
            }
        }
        src += col * c.product(a, dim + 1, a.rank);
    }
    c.copy_elem(t, i, a, src);
}

#[inline(always)]
fn fill(c: Context, t: Tensor, i: u32, scalar: Tensor) {
    if scalar.kind != 0 {
        c.copy_elem(t, i, scalar, 0);
    } else if t.kind == F32 {
        c.put_f(t, i, 0.0);
    } else if t.kind == F64 {
        c.put_d(t, i, 0.0);
    } else {
        c.put_i(t, i, 0);
    }
}

#[device]
fn cast(c: Context, a: Tensor, t: Tensor, i: u32) {
    if a.kind == I64 || a.kind == BOOL {
        let v = c.read_i(a, i);
        match t.kind {
            F32 => c.put_f(t, i, v as f32),
            F64 => c.put_d(t, i, v as f64),
            BOOL => c.put_i(t, i, (v != 0) as i64),
            _ => c.put_i(t, i, v),
        }
    } else {
        let v = if a.kind == F32 {
            c.read_f(a, i) as f64
        } else {
            c.read_d(a, i)
        };
        match t.kind {
            F32 => c.put_f(t, i, v as f32),
            F64 => c.put_d(t, i, v),
            BOOL => c.put_i(t, i, (v != 0.0) as i64),
            _ => c.put_i(t, i, v as i64),
        }
    }
}

// At 2^52 every finite double is already integral. Keep infinities,
// NaNs and signed zeros unchanged without requiring CUDA libdevice.
#[inline(always)]
fn floor(x: f64) -> f64 {
    if x == 0.0 || x.abs() >= 4_503_599_627_370_496.0 || x.is_nan() {
        return x;
    }
    let y = x as i64 as f64;
    if x < y { y - 1.0 } else { y }
}

// Reduce to |v| <= tan(pi/8), where the next term of the alternating
// series is below 3e-9. Preserve negative zero and handle infinities.
#[inline(always)]
fn atan(x: f32) -> f32 {
    let a = x.abs();
    let z = if a > 1.0 { 1.0 / a } else { a };
    let mid = z > core::f32::consts::SQRT_2 - 1.;
    let v = if mid { (z - 1.) / (z + 1.) } else { z };
    let q = -v * v;
    let mut p = 1. / 19.;
    for i in 0..9 {
        p = cuda_device::float::fma_rn_f32(p, q, 1. / ((17 - 2 * i) as f32));
    }
    let y = if mid {
        core::f32::consts::FRAC_PI_4 + v * p
    } else {
        v * p
    };
    let y = if a > 1.0 {
        core::f32::consts::FRAC_PI_2 - y
    } else {
        y
    };
    y.copysign(x)
}

#[inline(always)]
fn round_even(x: f32) -> f32 {
    // At 2^23 every finite f32 value is integral. Below it, adding
    // 2^23 rounds to an integer with ties to even.
    let magnitude = x.abs();
    if magnitude < 8_388_608. {
        let shifted = cuda_device::float::add_rn_f32(magnitude, 8_388_608.);
        (shifted - 8_388_608.).copysign(x)
    } else {
        x
    }
}

// The shape is validated before any thread addresses the padded view.
#[device]
fn pad_shape(c: Context, a: Tensor, pads: Tensor, value: Tensor) -> Tensor {
    let axes = c.arg(3);
    let count = if axes.kind == 0 { a.rank } else { axes.len };
    if c.inputs() > 4
        || pads.kind != I64
        || count > a.rank
        || pads.len != 2 * count
        || (axes.kind != 0 && axes.kind != I64)
        || (value.kind != 0 && (value.kind != a.kind || value.len != 1))
        || (a.len == 0 && c.attr(7) & 512 != 0)
    {
        c.fail();
        return Tensor::empty();
    }
    let mut t = a;
    let mut mask = 0u32;
    for j in 0..count {
        let d = if axes.kind == 0 {
            j
        } else {
            axis(c, c.read_i(axes, j), a.rank)
        };
        let bit = 1u32 << (d & 7);
        let before = c.read_i(pads, j);
        let Some(change) = before.checked_add(c.read_i(pads, j + count)) else {
            c.fail();
            return Tensor::empty();
        };
        if mask & bit != 0 || change.unsigned_abs() > MAX as u64 {
            c.fail();
            return Tensor::empty();
        }
        mask |= bit;
        t.set(d, extent(c, a.dim(d) as i64 + change));
    }
    t
}

#[device]
fn pad(c: Context, a: Tensor, pads: Tensor, t: Tensor, i: u32) {
    let axes = c.arg(3);
    let mut src = 0;
    let mut step = 1;
    let mut rest = i;
    for j in 0..a.rank {
        let d = a.rank - 1 - j;
        let width = a.dim(d);
        let size = t.dim(d).max(1);
        let pos = (rest % size) as i64;
        rest /= size;
        let mut offset = 0;
        if axes.kind == 0 {
            offset = c.read_i(pads, d);
        } else {
            for y in 0..axes.len {
                if axis(c, c.read_i(axes, y), a.rank) == d {
                    offset = c.read_i(pads, y);
                }
            }
        }
        let mut v = pos.wrapping_sub(offset);
        if v as u64 >= width as u64 {
            if c.attr(7) & 512 == 0 {
                fill(c, t, i, c.arg(2));
                return;
            }
            // Reduce the offset before subtracting to avoid signed overflow.
            let period = (2 * width.saturating_sub(1)).max(1) as i64;
            v = (pos - offset % period) % period;
            v = v.abs().min(period - v.abs());
        }
        src += step * (v as u32);
        step *= width;
    }
    c.copy_elem(t, i, a, src);
}

#[device]
pub(super) fn run_ops(c: Context) {
    let n = c.tasks();
    if n == 0 && matches!(c.op, op::DIV | op::MOD) && c.error() == 0 {
        // The CPU checks all integer divisors, even when broadcasting to zero elements.
        let b = c.arg(1);
        let mut i = global();
        while b.kind == I64 && i < b.len {
            if c.read_i(b, i) == 0 {
                c.fail();
                return;
            }
            i += blocks().max(1) * 128;
        }
        return;
    }
    if global() >= n || c.error() != 0 {
        return;
    }
    if n > MAX {
        c.fail();
        return;
    }
    let a = c.arg(0);
    let b = c.arg(1);
    let t = c.dst(0);
    if n >= 128 {
        match c.op {
            op::SLICE if b.len == 1 && copy_rows(c, a, t) => return,
            op::TRANSPOSE if a.rank <= 4 => return permute(c, a, t),
            op::SPLIT if c.outputs() == 2 => return pair(c, a, b, t),
            op::CONCAT if c.inputs() == 2 => return pair(c, a, b, t),
            op::WHERE if select(c, a, b, t) => return,
            _ => {}
        }
    }
    if c.op == op::SNAKE && c.inputs() == 5 {
        return affine_snake(c, a, b, t);
    }
    if c.op == op::GATHER && c.attr(0) == 0 && n >= 128 {
        gather_rows(c, a, b, t);
        return;
    }
    if n >= 128
        && a.kind == F32
        && matches!(c.op, op::ADD | op::SUB | op::MUL | op::DIV | op::SNAKE)
        && pointwise(c, a, b, t)
    {
        return;
    }
    let mut i = global();
    let stride = blocks().max(1) * 128;
    while i < n {
        evaluate(c, a, b, t, i);
        i += stride;
    }
}
