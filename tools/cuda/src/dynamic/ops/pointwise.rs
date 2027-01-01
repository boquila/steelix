//! Elementwise kernels and row indexing.
use super::*;

#[device]
fn unary(c: Context, a: Tensor, t: Tensor, i: u32) {
    if a.kind == F64 {
        c.put_d(t, i, floor(c.read_d(a, i)));
        return;
    }
    let x = c.read_f(a, i);
    let v = match c.op {
        op::RELU => x.max(0.0),
        op::LEAKYRELU => {
            if x < 0.0 {
                x * f32::from_bits(c.attr(6) as u32)
            } else {
                x
            }
        }
        op::SIGMOID => 1.0 / (1.0 + crate::exp(-x)),
        op::COS | op::SIN => crate::map::trig(x, c.op == op::COS),
        op::ERF => crate::map::erf(x),
        op::NEG => -x,
        op::FLOOR => floor(x as f64) as f32,
        op::ATAN => atan(x),
        op::ROUND => round_even(x),
        op::TANH => crate::map::tanh(x),
        op::EXP => crate::exp(x),
        op::SQRT => cuda_device::float::sqrt_rn_f32(x),
        _ => {
            c.fail();
            return;
        }
    };
    c.put_f(t, i, v);
}

#[inline(always)]
fn compare(c: Context, lt: bool, eq: bool, gt: bool) -> i64 {
    let result = match c.op {
        op::EQUAL => eq,
        op::GREATER => gt,
        op::GREATEROREQUAL => gt || eq,
        op::LESS => lt,
        op::LESSOREQUAL => lt || eq,
        _ => {
            c.fail();
            return 0;
        }
    };
    result as i64
}

#[device]
fn integer(c: Context, x: i64, y: i64) -> i64 {
    match c.op {
        op::ADD => x.wrapping_add(y),
        op::SUB => x.wrapping_sub(y),
        op::MUL => x.wrapping_mul(y),
        op::MIN => x.min(y),
        op::MAX => x.max(y),
        op::AND => x & y,
        op::OR => x | y,
        op::DIV | op::MOD => {
            if y == 0 {
                c.fail();
                return 0;
            }
            // Unsigned magnitudes also handle INT64_MIN / -1 without
            // a signed overflow trap. The CPU uses wrapping_div.
            let den = y.unsigned_abs().max(1);
            if c.op == op::DIV {
                let q = (x.unsigned_abs() / den) as i64;
                return if (x < 0) != (y < 0) {
                    q.wrapping_neg()
                } else {
                    q
                };
            }
            let r = (x.unsigned_abs() % den) as i64;
            let r = if x < 0 { -r } else { r };
            if c.attr(7) & 64 == 0 && r != 0 && (r < 0) != (y < 0) {
                r.wrapping_add(y)
            } else {
                r
            }
        }
        _ => compare(c, x < y, x == y, x > y),
    }
}

#[device]
fn binary(c: Context, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    let j = index(c, a, t, i);
    let k = index(c, b, t, i);
    if a.kind == F32 {
        let x = c.read_f(a, j);
        let y = c.read_f(b, k);
        let v = match c.op {
            op::ADD => x + y,
            op::SUB => x - y,
            op::MUL => x * y,
            // Reciprocal multiplication can cross a voxel's Floor boundary.
            op::DIV => cuda_device::float::div_rn_f32(x, y),
            op::MIN => x.min(y),
            op::MAX => x.max(y),
            op::POW => crate::map::arithmetic(x, y, 13),
            _ => {
                c.put_i(t, i, compare(c, x < y, x == y, x > y));
                return;
            }
        };
        c.put_f(t, i, v);
    } else if a.kind == F64 {
        let x = c.read_d(a, j);
        let y = c.read_d(b, k);
        let v = match c.op {
            op::ADD => x + y,
            op::SUB => x - y,
            op::MUL => x * y,
            op::DIV => x / y,
            op::MIN => x.min(y),
            op::MAX => x.max(y),
            _ => {
                c.put_i(t, i, compare(c, x < y, x == y, x > y));
                return;
            }
        };
        c.put_d(t, i, v);
    } else {
        c.put_i(t, i, integer(c, c.read_i(a, j), c.read_i(b, k)));
    }
}

#[device]
pub(super) fn evaluate(c: Context, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    match c.op {
        op::PAD => pad(c, a, b, t, i),
        op::SNAKE => {
            let gain = c.arg(2);
            let x = c.read_f(a, index(c, a, t, i));
            let f = c.read_f(b, index(c, b, t, i));
            let g = c.read_f(gain, index(c, gain, t, i));
            let sine = crate::map::trig(x * f, false);
            c.put_f(t, i, cuda_device::float::fma_rn_f32(g, sine * sine, x));
        }
        op::CAST => cast(c, a, t, i),
        op::CONSTANTOFSHAPE => fill(c, t, i, b),
        op::EXPAND => c.copy_elem(t, i, a, index(c, a, t, i)),
        op::SPLIT | op::CONCAT => join(c, a, t, i),
        op::GATHER | op::GATHERELEMENTS => gather(c, a, b, t, i),
        op::TRANSPOSE | op::TILE | op::SLICE => remap(c, a, b, t, i),
        op::RANGE => {
            let step = c.arg(2);
            match a.kind {
                F32 => {
                    let delta = cuda_device::float::mul_rn_f32(i as f32, c.read_f(step, 0));
                    c.put_f(t, i, c.read_f(a, 0) + delta);
                }
                F64 => {
                    let delta = cuda_device::float::mul_rn_f64(i as f64, c.read_d(step, 0));
                    c.put_d(t, i, c.read_d(a, 0) + delta);
                }
                _ => {
                    let delta = c.read_i(step, 0).wrapping_mul(i as i64);
                    c.put_i(t, i, c.read_i(a, 0).wrapping_add(delta));
                }
            }
        }
        op::TRILU => {
            if a.rank < 2 {
                c.fail();
                return;
            }
            let w = a.dim(a.rank - 1).max(1);
            let h = a.dim(a.rank - 2).max(1);
            let delta = (i % w) as i64 - (i / w % h) as i64;
            let offset = if b.kind == 0 { 0 } else { c.read_i(b, 0) };
            let keep = if c.attr(7) & 8 != 0 {
                delta >= offset
            } else {
                delta <= offset
            };
            if keep {
                c.copy_elem(t, i, a, i);
            } else {
                fill(c, t, i, Tensor::empty());
            }
        }
        op::WHERE => {
            let src = if c.read_i(a, index(c, a, t, i)) != 0 {
                b
            } else {
                c.arg(2)
            };
            c.copy_elem(t, i, src, index(c, src, t, i));
        }
        op::CLIP => {
            let z = c.arg(2);
            if a.kind == F32 {
                let mut x = c.read_f(a, i);
                if b.kind != 0 {
                    x = x.max(c.read_f(b, 0));
                }
                if z.kind != 0 {
                    x = x.min(c.read_f(z, 0));
                }
                c.put_f(t, i, x);
            } else {
                let mut x = c.read_i(a, i);
                if b.kind != 0 {
                    x = x.max(c.read_i(b, 0));
                }
                if z.kind != 0 {
                    x = x.min(c.read_i(z, 0));
                }
                c.put_i(t, i, x);
            }
        }
        op::NOT => c.put_i(t, i, (c.read_i(a, i) == 0) as i64),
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
        | op::SQRT => unary(c, a, t, i),
        _ => binary(c, a, b, t, i),
    }
}

// A single contiguous run of broadcast axes repeats each input chunk.
// Scalars and identical shapes use constant and flat addressing. More
// complex patterns fall through to the general multi-axis indexer.
#[derive(Clone, Copy)]
struct Repeat {
    run: u32,
    period: u32,
}

impl Repeat {
    #[inline(always)]
    fn new(src: Tensor, dst: Tensor) -> Self {
        if src.len == dst.len {
            return Self { run: 1, period: 1 };
        }
        if src.len == 1 {
            return Self { run: 0, period: 1 };
        }
        let mut run = 1;
        let mut period = 1;
        let mut closed = false;
        for i in 0..dst.rank {
            let input = if i < src.rank {
                src.dim(src.rank - i - 1)
            } else {
                1
            };
            let output = dst.dim(dst.rank - i - 1);
            if input != output {
                if closed || input != 1 {
                    return Self { run: 0, period: 0 };
                }
                period *= output;
            } else if output > 1 {
                if period == run {
                    run *= output;
                    period = run;
                } else {
                    closed = true;
                }
            }
        }
        Self { run, period }
    }

    #[inline(always)]
    fn at(self, i: u32) -> u32 {
        if self.period == 1 {
            return i * self.run;
        }
        let row = i / self.period;
        if self.run == 1 {
            row
        } else {
            row * self.run + i % self.run
        }
    }
}

// Shape preparation has already validated broadcast compatibility. Compute
// each operand's addressing once per thread instead of once per element.
#[device]
pub(super) fn pointwise(c: Context, a: Tensor, b: Tensor, t: Tensor) -> bool {
    let x = Repeat::new(a, t);
    let y = Repeat::new(b, t);
    if x.period == 0 || y.period == 0 {
        return false;
    }
    let snake = c.op == op::SNAKE;
    let gain = if snake { c.arg(2) } else { Tensor::empty() };
    if snake {
        if gain.rank != b.rank {
            return false;
        }
        for d in 0..b.rank {
            if gain.dim(d) != b.dim(d) {
                return false;
            }
        }
    }
    let mut i = global();
    let stride = blocks() * 128;
    while i < t.len {
        #[unroll]
        for j in 0..4u32 {
            let pos = i + stride * j;
            if pos < t.len {
                let left = c.read_f(a, x.at(pos));
                let at = y.at(pos);
                let right = c.read_f(b, at);
                let value = match c.op {
                    op::ADD => left + right,
                    op::SUB => left - right,
                    op::MUL => left * right,
                    op::DIV => cuda_device::float::div_rn_f32(left, right),
                    _ => {
                        let sine = crate::map::trig(left * right, false);
                        cuda_device::float::fma_rn_f32(c.read_f(gain, at), sine * sine, left)
                    }
                };
                c.put_f(t, pos, value);
            }
        }
        i += stride * 4;
    }
    true
}

#[device]
pub(super) fn gather_rows(c: Context, a: Tensor, b: Tensor, t: Tensor) {
    let rows = a.dim(0);
    if rows == 0 || a.len == 0 {
        c.fail();
        return;
    }
    let width = a.len / rows;
    let mut i = global();
    while i < t.len {
        let index = i / width;
        let row = bound(c.read_i(b, index), rows as i64);
        if row < 0 || row >= rows as i64 {
            c.fail();
            return;
        }
        c.copy_elem(t, i, a, row as u32 * width + (i - index * width));
        i += blocks() * 128;
    }
}

// Precompute strides once per thread. The generic indexers still handle
// arbitrary slice intervals, permutations and numbers of pieces.
#[device]
pub(super) fn copy_rows(c: Context, a: Tensor, t: Tensor) -> bool {
    let d = slice_axis(c, a.rank, 0);
    let (begin, step, _) = interval(c, a.dim(d), 0);
    if step != 1 {
        return false;
    }
    let inner = c.product(a, d + 1, a.rank);
    let input = inner * a.dim(d);
    let output = inner * t.dim(d);
    let offset = inner * begin as u32;
    if output == 0 {
        return false;
    }
    let mut i = global();
    while i < t.len {
        let row = i / output;
        let col = i - row * output;
        c.copy_elem(t, i, a, row * input + offset + col);
        i += blocks() * 128;
    }
    true
}

#[device]
pub(super) fn pair(c: Context, a: Tensor, b: Tensor, t: Tensor) {
    let split = c.op == op::SPLIT;
    let (whole, left, right) = if split { (a, t, c.dst(1)) } else { (t, a, b) };
    let d = c.axis(c.attr(0), whole.rank);
    let inner = c.product(whole, d + 1, whole.rank);
    let width = (whole.dim(d) * inner).max(1);
    let cut = left.dim(d) * inner;
    let mut i = global();
    while i < whole.len {
        let row = i / width;
        let col = i - row * width;
        let (part, j) = if col < cut {
            (left, row * cut + col)
        } else {
            (right, row * (width - cut) + (col - cut))
        };
        if split {
            c.copy_elem(part, j, whole, i);
        } else {
            c.copy_elem(whole, i, part, j);
        }
        i += blocks() * 128;
    }
}

#[device]
pub(super) fn permute(c: Context, a: Tensor, t: Tensor) {
    let mut strides = [0u32; 4];
    let mut dims = [1u32; 4];
    #[unroll]
    for j in 0..4 {
        if (j as u32) < a.rank {
            let out = a.rank - j as u32 - 1;
            let d = perm(c, a.rank, out);
            strides[j] = c.product(a, d + 1, a.rank);
            dims[j] = t.dim(out).max(1);
        }
    }
    let mut i = global();
    while i < t.len {
        let mut src = 0;
        let mut pos = i;
        #[unroll]
        for j in 0..3 {
            let row = pos / dims[j];
            src += (pos - row * dims[j]) * strides[j];
            pos = row;
        }
        c.copy_elem(t, i, a, src + pos * strides[3]);
        i += blocks() * 128;
    }
}

#[device]
pub(super) fn select(c: Context, a: Tensor, b: Tensor, t: Tensor) -> bool {
    let other = c.arg(2);
    let condition = Repeat::new(a, t);
    let yes = Repeat::new(b, t);
    let no = Repeat::new(other, t);
    if condition.period == 0 || yes.period == 0 || no.period == 0 {
        return false;
    }
    let mut i = global();
    while i < t.len {
        if c.read_i(a, condition.at(i)) != 0 {
            c.copy_elem(t, i, b, yes.at(i));
        } else {
            c.copy_elem(t, i, other, no.at(i));
        }
        i += blocks() * 128;
    }
    true
}

// The preceding scale and shift are separate ONNX operations. Keep both
// rounding points before evaluating the periodic activation.
#[device]
pub(super) fn affine_snake(c: Context, a: Tensor, x: Tensor, t: Tensor) {
    use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
    let b = c.arg(2);
    let frequency = c.arg(3);
    let gain = c.arg(4);
    let repeat = Repeat::new(a, t);
    let mut aligned = x.len == t.len
        && repeat.period != 0
        && b.rank == a.rank
        && frequency.rank == a.rank
        && gain.rank == a.rank;
    for d in 0..a.rank {
        aligned &= b.dim(d) == a.dim(d) && frequency.dim(d) == a.dim(d) && gain.dim(d) == a.dim(d);
    }
    let mut i = global();
    while i < t.len {
        let (u, v, w, p, q) = if aligned {
            let at = repeat.at(i);
            (at, i, at, at, at)
        } else {
            (
                index(c, a, t, i),
                index(c, x, t, i),
                index(c, b, t, i),
                index(c, frequency, t, i),
                index(c, gain, t, i),
            )
        };
        let product = mul_rn_f32(c.read_f(a, u), c.read_f(x, v));
        let input = add_rn_f32(product, c.read_f(b, w));
        let phase = mul_rn_f32(input, c.read_f(frequency, p));
        let sine = crate::map::trig(phase, false);
        c.put_f(t, i, fma_rn_f32(c.read_f(gain, q), sine * sine, input));
        i += blocks() * 128;
    }
}
