// Two's complement, low word first. All arithmetic wraps at 64 bits.
alias Int = vec2<u32>;
const I_ZERO = Int(0u, 0u);
const I_ONE = Int(1u, 0u);
const I_MIN = Int(0u, 0x80000000u);
const I_MAX = Int(0xffffffffu, 0x7fffffffu);

fn i_u(a: u32) -> Int { return Int(a, 0u); }
fn i_s(a: i32) -> Int { return Int(u32(a), u32(a >> 31u)); }
fn i_pair(lo: u32, hi: u32) -> Int { return Int(lo, hi); }
fn i_lo(a: Int) -> u32 { return a.x; }
fn i_hi(a: Int) -> u32 { return a.y; }
fn i_eq(a: Int, b: Int) -> bool { return all(a == b); }
fn i_lt(a: Int, b: Int) -> bool {
    return select(i32(a.y) < i32(b.y), a.x < b.x, a.y == b.y);
}
fn u_lt(a: Int, b: Int) -> bool {
    return select(a.y < b.y, a.x < b.x, a.y == b.y);
}
fn i_min(a: Int, b: Int) -> Int { return select(b, a, i_lt(a, b)); }
fn i_max(a: Int, b: Int) -> Int { return select(a, b, i_lt(a, b)); }
fn i_neg(a: Int) -> Int { return Int(0u - a.x, ~a.y + u32(a.x == 0u)); }
fn i_abs(a: Int) -> Int { return select(a, i_neg(a), i32(a.y) < 0); }
fn i_add(a: Int, b: Int) -> Int {
    let lo = a.x + b.x;
    return Int(lo, a.y + b.y + u32(lo < a.x));
}
fn i_sub(a: Int, b: Int) -> Int {
    return Int(a.x - b.x, a.y - b.y - u32(a.x < b.x));
}
fn i_mul(a: Int, b: Int) -> Int {
    // Split the low words into 16-bit digits so both carries fit in u32.
    let al = a.x & 0xffffu;
    let ah = a.x >> 16u;
    let bl = b.x & 0xffffu;
    let bh = b.x >> 16u;
    let p = ah * bl + ((al * bl) >> 16u);
    let q = al * bh + (p & 0xffffu);
    let carry = ah * bh + (p >> 16u) + (q >> 16u);
    return Int(a.x * b.x, carry + a.y * b.x + a.x * b.y);
}

fn i_shl(a: Int, b: u32) -> Int {
    if b == 0u { return a; }
    if b >= 64u { return I_ZERO; }
    if b >= 32u { return Int(0u, a.x << (b - 32u)); }
    return Int(a.x << b, (a.y << b) | (a.x >> (32u - b)));
}
fn i_shr(a: Int, b: u32) -> Int {
    if b == 0u { return a; }
    if b >= 64u { return I_ZERO; }
    if b >= 32u { return i_u(a.y >> (b - 32u)); }
    return Int((a.x >> b) | (a.y << (32u - b)), a.y >> b);
}
fn u_clz(a: Int) -> u32 {
    return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}

fn u_divrem(a: Int, b: Int, want_rem: bool) -> Int {
    if i_eq(b, I_ZERO) { return select(a, I_ZERO, want_rem); }
    // Shape and index arithmetic usually needs only a single word.
    if (a.y | b.y) == 0u {
        if want_rem { return i_u(a.x % b.x); }
        return i_u(a.x / b.x);
    }
    if u_lt(a, b) { return select(I_ZERO, a, want_rem); }
    let mask = i_sub(b, I_ONE);
    if i_eq(b & mask, I_ZERO) {
        if want_rem { return a & mask; }
        return i_shr(a, 63u - u_clz(b));
    }
    // Align the leading bits and emit one quotient bit per subtraction.
    let shift = u_clz(b) - u_clz(a);
    var divisor = i_shl(b, shift);
    var r = a;
    var q = I_ZERO;
    for (var n = shift + 1u; n != 0u; n--) {
        let take = !u_lt(r, divisor);
        r = select(r, i_sub(r, divisor), take);
        q = i_shl(q, 1u) | i_u(u32(take));
        divisor = i_shr(divisor, 1u);
    }
    return select(q, r, want_rem);
}
fn u_div(a: Int, b: Int) -> Int { return u_divrem(a, b, false); }
fn i_div(a: Int, b: Int) -> Int {
    let q = u_div(i_abs(a), i_abs(b));
    return select(q, i_neg(q), i32(a.y ^ b.y) < 0);
}
fn i_rem(a: Int, b: Int) -> Int {
    let r = u_divrem(i_abs(a), i_abs(b), true);
    return select(r, i_neg(r), i32(a.y) < 0);
}

fn i_float(a: Int) -> f32 {
    let mag = i_abs(a);
    if mag.y == 0u && mag.x <= 0xffffffu { return f32(i32(a.x)); }
    // Round once using all discarded bits. The implicit leading one and
    // a possible carry from rounding both contribute to the exponent.
    let top = 63u - u_clz(mag);
    let shift = top - 23u;
    let sig = i_shr(mag, shift).x;
    let tail = i_shl(mag, 64u - shift);
    let up = u_lt(I_MIN, tail) || (i_eq(tail, I_MIN) && (sig & 1u) != 0u);
    let bits = ((top + 126u) << 23u) + sig + u32(up);
    return bitcast<f32>((a.y & 0x80000000u) | bits);
}
