// Vulkan can perform the same wrapping operations directly on 64-bit words.
alias Int = i64;
const I_ZERO = 0li;
const I_ONE = 1li;
const I_MAX = i64(0x7fffffffffffffff);
const I_MIN = i64(-9223372036854775807 - 1);

fn i_u(a: u32) -> Int { return i64(a); }
fn i_s(a: i32) -> Int { return i64(a); }
fn i_pair(lo: u32, hi: u32) -> Int {
    return bitcast<i64>(u64(lo) | (u64(hi) << 32u));
}
fn i_lo(a: Int) -> u32 { return u32(a); }
fn i_hi(a: Int) -> u32 { return u32(a >> 32u); }
fn i_eq(a: Int, b: Int) -> bool { return a == b; }
fn i_lt(a: Int, b: Int) -> bool { return a < b; }
fn u_lt(a: Int, b: Int) -> bool { return u64(a) < u64(b); }
fn i_min(a: Int, b: Int) -> Int { return min(a, b); }
fn i_max(a: Int, b: Int) -> Int { return max(a, b); }
fn i_neg(a: Int) -> Int { return -a; }
fn i_abs(a: Int) -> Int { return abs(a); }
fn i_add(a: Int, b: Int) -> Int { return a + b; }
fn i_sub(a: Int, b: Int) -> Int { return a - b; }
fn i_mul(a: Int, b: Int) -> Int { return a * b; }

fn i_shl(a: Int, b: u32) -> Int {
    if b >= 64u { return I_ZERO; }
    return a << b;
}
fn i_shr(a: Int, b: u32) -> Int {
    if b >= 64u { return I_ZERO; }
    return i64(u64(a) >> b);
}
fn u_clz(a: Int) -> u32 {
    let hi = i_hi(a);
    return select(countLeadingZeros(hi), 32u + countLeadingZeros(i_lo(a)), hi == 0u);
}

fn u_div(a: Int, b: Int) -> Int {
    if b == I_ZERO { return a; }
    if i_hi(a | b) == 0u { return i64(u32(a) / u32(b)); }
    return i64(u64(a) / u64(b));
}
fn i_div(a: Int, b: Int) -> Int {
    if b == I_ZERO { return a; }
    // Handle MIN / -1 at either width with wrapping negation.
    if b == -I_ONE { return -a; }
    if i64(i32(a)) == a && i64(i32(b)) == b { return i64(i32(a) / i32(b)); }
    return a / b;
}
fn i_rem(a: Int, b: Int) -> Int {
    if b == I_ZERO || b == -I_ONE { return I_ZERO; }
    if i64(i32(a)) == a && i64(i32(b)) == b { return i64(i32(a) % i32(b)); }
    return a % b;
}

fn i_float(a: Int) -> f32 {
    let mag = i_abs(a);
    if u64(mag) <= u64(0xffffffu) { return f32(i32(a)); }
    // Round directly to 24 significant bits, including ties above 2^53.
    let top = 63u - u_clz(mag);
    let shift = top - 23u;
    let sig = u32(i_shr(mag, shift));
    let tail = i_shl(mag, 64u - shift);
    let up = u_lt(I_MIN, tail) || (tail == I_MIN && (sig & 1u) != 0u);
    let bits = ((top + 126u) << 23u) + sig + u32(up);
    return bitcast<f32>((i_hi(a) & 0x80000000u) | bits);
}
