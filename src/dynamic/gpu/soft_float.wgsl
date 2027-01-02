// IEEE binary64 for adapters without double-precision shaders. Both the
// tensor representation and the integer helpers put the low word first.
alias Double = vec2<u32>;
const D_SIGN = 0x80000000u;
const D_INF = 0x7ff00000u;
const D_NAN = Double(0u, 0x7ff80000u);

fn d_bits(x: Double) -> Int { return x; }
fn d_raw(x: Int) -> Double { return x; }
fn d_pi() -> Double { return Double(0x54442d18u, 0x400921fbu); }
fn d_abs_bits(x: Double) -> Int { return Int(x.x, x.y & ~D_SIGN); }
fn d_zero(x: Double) -> bool { return (x.x | (x.y & ~D_SIGN)) == 0u; }
fn d_nan(x: Double) -> bool { return u_lt(Int(0u, D_INF), d_abs_bits(x)); }
fn d_inf(x: Double) -> bool { return x.x == 0u && (x.y & ~D_SIGN) == D_INF; }
fn d_exp(x: Double) -> i32 { return i32((x.y >> 20u) & 2047u); }

// Order signed zeros for min/max, but compare them equal for Eq and Lt.
fn d_before(a: Double, b: Double) -> bool {
    let neg = (a.y & D_SIGN) != 0u;
    if ((a.y ^ b.y) & D_SIGN) != 0u { return neg; }
    return select(u_lt(a,b), u_lt(b,a), neg);
}
fn d_eq(a: Double, b: Double) -> bool {
    return (i_eq(a,b) && !d_nan(a)) || (d_zero(a) && d_zero(b));
}
fn d_lt(a: Double, b: Double) -> bool {
    return !d_nan(a) && !d_nan(b) && !(d_zero(a) && d_zero(b)) && d_before(a,b);
}
fn d_min(a: Double, b: Double) -> Double {
    return select(b, a, d_nan(b) || (!d_nan(a) && d_before(a,b)));
}
fn d_max(a: Double, b: Double) -> Double {
    return select(b, a, d_nan(b) || (!d_nan(a) && d_before(b,a)));
}

// Keep the exponent biased by 1023, even when normalizing subnormals.
// For every finite nonzero value, bit 52 of the significand is set.
struct DParts { m: Int, e: i32 }
fn d_unpack(x: Double) -> DParts {
    let e = d_exp(x);
    let m = Int(x.x, x.y & 0xfffffu);
    if e != 0 { return DParts(m | Int(0u, 0x100000u), e); }
    let n = u_clz(m) - 11u;
    return DParts(i_shl(m,n), 1-i32(n));
}

// A sticky low bit records any nonzero bits shifted out. Keep it through
// exponent alignment and underflow so each result is rounded only once.
fn d_jam(x: Int, n: u32) -> Int {
    if n == 0u { return x; }
    if n >= 64u { return i_u(u32((x.x | x.y) != 0u)); }
    let lost = i_shl(x,64u-n);
    return i_shr(x,n) | i_u(u32((lost.x | lost.y) != 0u));
}

// Bits 2..0 are guard, round and sticky. On an exact tie, increment
// only if the retained low bit is odd.
fn d_nearest(m: Int) -> Int {
    let up = (m.x & 7u) > 4u || (m.x & 15u) == 12u;
    return i_add(i_shr(m,3u), i_u(u32(up)));
}

// The leading bit of m is at position 55. Adding it to e-1 handles
// rounding carries, including the boundary between subnormal and normal.
fn d_pack(s: u32, e: i32, m: Int) -> Double {
    if e >= 2047 { return Double(0u, s | D_INF); }
    var v = m;
    if e <= 0 { v = d_jam(v,u32(1-e)); }
    let q = d_nearest(v);
    return Double(q.x, s | (q.y + (u32(max(e-1,0)) << 20u)));
}

fn d_from_i(x: Int) -> Double {
    if (x.x | x.y) == 0u { return Double(0u); }
    let s = x.y & D_SIGN;
    let m = i_abs(x);
    let n = u_clz(m);
    return d_pack(s,1086-i32(n),d_jam(i_shl(m,n),8u));
}

fn d_from_u(x: u32) -> Double {
    if x == 0u { return Double(0u); }
    let n = countLeadingZeros(x);
    let m = x << n;
    return Double(m << 21u, ((1054u-n) << 20u) | ((m & 0x7fffffffu) >> 11u));
}

// Rust float-to-integer casts truncate toward zero and saturate on overflow.
fn d_to_i(x: Double) -> Int {
    let e = d_exp(x);
    if e < 1023 || d_nan(x) { return Int(0u); }
    let neg = (x.y & D_SIGN) != 0u;
    if e >= 1086 { return select(I_MAX, I_MIN, neg); }
    let m = Int(x.x, (x.y & 0xfffffu) | 0x100000u);
    var v: Int;
    if e >= 1075 { v = i_shl(m,u32(e-1075)); }
    else { v = i_shr(m,u32(1075-e)); }
    return select(v, i_neg(v), neg);
}

fn d_from_f(x: f32) -> Double {
    let bits = bitcast<u32>(x);
    let s = bits & D_SIGN;
    let field = (bits >> 23u) & 255u;
    var e = field + 896u;
    var m = bits & 0x7fffffu;
    if field == 0u {
        if m == 0u { return Double(0u,s); }
        let n = countLeadingZeros(m)-8u;
        m = (m << n) & 0x7fffffu;
        e = 897u-n;
    } else if field == 255u {
        e = 2047u;
        if m != 0u { m |= 0x400000u; }
    }
    return Double(m << 29u, s | (e << 20u) | (m >> 3u));
}

fn d_to_f(x: Double) -> f32 {
    let s = x.y & D_SIGN;
    let e = d_exp(x);
    if e > 1150 {
        var bits = s | 0x7f800000u;
        if d_nan(x) { bits |= 0x400000u | ((x.y & 0xfffffu) << 3u) | (x.x >> 29u); }
        return bitcast<f32>(bits);
    }
    if e < 873 { return bitcast<f32>(s); }
    let m = Int(x.x, (x.y & 0xfffffu) | 0x100000u);
    let q = d_nearest(d_jam(m,26u+u32(max(897-e,0))));
    return bitcast<f32>(s | (q.x + (u32(max(e-897,0)) << 23u)));
}

fn d_add(a: Double, b: Double) -> Double {
    if d_nan(a) || d_nan(b) { return D_NAN; }
    let same = ((a.y ^ b.y) & D_SIGN) == 0u;
    if d_inf(a) {
        if d_inf(b) && !same { return D_NAN; }
        return a;
    }
    if d_inf(b) { return b; }
    if d_zero(a) && d_zero(b) { return a & b; }
    if d_zero(a) { return b; }
    if d_zero(b) { return a; }

    // Subtract the smaller magnitude from the larger. If cancellation
    // needs more than one left shift, both aligned operands are exact.
    let swap = u_lt(d_abs_bits(a),d_abs_bits(b));
    let big = select(a,b,swap);
    let s = big.y & D_SIGN;
    let x = d_unpack(big);
    let y = d_unpack(select(b,a,swap));
    let p = i_shl(x.m,3u);
    let q = d_jam(i_shl(y.m,3u),u32(x.e-y.e));
    if same {
        let sum = i_add(p,q);
        if sum.y >= 0x1000000u { return d_pack(s,x.e+1,d_jam(sum,1u)); }
        return d_pack(s,x.e,sum);
    }
    let diff = i_sub(p,q);
    if (diff.x | diff.y) == 0u { return Double(0u); }
    let n = u_clz(diff)-8u;
    return d_pack(s,x.e-i32(n),i_shl(diff,n));
}

fn d_sub(a: Double, b: Double) -> Double { return d_add(a,b ^ Double(0u,D_SIGN)); }

fn d_mul(a: Double, b: Double) -> Double {
    let s = (a.y ^ b.y) & D_SIGN;
    if d_nan(a) || d_nan(b) { return D_NAN; }
    if d_inf(a) || d_inf(b) {
        if d_zero(a) || d_zero(b) { return D_NAN; }
        return Double(0u,s | D_INF);
    }
    if d_zero(a) || d_zero(b) { return Double(0u,s); }

    // Form the full 106-bit product with four 32-by-32 multiplies.
    let x = d_unpack(a);
    let y = d_unpack(b);
    let lo = i_mul(i_u(x.m.x),i_u(y.m.x));
    let cross1 = i_mul(i_u(x.m.x),i_u(y.m.y));
    let cross2 = i_mul(i_u(x.m.y),i_u(y.m.x));
    let mid = i_add(i_add(cross1,cross2),i_u(lo.y));
    let hi = i_add(i_mul(i_u(x.m.y),i_u(y.m.y)),i_u(mid.y));
    // Bit 104 or 105 is the leading bit. Keep 56 bits including rounding.
    let carry = u32(hi.y >= 0x200u);
    let n = 15u-carry;
    let sticky = u32((lo.x | (mid.x << n)) != 0u);
    let m = i_shl(hi,n) | i_u((mid.x >> (32u-n)) | sticky);
    return d_pack(s,x.e+y.e-1023+i32(carry),m);
}

fn d_div(a: Double, b: Double) -> Double {
    let s = (a.y ^ b.y) & D_SIGN;
    if d_nan(a) || d_nan(b) || (d_inf(a) && d_inf(b)) || (d_zero(a) && d_zero(b)) {
        return D_NAN;
    }
    if d_inf(a) || d_zero(b) { return Double(0u,s | D_INF); }
    if d_zero(a) || d_inf(b) { return Double(0u,s); }

    // Normalize the quotient to [1,2). Generate the remaining 52 bits
    // and one guard bit. Any remainder contributes to the sticky bit.
    let x = d_unpack(a);
    let y = d_unpack(b);
    let n = u32(u_lt(x.m,y.m));
    var r = i_sub(i_shl(x.m,n),y.m);
    var q = i_u(1u);
    for (var k = 0u; k < 53u; k++) {
        r = i_shl(r,1u);
        let take = !u_lt(r,y.m);
        r = select(r,i_sub(r,y.m),take);
        q = i_shl(q,1u) | i_u(u32(take));
    }
    let m = i_shl(q,2u) | i_u(u32((r.x | r.y) != 0u));
    return d_pack(s,x.e-y.e+1023-i32(n),m);
}

fn d_sqrt(a: Double) -> Double {
    if d_zero(a) { return a; }
    if (a.y & D_SIGN) != 0u || d_nan(a) { return D_NAN; }
    if d_inf(a) { return a; }

    // Make the exponent even and extract one root bit per input pair.
    // The final digit is the guard bit, with the remainder as sticky.
    let x = d_unpack(a);
    let odd = (x.e-1023) & 1;
    var digits = i_shl(x.m,10u+u32(odd));
    var r = Int(0u);
    var q = Int(0u);
    for (var k = 0u; k < 54u; k++) {
        r = i_shl(r,2u) | i_u(digits.y >> 30u);
        digits = i_shl(digits,2u);
        let trial = i_shl(q,2u) | i_u(1u);
        let take = !u_lt(r,trial);
        r = select(r,i_sub(r,trial),take);
        q = i_shl(q,1u) | i_u(u32(take));
    }
    let m = i_shl(q,2u) | i_u(u32((r.x | r.y) != 0u));
    return d_pack(0u,1023+(x.e-1023-odd)/2,m);
}

// direction is -1 for floor, 1 for ceil, or 0 for ties-to-even.
fn d_integral(x: Double, direction: i32) -> Double {
    let e = d_exp(x);
    if e >= 1075 || d_zero(x) { return x; }
    let s = x.y & D_SIGN;
    let away = (direction < 0 && s != 0u) || (direction > 0 && s == 0u);
    if e < 1023 {
        let up = away || (direction == 0 && u_lt(Int(0u,0x3fe00000u),d_abs_bits(x)));
        return Double(0u,s | select(0u,0x3ff00000u,up));
    }
    let unit = i_shl(i_u(1u),u32(1075-e));
    let tail = x & i_sub(unit,i_u(1u));
    if (tail.x | tail.y) == 0u { return x; }
    let base = i_sub(x,tail);
    let midpoint = i_shr(unit,1u);
    let odd = any((base & unit) != Int(0u));
    let up = away || (direction == 0 && (u_lt(midpoint,tail) || (odd && i_eq(tail,midpoint))));
    return select(base,i_add(base,unit),up);
}
fn d_floor(x: Double) -> Double { return d_integral(x,-1); }
fn d_ceil(x: Double) -> Double { return d_integral(x,1); }
fn d_round(x: Double) -> Double { return d_integral(x,0); }
