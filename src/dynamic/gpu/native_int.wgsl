// Vulkan can perform the same wrapping operations directly on 64-bit words.
alias Int = i64;
const I_ZERO = 0li;
const I_ONE = 1li;
const I_MAX = i64(0x7fffffffffffffff);
const I_MIN = ~I_MAX;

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

fn u_div(a: Int, b: Int) -> Int { return i64(u64(a) / u64(b)); }
fn i_div(a: Int, b: Int) -> Int { return a / b; }
fn i_rem(a: Int, b: Int) -> Int { return a % b; }
fn i_float(a: Int) -> f32 { return f32(a); }
