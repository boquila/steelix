// Native counterpart of the two-word arithmetic used on portable devices.
alias Double = f64;
fn d_from_f(x: f32) -> Double { return f64(x); }
fn d_from_i(x: Int) -> Double { return f64(x); }
fn d_from_u(x: u32) -> Double { return f64(x); }
fn d_to_i(x: Double) -> Int { return i64(x); }
fn d_to_f(x: Double) -> f32 { return f32(x); }
fn d_add(x: Double, y: Double) -> Double { return x+y; }
fn d_sub(x: Double, y: Double) -> Double { return x-y; }
fn d_mul(x: Double, y: Double) -> Double { return x*y; }
fn d_div(x: Double, y: Double) -> Double { return x/y; }
fn d_min(x: Double, y: Double) -> Double { return min(x,y); }
fn d_max(x: Double, y: Double) -> Double { return max(x,y); }
fn d_lt(x: Double, y: Double) -> bool { return x < y; }
fn d_eq(x: Double, y: Double) -> bool { return x == y; }
fn d_floor(x: Double) -> Double { return floor(x); }
fn d_ceil(x: Double) -> Double { return ceil(x); }
fn d_round(x: Double) -> Double { return round(x); }
fn d_sqrt(x: Double) -> Double { return sqrt(x); }
fn d_bits(x: Double) -> Int { return bitcast<i64>(x); }
fn d_raw(x: Int) -> Double { return bitcast<f64>(x); }
fn d_pi() -> Double { return f64(3.141592653589793); }
