// WARP and SwiftShader trig approximations lose enough precision to change
// activations. Reduce to |x| <= tan(pi/8) for the atan series.
fn software_atan(x: f32) -> f32 {
    let inverse = abs(x) > 1.0;
    var u = abs(x);
    if inverse { u = 1.0/u; }
    let shift = u > 0.41421356;
    if shift { u = (u-1.0)/(u+1.0); }
    let z = u*u;
    var p = 1.0/17.0;
    p = -1.0/15.0 + z*p;
    p = 1.0/13.0 + z*p;
    p = -1.0/11.0 + z*p;
    p = 1.0/9.0 + z*p;
    p = -1.0/7.0 + z*p;
    p = 1.0/5.0 + z*p;
    p = -1.0/3.0 + z*p;
    var a = u + (u*z)*p;
    if shift { a += 0.7853981634; }
    if inverse { a = 1.5707963268-a; }
    return select(a, -a, x < 0.0);
}

// Snake has already reduced large angles modulo pi. Reflect the remaining
// angles to [0, pi/2] and compensate for rounding pi to a float.
fn software_sin(x: f32) -> f32 {
    var u = abs(x);
    if u > 3.141592654 { return sin(x); }
    if u > 1.570796327 { u = (3.141592654-u)-8.742278e-8; }
    let z = u*u;
    var p = 1.0/6227020800.0;
    p = -1.0/39916800.0 + z*p;
    p = 1.0/362880.0 + z*p;
    p = -1.0/5040.0 + z*p;
    p = 1.0/120.0 + z*p;
    p = -1.0/6.0 + z*p;
    let s = u+(u*z)*p;
    return select(s,-s,x < 0.0);
}
