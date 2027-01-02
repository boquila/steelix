fn prepare_stft() {
    let x = arg(0u);
    let step = arg(1u);
    let window = arg(2u);
    let n = arg(3u).dims[0];
    let len = x.dims[1];
    if x.kind != F32 || (x.rank != 2u && !(x.rank == 3u && x.dims[2] == 1u)) ||
        step.kind != I64 || step.len != 1u || len < n ||
        (window.kind != 0u && (window.kind != F32 || window.rank != 1u || window.len != n)) {
        fail(); return;
    }
    let hop = ops_dim(read_i(step,0u));
    if hop == 0u { fail(); return; }
    var y = x;
    y.rank = 4u;
    y.dims[1] = (len-n)/hop+1u;
    y.dims[2] = select(n,n/2u+1u,attr(0u) != 0);
    y.dims[3] = 2u;
    _ = alloc(0u,y);
    groups(y.dims[1],y.dims[0],1u);
}

fn pair_value(t: Tensor, i: u32) -> vec2f {
    return vec2f(read_f(t,2u*i),read_f(t,2u*i+1u));
}
fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}

var<workgroup> wave: array<vec2f,2048>;

fn fft(roots: Tensor, m: u32, lane: u32) {
    workgroupBarrier();
    for (var width = 2u; width <= m; width*=2u) {
        let mid = width/2u;
        for (var i = lane; i < m/2u; i+=128u) {
            let at = i/mid*width+i%mid;
            let a = wave[at];
            let b = wave[at+mid];
            let j = i%mid*(m/width);
            wave[at] = a+cmul(pair_value(roots,j),b);
            wave[at+mid] = a+cmul(pair_value(roots,j+m/2u),b);
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(128)
fn spectrum(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let x = arg(0u);
#if NATIVE_64
    let first = g.y*x.dims[1]+g.x*u32(read_i(arg(1u),0u));
#else
    let first = g.y*x.dims[1]+g.x*i_lo(read_i(arg(1u),0u));
#endif
    let window = arg(2u);
    let chirp = arg(3u);
    let roots = arg(inputs()-1u);
    let y = dst(0u);
    let bins = y.dims[2];
    // Broadcast frame dimensions before reusing the full 16 KiB for the FFT.
    if lane == 0u { wave[0] = vec2f(f32(chirp.dims[0]),f32(roots.dims[0])); }
    let dims = vec2u(workgroupUniformLoad(&wave[0]));
    let n = dims.x;
    let m = dims.y;
    let shift = 32u-firstTrailingBit(m);
    for (var i = lane; i < m; i+=128u) {
        var v = vec2f(0.0);
        if i < n {
            v.x = read_f(x,first+i);
            if window.kind != 0u { v.x *= read_f(window,i); }
            if m != n { v = v.x*pair_value(chirp,i); }
        }
        wave[reverseBits(i)>>shift] = v;
    }
    fft(roots,m,lane);
    if m != n {
        let spectrum_b = arg(4u);
        for (var i = lane; i < m; i+=128u) {
            let j = reverseBits(i)>>shift;
            if i <= j {
                let v = cmul(wave[i],pair_value(spectrum_b,i));
                wave[i] = cmul(wave[j],pair_value(spectrum_b,j));
                wave[j] = v;
            }
        }
        fft(roots,m,lane);
    }
    for (var i = lane; i < bins; i+=128u) {
        var v = wave[i];
        if m != n { v = cmul(wave[(m-i)%m],pair_value(chirp,i))/f32(m); }
        let at = ((g.y*y.dims[1]+g.x)*bins+i)*2u;
        put_f(y,at,v.x);
        put_f(y,at+1u,v.y);
    }
}
