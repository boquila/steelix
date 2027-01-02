fn prepare_lstm() {
    let x = arg(0u);
    let r = arg(1u);
    let b = arg(2u);
    let lengths = arg(3u);
    let batch = x.dims[1];
    let dirs = r.dims[0];
    let hidden = r.dims[1];
    if x.rank != 3u || x.kind != F32 || batch == 0u || hidden > 1024u || x.dims[2] != dirs*4u*hidden ||
        (b.kind != 0u && (b.kind != F32 || b.rank != 2u || b.dims[0] != dirs || b.dims[1] != 8u*hidden)) ||
        (lengths.kind != 0u && (lengths.kind != I64 || lengths.rank != 1u || lengths.len != batch)) {
        fail(); return;
    }
    for (var i = 4u; i < inputs(); i++) {
        let v = arg(i);
        if v.kind != 0u && (v.kind != F32 || v.rank != 3u || v.dims[0] != dirs ||
            v.dims[1] != batch || v.dims[2] != hidden) { fail(); return; }
    }
    var y = x;
    y.rank = 4u;
    y.dims[1] = dirs;
    y.dims[2] = batch;
    y.dims[3] = hidden;
    _ = alloc(0u,y);
    y.rank = 3u;
    y.dims[0] = dirs;
    y.dims[1] = batch;
    y.dims[2] = hidden;
    for (var i = 1u; i < outputs(); i++) { _ = alloc(i,y); }
    groups(batch,dirs,1u);
}

// A workgroup owns a direction and a batch row. A barrier separates the
// preceding hidden state from the next one, without a dispatch per step.
var<workgroup> prev_h: array<f32,1024>;
var<workgroup> sequence_length: u32;

fn gates4(t: Tensor, base: u32, h: u32) -> vec4f {
    return vec4f(read_f(t,base),read_f(t,base+h),read_f(t,base+2u*h),read_f(t,base+3u*h));
}

@compute @workgroup_size(256)
fn recur(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let x = arg(0u);
    let r = arg(1u);
    let bias = arg(2u);
    let lengths = arg(3u);
    let h0 = arg(4u);
    let c0 = arg(5u);
    let steps = x.dims[0];
    let batch = x.dims[1];
    let dirs = r.dims[0];
    let h = r.dims[1];
    let gates = 4u*h;
    let base = (g.y*batch+g.x)*h;
    let reverse = g.y == 1u || attr(0u) == 1;
    let y = dst(0u);
    if lane == 0u {
        sequence_length = steps;
        if lengths.kind != 0u {
            let n = read_i(lengths,g.x);
#if NATIVE_64
            if n < 0 || n > i64(steps) { fail(); }
            else { sequence_length = u32(n); }
#else
            if u_lt(i_u(steps),n) { fail(); }
            else { sequence_length = i_lo(n); }
#endif
        }
    }
    var cell: array<f32,4>;
    var next: array<f32,4>;
    for (var i = lane; i < h; i+=256u) {
        if h0.kind != 0u { prev_h[i] = read_f(h0,base+i); }
        if c0.kind != 0u { cell[i/256u] = read_f(c0,base+i); }
    }
    let count = workgroupUniformLoad(&sequence_length);
    for (var t = 0u; t < count; t++) {
        let time = select(t,count-1u-t,reverse);
        let start = ((time*batch+g.x)*dirs+g.y)*gates;
        for (var i = lane; i < h; i+=256u) {
            var v = vec4f(0.0);
            for (var k = 0u; k < h; k++) {
                v = fma(vec4f(prev_h[k]),gates4(r,(g.y*h+k)*gates+i,h),v);
            }
            v += gates4(x,start+i,h);
            if bias.kind != 0u {
                let b = g.y*2u*gates+i;
                v += gates4(bias,b,h)+gates4(bias,b+gates,h);
            }
            let gate = vec3f(1.0)/(vec3f(1.0)+exp(-v.xyz));
            let j = i/256u;
            cell[j] = gate.z*cell[j]+gate.x*tanh(v.w);
            next[j] = gate.y*tanh(cell[j]);
            put_f(y,time*batch*dirs*h+base+i,next[j]);
        }
        workgroupBarrier();
        for (var i = lane; i < h; i+=256u) { prev_h[i] = next[i/256u]; }
        workgroupBarrier();
    }
    for (var i = lane; i < h; i+=256u) {
        for (var t = count; t < steps; t++) { put_f(y,t*batch*dirs*h+base+i,0.0); }
        if outputs() >= 2u { put_f(dst(1u),base+i,prev_h[i]); }
        if outputs() >= 3u { put_f(dst(2u),base+i,cell[i/256u]); }
    }
}
