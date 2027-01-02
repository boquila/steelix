fn matrix_rows(a: Tensor) -> u32 {
    if a.rank == 1u { return 1u; }
    return a.dims[a.rank-2u];
}

fn matrix_cols(b: Tensor) -> u32 {
    if b.rank == 1u { return 1u; }
    return b.dims[b.rank-1u];
}

fn batch_shape(t: Tensor, rank: u32) -> Tensor {
    var shape = t;
    shape.rank = max(rank,2u)-2u;
    shape.len = product(t,0u,shape.rank);
    return shape;
}

fn math_broadcast(v: Tensor, out: Tensor) {
    if v.kind != F32 || v.rank > out.rank { fail(); return; }
    for (var j = 0u; j < v.rank; j++) {
        if v.dims[j] != 1u && v.dims[j] != out.dims[out.rank-v.rank+j] { fail(); }
    }
}

fn prepare_matrix(op: u32, a: Tensor, b: Tensor) {
    if a.rank == 0u || b.rank == 0u || a.kind != F32 || b.kind != F32 ||
        (op == OP_Gemm && (a.rank != 2u || b.rank != 2u)) ||
        a.dims[a.rank-1u] != b.dims[max(b.rank, 2u)-2u] { fail(); return; }
    let m = matrix_rows(a);
    let n = matrix_cols(b);
    // MatMul promotes vectors to matrices, then drops the promoted axes.
    var y = ops_broadcast(batch_shape(a,a.rank),batch_shape(b,b.rank));
    let batches = product(y,0u,y.rank);
    if a.rank > 1u { y.dims[y.rank] = m; y.rank++; }
    if b.rank > 1u { y.dims[y.rank] = n; y.rank++; }
    if inputs() > 2u { math_broadcast(arg(2u),y); }
    let out = alloc(0u, y);
    if in_loop() { dispatch(out.len); }
    else { groups((n+63u)/64u, (m+63u)/64u, batches); }
}

fn conv_columns(y: Tensor) -> u32 {
    let pitch = u32(attr(5u));
    return (y.dims[2]+u32(attr(6u))+pitch-1u)/pitch;
}

fn prepare_conv() {
    let x = arg(0u);
    let w = arg(1u);
    let b = arg(2u);
    let count = u32(attr(0u));
    let pitch = u32(attr(5u));
    let filters = w.dims[0]/pitch;
#if NATIVE_64
    let width = (i64(x.dims[2])*i64(pitch)+i64(attr(7u)))/i64(attr(2u));
    if x.kind != F32 || w.kind != F32 || x.rank != 3u || w.rank != 3u ||
        x.dims[2] == 0u || w.dims[1] == 0u || w.dims[2] != u32(attr(1u)) ||
        i64(x.dims[1]) != i64(w.dims[1])*i64(count) || w.dims[0]%pitch != 0u ||
        filters == 0u || filters%count != 0u || width <= 0 ||
#else
    let span = i_add(i_mul(i_u(x.dims[2]), i_u(pitch)), i_s(attr(7u)));
    let width = i_div(span, i_s(attr(2u)));
    let channels = i_mul(i_u(w.dims[1]), i_u(count));
    if x.kind != F32 || w.kind != F32 || x.rank != 3u || w.rank != 3u ||
        x.dims[2] == 0u || w.dims[1] == 0u || w.dims[2] != u32(attr(1u)) ||
        !i_eq(i_u(x.dims[1]), channels) || w.dims[0]%pitch != 0u ||
        filters == 0u || filters%count != 0u || !i_lt(I_ZERO, width) ||
#endif
        (b.kind != 0u && (b.kind != F32 || b.rank != 1u || b.len != filters)) {
        fail(); return;
    }
    var y = x;
    y.dims[1] = filters;
    y.dims[2] = ops_dim(width);
    _ = alloc(0u,y);
    groups((conv_columns(y)+63u)/64u,(w.dims[0]/count+63u)/64u,x.dims[0]*count);
}

// A workgroup covers a 64 by 64 output tile. Each lane accumulates
// four columns on four rows and stages four inputs from each panel.
var<workgroup> panel_a: array<array<f32,65>,16>;
var<workgroup> panel_b: array<array<f32,64>,16>;
var<workgroup> depth: u32;

@compute @workgroup_size(256)
fn tiled(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    multiply(g,lane,false);
}

@compute @workgroup_size(256)
fn convolve(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    multiply(g,lane,true);
}

fn multiply(g: vec3u, lane: u32, conv: bool) {
    let a = arg(select(0u,1u,conv));
    let b = arg(select(1u,0u,conv));
    let bias = arg(2u);
    let y = dst(0u);
    var m: u32; var n: u32;
    var base_a: u32; var base_b: u32;
    if conv {
        let count = u32(attr(0u));
        m = a.dims[0]/count;
        n = conv_columns(y);
        base_a = (g.z%count)*m;
        base_b = g.z*a.dims[1]*b.dims[2];
        if lane == 0u { depth = a.dims[1]*a.dims[2]; }
    } else {
        m = matrix_rows(a);
        n = matrix_cols(b);
        let batches = batch_shape(y,max(a.rank,b.rank));
        base_a = ops_index(batch_shape(a,a.rank),batches,g.z)*m;
        base_b = ops_index(batch_shape(b,b.rank),batches,g.z)*a.dims[a.rank-1u];
        if lane == 0u { depth = a.dims[a.rank-1u]; }
    }
    let k = workgroupUniformLoad(&depth);
    let row = g.y*64u;
    let col = g.x*64u;
    let x = lane%16u;
    let r = lane/16u;
    var a0: vec4f; var a1: vec4f; var a2: vec4f; var a3: vec4f;
    for (var p = 0u; p < k; p += 16u) {
        for (var i = 0u; i < 4u; i++) {
            let ar = r+i*16u;
            let br = lane/64u+i*4u;
            let bc = lane%64u;
            var u = 0.0;
            var v = 0.0;
            if row+ar < m && p+x < k { u = read_f(a, (base_a+row+ar)*k+p+x); }
            if col+bc < n && p+br < k {
                if conv {
                    // Form the sliding window in shared memory only.
                    let taps = a.dims[2];
                    let at = (col+bc)*u32(attr(2u)) + ((p+br)%taps)*u32(attr(3u)) - u32(attr(4u));
                    if at < b.dims[2] { v = read_f(b,base_b+(p+br)/taps*b.dims[2]+at); }
                } else { v = read_f(b, (base_b+p+br)*n+col+bc); }
            }
            panel_a[x][ar] = u;
            panel_b[br][bc] = v;
        }
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) {
            let w = vec4f(panel_b[j][x], panel_b[j][x+16u], panel_b[j][x+32u], panel_b[j][x+48u]);
            a0 = fma(vec4f(panel_a[j][r]), w, a0);
            a1 = fma(vec4f(panel_a[j][r+16u]), w, a1);
            a2 = fma(vec4f(panel_a[j][r+32u]), w, a2);
            a3 = fma(vec4f(panel_a[j][r+48u]), w, a3);
        }
        workgroupBarrier();
    }
    let at = (g.z*m+row+r)*n+col+x;
    if row+r < m { store_row(y,bias,n,at,col+x,a0,conv); }
    if row+r+16u < m { store_row(y,bias,n,at+16u*n,col+x,a1,conv); }
    if row+r+32u < m { store_row(y,bias,n,at+32u*n,col+x,a2,conv); }
    if row+r+48u < m { store_row(y,bias,n,at+48u*n,col+x,a3,conv); }
}

fn store_row(y: Tensor, bias: Tensor, n: u32, at: u32, x: u32, values: vec4f, conv: bool) {
    for (var j = 0u; j < 4u; j++) {
        if x+j*16u < n {
            var value = values[j];
            if conv {
                let pitch = u32(attr(5u));
                let row = (at-x)/n;
                let col = (x+j*16u)*pitch + row%pitch - u32(attr(6u));
                if bias.kind != 0u { value += read_f(bias,row/pitch%y.dims[1]); }
                if col < y.dims[2] { put_f(y,row/pitch*y.dims[2]+col,value); }
                continue;
            }
            if bias.kind != 0u {
                var idx = x+j*16u;
                if bias.len != n || (bias.rank == 2u && bias.dims[0] != 1u) {
                    idx = ops_index(bias,y,at+j*16u);
                }
                value += read_f(bias,idx);
            }
            put_f(y, at+j*16u, value);
        }
    }
}

var<workgroup> partial_norm: array<f32,128>;

fn norm_fold(lane: u32, x: f32, maximum: bool) -> f32 {
    partial_norm[lane] = x;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride {
            let a = partial_norm[lane];
            let b = partial_norm[lane+stride];
            partial_norm[lane] = select(a+b, max(a,b), maximum);
        }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&partial_norm[0u]);
}

@compute @workgroup_size(128)
fn normalize(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let a = arg(0u);
    let y = dst(0u);
    let softmax = op_code() == OP_Softmax;
    let d = axis(attr(0u), a.rank);
    let width = a.dims[d];
    let inner = product(a, d+1u, a.rank);
    let row = g.y*65535u+g.x;
    let start = (row/inner)*width*inner+row%inner;
#if BROWSER
    // WebGPU disallows non-finite floating-point constant expressions.
    let bits = 0xff800000u;
    var total = select(0.0, bitcast<f32>(bits), softmax);
#else
    var total = select(0.0, bitcast<f32>(0xff800000u), softmax);
#endif
    let count = select(0u,width,row < a.len/width);
    for (var j = lane; j < count; j += 128u) {
        let v = read_f(a, start+j*inner);
        total = select(total+v, max(total,v), softmax);
    }
    let first = norm_fold(lane, total, softmax);
    let center = select(first/f32(width), first, softmax);
    total = 0.0;
    for (var j = lane; j < count; j += 128u) {
        let v = read_f(a, start+j*inner)-center;
        if softmax { total += exp(v); }
        else { total += v*v; }
    }
    let second = norm_fold(lane, total, false);
    let scale = arg(1u);
    let bias = arg(2u);
    let inv = inverseSqrt(second/f32(width)+bitcast<f32>(attr(5u)));
    for (var j = lane; j < count; j += 128u) {
        let i = start+j*inner;
        let v = read_f(a, i)-center;
        var z: f32;
        if softmax { z = exp(v)/second; }
        else {
            z = v*inv;
            if scale.kind != 0u { z *= read_f(scale, ops_index(scale,y,i)); }
            if bias.kind != 0u { z += read_f(bias, ops_index(bias,y,i)); }
        }
        put_f(y, i, z);
    }
}

fn reduce_axes(op: u32, rank: u32) -> u32 {
    if op == OP_ArgMax { return 1u << axis(attr(0u), rank); }
    let axes = arg(1u);
    let n = select(u32(attr(10u)), axes.len, axes.kind != 0u);
    if n == 0u {
        return select((1u << rank)-1u, 0u, (attr(7u)&32) != 0);
    }
    if n > rank { fail(); return 0u; }
    var mask = 0u;
    for (var i = 0u; i < n; i++) {
        var value = attr(11u+i);
#if NATIVE_64
        if axes.kind != 0u { value = i32(read_i(axes,i)); }
#else
        if axes.kind != 0u { value = i32(i_lo(read_i(axes,i))); }
#endif
        let bit = 1u << axis(value,rank);
        if (mask&bit) != 0u { fail(); }
        mask |= bit;
    }
    return mask;
}

fn prepare_math(op: u32) {
    let x = arg(0u);
    if outputs() != 1u { fail(); return; }
    switch op {
        case OP_MatMul, OP_Gemm: { prepare_matrix(op,x,arg(1u)); }
        case OP_LayerNormalization, OP_Softmax: {
            let d = axis(attr(0u), x.rank);
            let width = x.dims[d];
            if x.kind != F32 || width == 0u { fail(); return; }
            if op == OP_LayerNormalization && inputs() > 1u {
                if d+1u != x.rank { fail(); return; }
                for (var i = 1u; i < inputs(); i++) {
                    math_broadcast(arg(i),x);
                }
            }
            _ = alloc(0u,x);
            let rows = x.len/width;
            groups(min(rows,65535u),(rows+65534u)/65535u,1u);
        }
        case OP_BatchNormalization: {
            if x.kind != F32 || x.rank < 2u || inputs() != 5u { fail(); return; }
            for (var i = 1u; i < 5u; i++) {
                let v = arg(i);
                if v.kind != F32 || v.len != x.dims[1u] { fail(); return; }
            }
            dispatch(alloc(0u,x).len);
        }
        default: {
            if x.kind != I64 && x.kind != F32 && x.kind != F64 { fail(); return; }
            let mask = reduce_axes(op,x.rank);
            var y: Tensor;
            y.kind = select(x.kind,I64,op == OP_ArgMax);
            for (var i = 0u; i < x.rank; i++) {
                let reduce = (mask & (1u << i)) != 0u;
                if reduce && x.dims[i] == 0u && (op == OP_ArgMax || op == OP_ReduceMean) { fail(); return; }
                if !reduce || attr(1u) != 0 {
                    y.dims[y.rank] = select(x.dims[i],1u,reduce);
                    y.rank++;
                }
            }
            dispatch(alloc(0u,y).len);
        }
    }
}

// Deposit an output index and a reduction index into separate axes.
fn reduce_offset(x: Tensor, mask: u32, i: u32, j: u32) -> u32 {
    var p = i;
    var q = j;
    var offset = 0u;
    var step = 1u;
    for (var d = x.rank; d > 0u; d--) {
        let n = x.dims[d-1u];
        if (mask & (1u << (d-1u))) != 0u {
            offset += (q%n)*step;
            q /= n;
        } else {
            offset += (p%n)*step;
            p /= n;
        }
        step *= n;
    }
    return offset;
}

fn eval_math(op: u32, i: u32) {
    let a = arg(0u);
    let b = arg(1u);
    let y = dst(0u);
    if op == OP_BatchNormalization {
        let c = (i/product(a,2u,a.rank))%a.dims[1u];
        let inv = inverseSqrt(read_f(arg(4u),c)+bitcast<f32>(attr(5u)));
        let v = (read_f(a,i)-read_f(arg(3u),c))*inv;
        put_f(y,i,v*read_f(b,c)+read_f(arg(2u),c));
        return;
    }
    if op == OP_MatMul || op == OP_Gemm {
        // Loop bodies run in one workgroup, with one lane per dot product.
        let m = matrix_rows(a);
        let n = matrix_cols(b);
        let k = a.dims[a.rank-1u];
        let batch = i/(m*n);
        let batches = batch_shape(y,max(a.rank,b.rank));
        let row = ops_index(batch_shape(a,a.rank),batches,batch)*m+(i/n)%m;
        let offset = ops_index(batch_shape(b,b.rank),batches,batch)*k;
        var sum = 0.0;
        for (var j = 0u; j < k; j++) {
            sum = fma(read_f(a,row*k+j),read_f(b,(offset+j)*n+i%n),sum);
        }
        let bias = arg(2u);
        if bias.kind != 0u { sum += read_f(bias,ops_index(bias,y,i)); }
        put_f(y,i,sum);
        return;
    }
    let mask = reduce_axes(op,a.rank);
    let count = a.len/y.len;
    let end = 32u-countLeadingZeros(mask);
    let step = product(a,end,a.rank);
    let strided = mask != 0u && countTrailingZeros(mask)+countOneBits(mask) != end;
    let base = (i/step)*count*step+i%step;
    let last = (attr(7u)&4) != 0;
    var index = 0u;
#if NATIVE_64
    var integer = 0li;
    var real = f64(0);
    if op == OP_ReduceMin || op == OP_ReduceMax {
        let hi = 0x7fffffffffffffffli;
        let inf = f64(bitcast<f32>(0x7f800000u));
        integer = select(-hi-1li,hi,op == OP_ReduceMin);
        real = select(-inf,inf,op == OP_ReduceMin);
#else
    var integer = I_ZERO;
    var real: Double;
    if op == OP_ReduceMin || op == OP_ReduceMax {
        let minimum = op == OP_ReduceMin;
        integer = select(I_MIN, I_MAX, minimum);
        // Empty reductions retain their identity, negative or positive infinity.
        real = d_raw(i_pair(0u, select(0xfff00000u, 0x7ff00000u, minimum)));
#endif
    }
    for (var j = 0u; j < count; j++) {
        var p = base+j*step;
        if strided { p = reduce_offset(a,mask,i,j); }
        if a.kind == I64 {
            let v = read_i(a,p);
            switch op {
                case OP_ArgMax: {
#if NATIVE_64
                    if j == 0u || v > integer || (last && v == integer) { index = j; integer = v; }
                }
                case OP_ReduceMin: { integer = min(integer,v); }
                case OP_ReduceMax: { integer = max(integer,v); }
                case OP_ReduceL2: { integer += v*v; }
                default: { integer += v; }
            }
        } else {
            var v: f64;
            if a.kind == F64 { v = read_d(a,p); }
            else { v = f64(read_f(a,p)); }
            switch op {
                case OP_ArgMax: {
                    if j == 0u || v > real || (last && v == real) { index = j; real = v; }
                }
                case OP_ReduceMin: { real = min(real,v); }
                case OP_ReduceMax: { real = max(real,v); }
                case OP_ReduceL2: { real += v*v; }
                default: { real += v; }
#else
                    if j == 0u || i_lt(integer, v) || (last && i_eq(v, integer)) { index = j; integer = v; }
                }
                case OP_ReduceMin: { integer = i_min(integer, v); }
                case OP_ReduceMax: { integer = i_max(integer, v); }
                case OP_ReduceL2: { integer = i_add(integer, i_mul(v, v)); }
                default: { integer = i_add(integer, v); }
            }
        } else {
            var v: Double;
            if a.kind == F64 { v = read_d(a,p); }
            else { v = d_from_f(read_f(a,p)); }
            switch op {
                case OP_ArgMax: {
                    if j == 0u || d_lt(real, v) || (last && d_eq(v, real)) { index = j; real = v; }
                }
                case OP_ReduceMin: { real = d_min(real, v); }
                case OP_ReduceMax: { real = d_max(real, v); }
                case OP_ReduceL2: { real = d_add(real, d_mul(v, v)); }
                default: { real = d_add(real, v); }
#endif
            }
        }
    }
#if NATIVE_64
    if op == OP_ArgMax { put_i(y,i,i64(index)); }
    else if a.kind == I64 {
        if op == OP_ReduceMean { integer /= i64(count); }
        if op == OP_ReduceL2 {
            let root = i64(sqrt(f64(max(integer,0li))));
            integer = select(root,root-1li,root > 0li && root > integer/root);
#else
    if op == OP_ArgMax { put_i(y,i,i_u(index)); }
    else if a.kind == I64 {
        if op == OP_ReduceMean { integer = i_div(integer, i_u(count)); }
        if op == OP_ReduceL2 {
            let root = d_to_i(d_sqrt(d_from_i(i_max(integer, I_ZERO))));
            // Correct a rounded-up square root without overflowing the square.
            let high = i_lt(I_ZERO, root) && i_lt(i_div(integer, root), root);
            integer = select(root, i_sub(root, I_ONE), high);
#endif
        }
        put_i(y,i,integer);
    } else {
#if NATIVE_64
        if op == OP_ReduceMean { real /= f64(count); }
        if op == OP_ReduceL2 { real = sqrt(real); }
        if a.kind == F64 { put_d(y,i,real); }
        else { put_f(y,i,f32(real)); }
#else
        if op == OP_ReduceMean { real = d_div(real, d_from_u(count)); }
        if op == OP_ReduceL2 { real = d_sqrt(real); }
        if a.kind == F64 { put_d(y,i,real); }
        else { put_f(y,i,d_to_f(real)); }
#endif
    }
}
