// Shape-only operators share storage. Materialized operators dispatch once over
// the result, except Split which walks its input and routes each value once.
#if NATIVE_64
fn ops_dim(d: i64) -> u32 {
    if d < 0 || d > 2147483647 { fail(); return 0u; }
    return u32(d);
#else
fn ops_dim(d: Int) -> u32 {
    if i_hi(d) != 0u || i_lo(d) > 2147483647u { fail(); return 0u; }
    return i_lo(d);
#endif
}

fn ops_dims(dims: Tensor) -> Tensor {
    var t: Tensor;
    if dims.kind != I64 || dims.len > 8u { fail(); return t; }
    t.rank = dims.len;
    for (var j = 0u; j < dims.len; j++) { t.dims[j] = ops_dim(read_i(dims, j)); }
    return t;
}

fn ops_broadcast(a: Tensor, b: Tensor) -> Tensor {
    var t = a;
    t.rank = max(a.rank, b.rank);
    for (var j = 0u; j < t.rank; j++) {
        var x = 1u;
        var y = 1u;
        if j < a.rank { x = a.dims[a.rank-1u-j]; }
        if j < b.rank { y = b.dims[b.rank-1u-j]; }
        if x != 1u && y != 1u && x != y { fail(); }
        t.dims[t.rank-1u-j] = select(x, y, x == 1u);
    }
    return t;
}

fn ops_size(t: Tensor) -> u32 {
    var n = 1u;
    var empty = false;
    for (var j = 0u; j < t.rank; j++) {
        let w = t.dims[j];
        if w > 268435456u/n { fail(); return 0u; }
        n *= max(w, 1u);
        empty = empty || w == 0u;
    }
    return select(n, 0u, empty);
}

fn ops_view(op: u32, a: Tensor, b: Tensor) {
    var t = a;
    switch op {
        case OP_Flatten: {
            let k = attr(0u);
            var d = a.rank;
            if k != i32(a.rank) { d = axis(k, a.rank); }
            t.rank = 2u;
            t.dims[0] = product(a, 0u, d);
            t.dims[1] = product(a, d, a.rank);
        }
        case OP_Reshape: {
            if b.kind != I64 || b.len > 8u { fail(); return; }
            var infer = 8u;
            t.rank = b.len;
            for (var j = 0u; j < t.rank; j++) {
                let w = read_i(b, j);
#if NATIVE_64
                if w == -1 {
#else
                if i_eq(w, i_s(-1)) {
#endif
                    if infer != 8u { fail(); return; }
                    infer = j;
                    t.dims[j] = 1u;
#if NATIVE_64
                } else if w == 0 && (attr(7u) & 16) == 0 {
#else
                } else if i_eq(w, I_ZERO) && (attr(7u) & 16) == 0 {
#endif
                    if j >= a.rank { fail(); return; }
                } else { t.dims[j] = ops_dim(w); }
            }
            if infer != 8u {
                let n = ops_size(t);
                if n == 0u { fail(); return; }
                t.dims[infer] = a.len / n;
            }
        }
        case OP_Unsqueeze, OP_Squeeze: {
            let add = op == OP_Unsqueeze;
            let rank = a.rank + select(0u, b.len, add);
            if rank > 8u || b.len > rank || ((add || b.kind != 0u) && b.kind != I64) { fail(); return; }
            var mask = 0u;
            for (var j = 0u; j < b.len; j++) {
#if NATIVE_64
                let d = axis(i32(read_i(b, j)), rank);
#else
                let d = axis(i32(i_lo(read_i(b, j))), rank);
#endif
                if (mask & (1u << d)) != 0u || (!add && a.dims[d] != 1u) { fail(); return; }
                mask |= 1u << d;
            }
            t.rank = 0u;
            var src = 0u;
            for (var j = 0u; j < rank; j++) {
                let marked = (mask & (1u << j)) != 0u;
                if !add && (marked || (b.kind == 0u && a.dims[j] == 1u)) { src++; continue; }
                if add && marked { t.dims[j] = 1u; }
                else { t.dims[t.rank] = a.dims[src]; src++; }
                t.rank++;
            }
        }
        default: {}
    }
    if ops_size(t) != a.len { fail(); return; }
    view(0u, t);
}

fn ops_perm(rank: u32, j: u32) -> u32 {
    return select(u32(attr(11u+j)), rank-1u-j, attr(10u) == 0);
}

#if NATIVE_64
fn ops_bound(x: i64, n: i64) -> i64 {
    return select(x, x+n, x < 0);
}

#else
fn ops_bound(x: Int, n: Int) -> Int {
    return select(x, i_add(x, n), i_lt(x, I_ZERO));
}

fn ops_clamp(x: Int, lo: Int, hi: Int) -> Int {
    return i_min(i_max(x, lo), hi);
}

#endif
// Intervals are (first, stride, count). Clamp the ONNX int64 sentinels
// before narrowing to an offset in the storage buffer.
fn ops_interval(n: u32, j: u32) -> vec3<i32> {
    if n == 0u { return vec3(0); }
#if NATIVE_64
    let w = i64(n);
    let steps = arg(4u);
    var s = i64(1);
    if steps.kind != 0u { s = clamp(read_i(steps, j), -w, w); }
    if s == 0 { fail(); return vec3(0); }
    let neg = i64(i32(s < 0));
    let lo = clamp(ops_bound(read_i(arg(1u), j), w), i64(0), w-neg);
    let hi = clamp(ops_bound(read_i(arg(2u), j), w), -neg, w);
    let delta = max(i64(0), select(hi-lo, lo-hi, s < 0));
    return vec3(i32(lo), i32(s), i32((delta+abs(s)-1)/abs(s)));
#else
    let w = i_u(n);
    let steps = arg(4u);
    var s = I_ONE;
    if steps.kind != 0u { s = ops_clamp(read_i(steps, j), i_neg(w), w); }
    if i_eq(s, I_ZERO) { fail(); return vec3(0); }
    let reverse = i_lt(s, I_ZERO);
    let neg = i_u(u32(reverse));
    let lo = ops_clamp(ops_bound(read_i(arg(1u), j), w), I_ZERO, i_sub(w, neg));
    let hi = ops_clamp(ops_bound(read_i(arg(2u), j), w), i_neg(neg), w);
    // Both the distance and stride now fit in the dimension.
    let delta = i_lo(i_max(I_ZERO, select(i_sub(hi, lo), i_sub(lo, hi), reverse)));
    let stride = i_lo(i_abs(s));
    return vec3(i32(i_lo(lo)), i32(i_lo(s)), i32((delta+stride-1u)/stride));
#endif
}

fn ops_axis(rank: u32, j: u32) -> u32 {
    let axes = arg(3u);
    if axes.kind == 0u { return j; }
#if NATIVE_64
    return axis(i32(read_i(axes, j)), rank);
#else
    return axis(i32(i_lo(read_i(axes, j))), rank);
#endif
}

fn ops_range(a: Tensor, b: Tensor, c: Tensor) -> u32 {
    if a.kind == BOOL || a.len != 1u || b.len != 1u || c.len != 1u || a.kind != b.kind || a.kind != c.kind {
        fail(); return 0u;
    }
    if a.kind == I64 {
        let start = read_i(a, 0u);
        let end = read_i(b, 0u);
        let step = read_i(c, 0u);
#if NATIVE_64
        if step == 0 { fail(); return 0u; }
        if select(start >= end, start <= end, step < 0) { return 0u; }
        let delta = u64(select(end-start, start-end, step < 0));
        return ops_dim(i64((delta-1)/u64(abs(step))+1));
#else
        if i_eq(step, I_ZERO) { fail(); return 0u; }
        let reverse = i_lt(step, I_ZERO);
        if !select(i_lt(start, end), i_lt(end, start), reverse) { return 0u; }
        // The distance between signed endpoints can span the full unsigned range.
        let delta = select(i_sub(end, start), i_sub(start, end), reverse);
        return ops_dim(i_add(u_div(i_sub(delta, I_ONE), i_abs(step)), I_ONE));
#endif
    }
    if a.kind == F32 {
        let step = read_f(c, 0u);
        if step == 0.0 { fail(); return 0u; }
        return u32(max(0.0, ceil((read_f(b, 0u)-read_f(a, 0u))/step)));
    }
    let step = read_d(c, 0u);
#if NATIVE_64
    if step == 0.0 { fail(); return 0u; }
    return u32(max(0.0, ceil((read_d(b, 0u)-read_d(a, 0u))/step)));
#else
    let zero = d_from_u(0u);
    if d_eq(step, zero) { fail(); return 0u; }
    let count = d_ceil(d_div(d_sub(read_d(b, 0u), read_d(a, 0u)), step));
    return i_lo(d_to_i(d_min(d_max(zero, count), d_from_u(0xffffffffu))));
#endif
}

fn prepare_ops(op: u32) {
    let a = arg(0u);
    let b = arg(1u);
    let c = arg(2u);
    var t = a;
    switch op {
        case OP_Identity, OP_Flatten, OP_Unsqueeze, OP_Squeeze, OP_Reshape: {
            ops_view(op, a, b);
            return;
        }
        case OP_Shape: {
#if NATIVE_64
            let n = i64(a.rank);
            let start = clamp(ops_bound(i64(attr(8u)), n), i64(0), n);
            let end = clamp(ops_bound(i64(attr(9u)), n), start, n);
            t.rank = 1u;
            t.kind = I64;
            t.dims[0] = u32(end-start);
            t = alloc(0u, t);
            for (var j = 0u; j < t.len; j++) { put_i(t, j, i64(a.dims[u32(start)+j])); }
#else
            let n = i_u(a.rank);
            let start = ops_clamp(ops_bound(i_s(attr(8u)), n), I_ZERO, n);
            let end = ops_clamp(ops_bound(i_s(attr(9u)), n), start, n);
            t.rank = 1u;
            t.kind = I64;
            t.dims[0] = i_lo(end)-i_lo(start);
            t = alloc(0u, t);
            for (var j = 0u; j < t.len; j++) { put_i(t, j, i_u(a.dims[i_lo(start)+j])); }
#endif
            return;
        }
        case OP_ConstantOfShape: {
            t = ops_dims(a);
            t.kind = select(b.kind, F32, b.kind == 0u);
            if b.kind != 0u && b.len != 1u { fail(); return; }
        }
        case OP_Range: {
            t.rank = 1u;
            t.dims[0] = ops_range(a, b, c);
        }
        case OP_Cast: {
            t.kind = u32(attr(2u));
            if t.kind == a.kind { view(0u, a); return; }
            if t.kind != F32 && t.kind != I64 && t.kind != BOOL && t.kind != F64 { fail(); return; }
        }
        case OP_Concat: {
            let d = axis(attr(0u), a.rank);
            for (var j = 1u; j < inputs(); j++) {
                let p = arg(j);
                if p.rank != a.rank || p.kind != a.kind { fail(); return; }
                for (var k = 0u; k < a.rank; k++) {
                    if k != d && a.dims[k] != p.dims[k] { fail(); return; }
                }
                t.dims[d] += p.dims[d];
            }
        }
        case OP_Split: {
            let d = axis(attr(0u), a.rank);
            let count = outputs();
            if b.kind != 0u && (b.len != count || b.kind != I64) { fail(); return; }
            let n = (a.dims[d]+count-1u)/count;
            var left = a.dims[d];
            for (var j = 0u; j < count; j++) {
                var width = select(n, left, j+1u == count);
                if b.kind != 0u { width = ops_dim(read_i(b, j)); }
                if width > left { fail(); return; }
                t.dims[d] = width;
                _ = alloc(j, t);
                left -= width;
            }
            if left != 0u { fail(); return; }
            dispatch(a.len);
            return;
        }
        case OP_Gather: {
            let d = axis(attr(0u), a.rank);
            t.rank = a.rank-1u+b.rank;
            if t.rank > 8u || b.kind != I64 { fail(); return; }
            for (var k = d; k < t.rank; k++) {
                if k < d+b.rank { t.dims[k] = b.dims[k-d]; }
                else { t.dims[k] = a.dims[k+1u-b.rank]; }
            }
        }
        case OP_GatherElements: {
            let d = axis(attr(0u), a.rank);
            if a.rank != b.rank || b.kind != I64 { fail(); return; }
            for (var k = 0u; k < t.rank; k++) {
                if k != d && b.dims[k] > a.dims[k] { fail(); return; }
            }
            t.dims = b.dims;
        }
        case OP_Transpose: {
            // Bit 10 distinguishes an explicit empty permutation from omitted axes.
            let has_perm = attr(10u) != 0 || (attr(7u) & 1024) != 0;
            if has_perm && attr(10u) != i32(a.rank) { fail(); return; }
            var mask = 0u;
            for (var j = 0u; j < a.rank; j++) {
                let d = ops_perm(a.rank, j);
                if d >= a.rank || (mask & (1u << d)) != 0u { fail(); return; }
                mask |= 1u << d;
                t.dims[j] = a.dims[d];
            }
        }
        case OP_Slice, OP_Pad: {
            let pad = op == OP_Pad;
            let n = select(b.len, b.len/2u, pad);
            let axes = arg(3u);
            let steps = arg(4u);
            if pad && (attr(7u) & 512) != 0 && a.len == 0u { fail(); return; }
            if n > a.rank || b.kind != I64 || (axes.kind != 0u && (axes.len != n || axes.kind != I64)) ||
               (pad && (b.len != n*2u || (axes.kind == 0u && n != a.rank) ||
                        (c.kind != 0u && (c.kind != a.kind || c.len != 1u)))) ||
               (!pad && (c.kind != I64 || c.len != n || (steps.kind != 0u && (steps.len != n || steps.kind != I64)))) { fail(); return; }
            var mask = 0u;
            for (var j = 0u; j < n; j++) {
                let d = ops_axis(a.rank, j);
                if (mask & (1u << d)) != 0u { fail(); return; }
                mask |= 1u << d;
#if NATIVE_64
                if pad { t.dims[d] = ops_dim(i64(a.dims[d])+read_i(b, j)+read_i(b, n+j)); }
#else
                if pad { t.dims[d] = ops_dim(i_add(i_add(i_u(a.dims[d]), read_i(b, j)), read_i(b, n+j))); }
#endif
                else { t.dims[d] = u32(ops_interval(a.dims[d], j).z); }
            }
        }
        case OP_Tile: {
            if b.kind != I64 || b.len != a.rank { fail(); return; }
            for (var j = 0u; j < a.rank; j++) {
#if NATIVE_64
                t.dims[j] = ops_dim(i64(a.dims[j])*i64(ops_dim(read_i(b, j))));
#else
                t.dims[j] = ops_dim(i_mul(i_u(a.dims[j]), i_u(ops_dim(read_i(b, j)))));
#endif
            }
        }
        case OP_Expand: { t = ops_broadcast(a, ops_dims(b)); }
        case OP_Snake: {
            if a.kind != F32 || b.kind != F32 || c.kind != F32 { fail(); return; }
            t = ops_broadcast(ops_broadcast(a,b),c);
        }
        case OP_Where: {
            if a.kind != BOOL || b.kind != c.kind { fail(); return; }
            t = ops_broadcast(ops_broadcast(b, c), a);
        }
        case OP_Trilu: { if a.rank < 2u || (b.kind != 0u && (b.len != 1u || b.kind != I64)) { fail(); return; } }
        case OP_Clip: {
            if (a.kind != I64 && a.kind != F32) ||
               (b.kind != 0u && (b.kind != a.kind || b.len != 1u)) ||
               (c.kind != 0u && (c.kind != a.kind || c.len != 1u)) { fail(); return; }
        }
        case OP_Not: { if a.kind != BOOL { fail(); return; } }
        case OP_Relu, OP_LeakyRelu, OP_Sigmoid, OP_Cos, OP_Sin, OP_Erf, OP_Neg, OP_Floor,
             OP_Tanh, OP_Exp, OP_Atan, OP_Sqrt, OP_Round: {
            if a.kind != F32 && !(op == OP_Floor && a.kind == F64) { fail(); return; }
        }
        default: {
            if inputs() != 2u || a.kind != b.kind { fail(); return; }
            t = ops_broadcast(a, b);
            switch op {
                case OP_And, OP_Or: { if a.kind != BOOL { fail(); } }
                case OP_Equal: { t.kind = BOOL; }
                case OP_Greater, OP_Less, OP_GreaterOrEqual, OP_LessOrEqual: {
                    if a.kind == BOOL { fail(); }
                    t.kind = BOOL;
                }
                case OP_Mod: { if a.kind != I64 { fail(); } }
                case OP_Pow: { if a.kind != F32 { fail(); } }
                default: { if a.kind == BOOL { fail(); } }
            }
        }
    }
    dispatch(alloc(0u, t).len);
}

fn prepare_resize() {
    let x = arg(0u);
    let scales = arg(2u);
    let sizes = arg(3u);
    let d = max(1u,x.rank)-1u;
    let width = x.dims[d];
    if x.kind != F32 || x.rank == 0u || width == 0u { fail(); return; }
    var y = x;
    if sizes.kind != 0u {
        if scales.len != 0u || sizes.kind != I64 || sizes.rank != 1u || sizes.len != x.rank { fail(); return; }
        for (var i = 0u; i < d; i++) {
#if NATIVE_64
            if read_i(sizes,i) != i64(x.dims[i]) { fail(); return; }
#else
            if !i_eq(read_i(sizes,i), i_u(x.dims[i])) { fail(); return; }
#endif
        }
        y.dims[d] = ops_dim(read_i(sizes,d));
    } else {
        if scales.kind != F32 || scales.rank != 1u || scales.len != x.rank { fail(); return; }
        for (var i = 0u; i < d; i++) {
            if read_f(scales,i) != 1.0 { fail(); return; }
        }
        y.dims[d] = u32(f32(width)*read_f(scales,d));
    }
    if y.dims[d] == 0u { fail(); return; }
    dispatch(alloc(0u,y).len);
}

@compute @workgroup_size(128)
fn resize(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x+id.y*65535u*128u;
    if i >= state.tasks { return; }
    let x = arg(0u);
    let y = dst(0u);
    let d = x.rank-1u;
    let width = x.dims[d];
    let len = y.dims[d];
    let offset = (i/len)*width;
    let j = f32(i%len);
    let mode = attr(0u);
#if NATIVE_64
    var scale = f32(f64(len)/f64(width));
    if arg(2u).len != 0u { scale = read_f(arg(2u),d); }
    if mode == 0 {
        let k = min(width-1u,u32(f32(f64(j)/f64(scale))));
#else
    var scale = d_to_f(d_div(d_from_u(len), d_from_u(width)));
    if arg(2u).len != 0u { scale = read_f(arg(2u),d); }
    if mode == 0 {
        let k = min(width-1u, u32(d_to_f(d_div(d_from_f(j), d_from_f(scale)))));
#endif
        copy_elem(y,i,x,offset+k);
        return;
    }
#if NATIVE_64
    var pos = f32(f64(j+0.5)/f64(scale))-0.5;
    if mode == 2 && len == 1u { pos = 0.0; }
    if mode == 3 { pos = f32(f64(j*f32(width-1u))/f64(max(1u,len-1u))); }
#else
    var pos = d_to_f(d_div(d_from_f(j+0.5), d_from_f(scale)))-0.5;
    if mode == 2 && len == 1u { pos = 0.0; }
    if mode == 3 { pos = d_to_f(d_div(d_from_f(j*f32(width-1u)), d_from_u(max(1u,len-1u)))); }
#endif
    pos = clamp(pos,0.0,f32(width-1u));
    let k = min(width-1u,u32(pos));
    let frac = pos-f32(k);
    put_f(y,i,(1.0-frac)*read_f(x,offset+k)+frac*read_f(x,offset+min(k+1u,width-1u)));
}

fn ops_index(a: Tensor, t: Tensor, i: u32) -> u32 {
    if a.len == t.len { return i; }
    if a.len == 1u { return 0u; }
    var src = 0u;
    var rem = i;
    var stride = 1u;
    for (var k = 0u; k < a.rank; k++) {
        let w = a.dims[a.rank-1u-k];
        let n = t.dims[t.rank-1u-k];
        if w != 1u { src += (rem % n)*stride; }
        stride *= w;
        rem /= n;
    }
    return src;
}

fn ops_fill(t: Tensor, i: u32, scalar: Tensor) {
    if scalar.kind != 0u { copy_elem(t, i, scalar, 0u); }
    else if t.kind == F32 { put_f(t, i, 0.0); }
#if NATIVE_64
    else if t.kind == F64 { put_d(t, i, 0.0); }
    else { put_i(t, i, 0); }
#else
    else if t.kind == F64 { put_d(t, i, d_from_u(0u)); }
    else { put_i(t, i, I_ZERO); }
#endif
}

// Concat and Split have the same addressing, with the copy direction reversed.
fn ops_join(split: bool, a: Tensor, t: Tensor, i: u32) {
    var whole = t;
    if split { whole = a; }
    let d = axis(attr(0u), whole.rank);
    let stride = product(whole, d+1u, whole.rank);
    let width = whole.dims[d]*stride;
    var col = i % width;
    for (var k = 0u; k < select(inputs(), outputs(), split); k++) {
        var part: Tensor;
        if split { part = dst(k); } else { part = arg(k); }
        let n = part.dims[d]*stride;
        if col < n {
            let j = (i/width)*n + col;
            if split { copy_elem(part, j, whole, i); }
            else { copy_elem(whole, i, part, j); }
            return;
        }
        col -= n;
    }
}

fn ops_gather(elements: bool, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    let d = axis(attr(0u), a.rank);
    let inner = product(a, d+1u, a.rank);
    let n = a.dims[d];
    var k = i;
    if !elements { k = (i/inner) % b.len; }
#if NATIVE_64
    let index = ops_bound(read_i(b, k), i64(n));
    if index < 0 || index >= i64(n) { fail(); return; }
    var j = u32(index)*inner;
#else
    let index = ops_bound(read_i(b, k), i_u(n));
    if !u_lt(index, i_u(n)) { fail(); return; }
    var j = i_lo(index)*inner;
#endif
    if elements {
        var rem = i;
        var stride = 1u;
        for (var axis_id = a.rank; axis_id > 0u; axis_id--) {
            let v = axis_id-1u;
            if v != d { j += rem % b.dims[v] * stride; }
            rem /= b.dims[v];
            stride *= a.dims[v];
        }
    } else {
        j += (i/inner/b.len)*n*inner + i % inner;
    }
    copy_elem(t, i, a, j);
}

fn ops_slice(pad: bool, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    var j = i;
    var shape = t;
    let n = select(b.len, b.len/2u, pad);
    for (var k = 0u; k < n; k++) {
        let d = ops_axis(a.rank, k);
        let stride = product(shape, d+1u, a.rank);
        let col = j/stride % shape.dims[d];
        var src: u32;
        if pad {
#if NATIVE_64
            let x = i64(col) - read_i(b, k);
            if x >= 0 && x < i64(a.dims[d]) { src = u32(x); }
            else if (attr(7u) & 512) != 0 {
                let period = max(1u, 2u*(a.dims[d]-1u));
                let pos = u32(abs(x % i64(period)));
#else
            let x = i_sub(i_u(col), read_i(b, k));
            if u_lt(x, i_u(a.dims[d])) { src = i_lo(x); }
            else if (attr(7u) & 512) != 0 {
                let period = max(1u, 2u*(a.dims[d]-1u));
                let pos = i_lo(i_abs(i_rem(x, i_u(period))));
#endif
                src = min(pos, period-pos);
            } else { ops_fill(t, i, arg(2u)); return; }
        } else {
            let bounds = ops_interval(a.dims[d], k);
            src = u32(bounds.x+i32(col)*bounds.y);
        }
        j = ((j/stride/shape.dims[d])*a.dims[d] + src)*stride + j % stride;
        shape.dims[d] = a.dims[d];
    }
    copy_elem(t, i, a, j);
}

fn ops_cast(a: Tensor, t: Tensor, i: u32) {
    if a.kind == I64 || a.kind == BOOL {
        let v = read_i(a, i);
        switch t.kind {
#if NATIVE_64
            case F32: { put_f(t, i, f32(v)); }
            case F64: { put_d(t, i, f64(v)); }
            case BOOL: { put_i(t, i, i64(i32(v != 0))); }
#else
            case F32: { put_f(t, i, i_float(v)); }
            case F64: { put_d(t, i, d_from_i(v)); }
            case BOOL: { put_i(t, i, i_u(u32(!i_eq(v, I_ZERO)))); }
#endif
            default: { put_i(t, i, v); }
        }
        return;
    }
#if NATIVE_64
    var v: f64;
    if a.kind == F32 { v = f64(read_f(a, i)); }
    else { v = read_d(a, i); }
    switch t.kind {
        case F32: { put_f(t, i, f32(v)); }
        case F64: { put_d(t, i, v); }
        case BOOL: { put_i(t, i, i64(i32(v != 0.0))); }
        default: { put_i(t, i, i64(v)); }
#else
    var v: Double;
    if a.kind == F32 { v = d_from_f(read_f(a, i)); }
    else { v = read_d(a, i); }
    switch t.kind {
        case F32: { put_f(t, i, d_to_f(v)); }
        case F64: { put_d(t, i, v); }
        case BOOL: { put_i(t, i, i_u(u32(!d_eq(v, d_from_u(0u))))); }
        default: { put_i(t, i, d_to_i(v)); }
#endif
    }
}

fn ops_unary(op: u32, x: f32) -> f32 {
#if PORTABLE
    // Below 2^-12 tanh rounds to x. Both Metal and WARP can otherwise
    // round a nonzero mask to zero through cancellation.
    if op == OP_Tanh && abs(x) < 0.000244140625 { return x; }
#endif
    switch op {
        case OP_Neg: { return -x; }
        case OP_Floor: { return floor(x); }
        case OP_Cos: { return cos(x); }
        case OP_Sin: { return sin(x); }
#if SOFTWARE
        case OP_Atan: { return software_atan(x); }
#else
        case OP_Atan: { return atan(x); }
#endif
        case OP_Exp: { return exp(x); }
        case OP_Sqrt: { return sqrt(x); }
#if SOFTWARE
        case OP_Tanh: {
            let e = exp(-2.0*abs(x));
            return sign(x)*((1.0-e)/(1.0+e));
        }
#else
        case OP_Tanh: { return tanh(x); }
#endif
        case OP_Round: { return round(x); }
        case OP_Relu: { return max(x, 0.0); }
        case OP_LeakyRelu: { return select(x, x*bitcast<f32>(attr(6u)), x < 0.0); }
        case OP_Sigmoid: { return 1.0/(1.0+exp(-x)); }
        default: {
            let t = 1.0/(1.0+0.3275911*abs(x));
            let p = (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;
            return sign(x)*(1.0-p*exp(-x*x));
        }
    }
}

#if NATIVE_64
fn ops_compare(op: u32, lt: bool, eq: bool, gt: bool) -> i64 {
    switch op {
        case OP_Greater: { return i64(i32(gt)); }
        case OP_Less: { return i64(i32(lt)); }
        case OP_Equal: { return i64(i32(eq)); }
        case OP_GreaterOrEqual: { return i64(i32(gt || eq)); }
        case OP_LessOrEqual: { return i64(i32(lt || eq)); }
        default: { fail(); return 0; }
#else
fn ops_compare(op: u32, lt: bool, eq: bool, gt: bool) -> Int {
    switch op {
        case OP_Greater: { return i_u(u32(gt)); }
        case OP_Less: { return i_u(u32(lt)); }
        case OP_Equal: { return i_u(u32(eq)); }
        case OP_GreaterOrEqual: { return i_u(u32(gt || eq)); }
        case OP_LessOrEqual: { return i_u(u32(lt || eq)); }
        default: { fail(); return I_ZERO; }
#endif
    }
}

fn ops_binary(op: u32, a: Tensor, b: Tensor, t: Tensor, i: u32) {
    let j = ops_index(a, t, i);
    let k = ops_index(b, t, i);
    if a.kind == F32 {
        let x = read_f(a, j);
        let y = read_f(b, k);
        var v: f32;
        switch op {
            case OP_Add: { v = x+y; }
            case OP_Sub: { v = x-y; }
            case OP_Mul: { v = x*y; }
            // Rounding a reciprocal before multiplication can move a value across a Floor boundary.
#if NATIVE_64
            case OP_Div: { v = f32(f64(x)/f64(y)); }
#else
            case OP_Div: { v = d_to_f(d_div(d_from_f(x), d_from_f(y))); }
#endif
            case OP_Min: { v = min(x,y); }
            case OP_Max: { v = max(x,y); }
            case OP_Pow: {
                if y == 2.0 { v = x*x; }
                else if x < 0.0 && floor(y) == y { v = select(-1.0,1.0,y%2.0 == 0.0)*pow(-x,y); }
                else { v = pow(x,y); }
            }
            default: { put_i(t, i, ops_compare(op, (x < y), x == y, (x > y))); return; }
        }
        put_f(t, i, v);
    } else if a.kind == F64 {
        let x = read_d(a, j);
        let y = read_d(b, k);
#if NATIVE_64
        var v: f64;
        switch op {
            case OP_Add: { v = x+y; }
            case OP_Sub: { v = x-y; }
            case OP_Mul: { v = x*y; }
            case OP_Div: { v = x/y; }
            case OP_Min: { v = min(x,y); }
            case OP_Max: { v = max(x,y); }
            default: { put_i(t, i, ops_compare(op, (x < y), x == y, (x > y))); return; }
#else
        var v: Double;
        switch op {
            case OP_Add: { v = d_add(x, y); }
            case OP_Sub: { v = d_sub(x, y); }
            case OP_Mul: { v = d_mul(x, y); }
            case OP_Div: { v = d_div(x, y); }
            case OP_Min: { v = d_min(x, y); }
            case OP_Max: { v = d_max(x, y); }
            default: { put_i(t, i, ops_compare(op, d_lt(x, y), d_eq(x, y), d_lt(y, x))); return; }
#endif
        }
        put_d(t, i, v);
    } else {
        let x = read_i(a, j);
        let y = read_i(b, k);
#if NATIVE_64
        var v: i64;
        switch op {
            case OP_Add: { v = x+y; }
            case OP_Sub: { v = x-y; }
            case OP_Mul: { v = x*y; }
            case OP_Div, OP_Mod: {
                if y == 0 { fail(); return; }
                if op == OP_Div { v = x/y; }
                else {
                    v = x%y;
                    if (attr(7u) & 64) == 0 && v != 0 && (v < 0) != (y < 0) { v += y; }
                }
            }
            case OP_Min: { v = min(x,y); }
            case OP_Max: { v = max(x,y); }
            case OP_And: { v = x & y; }
            case OP_Or: { v = x | y; }
            default: { v = ops_compare(op, (x < y), x == y, (x > y)); }
#else
        var v: Int;
        switch op {
            case OP_Add: { v = i_add(x, y); }
            case OP_Sub: { v = i_sub(x, y); }
            case OP_Mul: { v = i_mul(x, y); }
            case OP_Div, OP_Mod: {
                if i_eq(y, I_ZERO) { fail(); return; }
                if op == OP_Div { v = i_div(x, y); }
                else {
                    v = i_rem(x, y);
                    if (attr(7u) & 64) == 0 && !i_eq(v, I_ZERO) && i_lt(v, I_ZERO) != i_lt(y, I_ZERO) {
                        v = i_add(v, y);
                    }
                }
            }
            case OP_Min: { v = i_min(x, y); }
            case OP_Max: { v = i_max(x, y); }
            case OP_And: { v = x & y; }
            case OP_Or: { v = x | y; }
            default: { v = ops_compare(op, i_lt(x, y), i_eq(x, y), i_lt(y, x)); }
#endif
        }
        put_i(t, i, v);
    }
}

fn eval_ops(op: u32, i: u32) {
    let a = arg(0u);
    let b = arg(1u);
    let t = dst(0u);
    switch op {
        case OP_Cast: { ops_cast(a, t, i); }
        case OP_ConstantOfShape: { ops_fill(t, i, b); }
        case OP_Expand: { copy_elem(t, i, a, ops_index(a, t, i)); }
        case OP_Snake: {
            let c = arg(2u);
            let x = read_f(a,ops_index(a,t,i));
            var phase = x*read_f(b,ops_index(b,t,i));
            // Some devices reduce large angles in FP32. Keep the low
            // bits of the phase before evaluating the periodic square.
            if abs(phase) > 3.0 && abs(phase) < 268435456.0 {
#if NATIVE_64
                let pi = f64(3.141592653589793);
                let a64 = f64(phase);
                phase = f32(a64 - round(a64/pi)*pi);
#else
                let pi = d_pi();
                let a64 = d_from_f(phase);
                phase = d_to_f(d_sub(a64, d_mul(d_round(d_div(a64, pi)), pi)));
#endif
            }
#if SOFTWARE
            let s = software_sin(phase);
#else
            let s = sin(phase);
#endif
            put_f(t,i,x+read_f(c,ops_index(c,t,i))*(s*s));
        }
        case OP_Concat, OP_Split: { ops_join(op == OP_Split, a, t, i); }
        case OP_Gather, OP_GatherElements: { ops_gather(op == OP_GatherElements, a, b, t, i); }
        case OP_Slice, OP_Pad: { ops_slice(op == OP_Pad, a, b, t, i); }
        case OP_Transpose, OP_Tile: {
            var j = 0u;
            var rem = i;
            for (var k = a.rank; k > 0u; k--) {
                let d = k-1u;
                var src = d;
                if op == OP_Transpose { src = ops_perm(a.rank, d); }
                j += (rem % t.dims[d] % a.dims[src])*product(a, src+1u, a.rank);
                rem /= t.dims[d];
            }
            copy_elem(t, i, a, j);
        }
        case OP_Range: {
            let c = arg(2u);
            switch a.kind {
#if NATIVE_64
                case I64: { put_i(t, i, read_i(a, 0u)+i64(i)*read_i(c, 0u)); }
                case F32: { put_f(t, i, read_f(a, 0u)+f32(i)*read_f(c, 0u)); }
                default: { put_d(t, i, read_d(a, 0u)+f64(i)*read_d(c, 0u)); }
#else
                case I64: { put_i(t, i, i_add(read_i(a, 0u), i_mul(i_u(i), read_i(c, 0u)))); }
                case F32: { put_f(t, i, read_f(a, 0u)+f32(i)*read_f(c, 0u)); }
                default: { put_d(t, i, d_add(read_d(a, 0u), d_mul(d_from_u(i), read_d(c, 0u)))); }
#endif
            }
        }
        case OP_Trilu: {
            let w = a.dims[a.rank-1u];
            let h = a.dims[a.rank-2u];
#if NATIVE_64
            let delta = i64(i%w)-i64(i/w%h);
            var offset = i64(0);
            if b.kind != 0u { offset = read_i(b, 0u); }
            if select(delta <= offset, delta >= offset, (attr(7u)&8) != 0) { copy_elem(t, i, a, i); }
#else
            let delta = i_sub(i_u(i%w), i_u(i/w%h));
            var offset = I_ZERO;
            if b.kind != 0u { offset = read_i(b, 0u); }
            if select(!i_lt(offset, delta), !i_lt(delta, offset), (attr(7u)&8) != 0) { copy_elem(t, i, a, i); }
#endif
            else { ops_fill(t, i, Tensor()); }
        }
        case OP_Where: {
            var src = b;
#if NATIVE_64
            if read_i(a, ops_index(a, t, i)) == 0 { src = arg(2u); }
#else
            if i_eq(read_i(a, ops_index(a, t, i)), I_ZERO) { src = arg(2u); }
#endif
            copy_elem(t, i, src, ops_index(src, t, i));
        }
        case OP_Clip: {
            let c = arg(2u);
            if a.kind == F32 {
                var x = read_f(a, i);
                if b.kind != 0u { x = max(x, read_f(b, 0u)); }
                if c.kind != 0u { x = min(x, read_f(c, 0u)); }
                put_f(t, i, x);
            } else {
                var x = read_i(a, i);
#if NATIVE_64
                if b.kind != 0u { x = max(x, read_i(b, 0u)); }
                if c.kind != 0u { x = min(x, read_i(c, 0u)); }
#else
                if b.kind != 0u { x = i_max(x, read_i(b, 0u)); }
                if c.kind != 0u { x = i_min(x, read_i(c, 0u)); }
#endif
                put_i(t, i, x);
            }
        }
#if NATIVE_64
        case OP_Not: { put_i(t, i, 1-read_i(a, i)); }
        case OP_Relu, OP_LeakyRelu, OP_Sigmoid, OP_Cos, OP_Sin, OP_Erf, OP_Neg, OP_Floor,
             OP_Tanh, OP_Exp, OP_Atan, OP_Sqrt, OP_Round: {
            if a.kind == F64 { put_d(t, i, floor(read_d(a, i))); }
#else
        case OP_Not: { put_i(t, i, i_sub(I_ONE, read_i(a, i))); }
        case OP_Relu, OP_LeakyRelu, OP_Sigmoid, OP_Cos, OP_Sin, OP_Erf, OP_Neg, OP_Floor,
             OP_Tanh, OP_Exp, OP_Atan, OP_Sqrt, OP_Round: {
            if a.kind == F64 { put_d(t, i, d_floor(read_d(a, i))); }
#endif
            else { put_f(t, i, ops_unary(op, read_f(a, i))); }
        }
        default: { ops_binary(op, a, b, t, i); }
    }
}
