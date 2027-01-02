// Unique and TopK sort offsets so values stay in place. Adjacent runs
// merge into alternating halves of tmp, ending in the first half.
#if NATIVE_64
const INDEX_MAX = i64(0x7fffffffffffffff);
#endif
const INDEX_TILE = 512u;
const INDEX_END = 0xffffffffu;
const INDEX_HEAD = 0x80000000u;

fn index_grid(s: u32, n: u32) {
    stage_groups(s, min(n, 65535u), (n+65534u)/65535u, 1u);
}

fn index_rounds(width: u32) -> u32 {
    return 32u-countLeadingZeros((max(width, 1u)-1u)/INDEX_TILE);
}

fn index_fits(words: u32) -> bool {
    if words <= arrayLength(&tmp) { return true; }
    if words >= 0x20000000u { fail(); }
    else { _ = atomicMax(&state.error, 0x20000000u | words); }
    return false;
}

fn prepare_index(op: u32) {
    let x = arg(0u);
    let n = x.len;
    if op == OP_CumSum {
        let dim = arg(1u);
        if dim.len != 1u || dim.kind != I64 { fail(); return; }
#if NATIVE_64
        let a = axis(i32(read_i(dim, 0u)), x.rank);
#else
        let a = axis(i32(i_lo(read_i(dim, 0u))), x.rank);
#endif
        _ = alloc(0u, x);
        dispatch(n / max(1u, x.dims[a]));
        return;
    }
    if op == OP_ScatterElements || op == OP_ScatterND {
        let idx = arg(1u);
        let updates = arg(2u);
        if idx.kind != I64 || updates.kind != x.kind ||
           (x.kind == BOOL && attr(3u) != 0) { fail(); return; }
        if op == OP_ScatterND {
            let p = max(1u,idx.rank)-1u;
            let k = idx.dims[p];
            if idx.rank == 0u || k == 0u || k > x.rank || updates.rank != p+x.rank-k { fail(); return; }
            for (var d = 0u; d < updates.rank; d++) {
                if d < p {
                    if updates.dims[d] != idx.dims[d] { fail(); return; }
                } else if updates.dims[d] != x.dims[d-p+k] { fail(); return; }
            }
        } else {
            let a = axis(attr(0u), x.rank);
            if idx.rank != x.rank || updates.rank != x.rank { fail(); return; }
            for (var d = 0u; d < x.rank; d++) {
                if updates.dims[d] != idx.dims[d] || (a != d && idx.dims[d] > x.dims[d]) { fail(); return; }
            }
        }
        _ = alloc(0u, x);
        if in_loop() { dispatch(n); return; }
        if !index_fits(n + updates.len) { return; }
        index_grid(1u, (n + updates.len + 127u)/128u);
        index_grid(2u, (updates.len + 127u)/128u);
        index_grid(3u, (n + 127u)/128u);
        return;
    }
    if in_loop() { fail(); return; }
    if !index_fits(2u*n + (n+127u)/128u) { return; }
    var out: Tensor;
    var width = n;
    if op == OP_TopK {
        let a = axis(attr(0u), x.rank);
        let k = arg(1u);
        width = x.dims[a];
#if NATIVE_64
        if k.kind != I64 || k.len != 1u || outputs() != 2u || read_i(k, 0u) < i64(0) ||
            read_i(k, 0u) > i64(width) { fail(); return; }
        out = x;
        out.dims[a] = u32(read_i(k, 0u));
#else
        if k.kind != I64 || k.len != 1u || outputs() != 2u { fail(); return; }
        let count = read_i(k, 0u);
        // Unsigned comparison also rejects negative values before narrowing.
        if u_lt(i_u(width), count) { fail(); return; }
        out = x;
        out.dims[a] = i_lo(count);
#endif
        out = alloc(0u, out);
        out.kind = I64;
        _ = alloc(1u, out);
    } else if op == OP_Unique {
        if outputs() > 4u || ((attr(7u) & 256) != 0 && (x.rank != 1u || axis(attr(0u), 1u) != 0u)) {
            fail(); return;
        }
        out.rank = 1u;
        out.dims[0] = n;
        out.kind = x.kind;
        for (var j = 0u; j < outputs(); j++) {
            _ = alloc(j, out);
            out.kind = I64;
        }
    } else {
        out.rank = 2u;
        out.dims[0] = x.rank;
        out.dims[1] = n;
        out.kind = I64;
        _ = alloc(0u, out);
    }
    let blocks = (n+127u)/128u;
    if op != OP_NonZero {
        if index_rounds(width) > 12u { fail(); return; }
        index_grid(0u, (n/max(width, 1u))*((width+INDEX_TILE-1u)/INDEX_TILE));
        for (var s = 1u; s <= 12u; s++) {
            index_grid(s, select(0u, blocks, s <= index_rounds(width)));
        }
    }
    index_grid(13u, blocks);
    if op != OP_TopK {
        index_grid(14u, blocks);
        index_grid(15u, 1u);
        index_grid(16u, blocks);
    }
}

// Encode floating-point order in signed keys, equating both zeros.
#if NATIVE_64
fn index_key(x: Tensor, i: u32) -> i64 {
    if x.kind == F32 || x.kind == F64 {
        var v: f64;
        if x.kind == F32 { v = f64(read_f(x, i)); }
        else { v = read_d(x, i); }
        let b = bitcast<i64>(v);
        if v != v { return INDEX_MAX; }
        return select(b, ~INDEX_MAX-b, b < i64(0));
#else
fn index_key(x: Tensor, i: u32) -> Int {
    if x.kind == F32 || x.kind == F64 {
        var v: Double;
        if x.kind == F32 { v = d_from_f(read_f(x, i)); }
        else { v = read_d(x, i); }
        let b = d_bits(v);
        // Both signs of NaN sort after positive infinity.
        if i_lt(i_pair(0u, 0x7ff00000u), b & I_MAX) { return I_MAX; }
        if i_lt(b, I_ZERO) { return i_sub(I_MIN, b); }
        return b;
#endif
    }
    return read_i(x, i);
}

#if NATIVE_64
fn index_before(a: i64, i: u32, b: i64, j: u32, desc: bool) -> bool {
    if i == INDEX_END || j == INDEX_END || a == b { return i < j; }
    return (a < b) != desc;
}

var<workgroup> index_keys: array<i64, INDEX_TILE>;
#else
fn index_before(a: Int, i: u32, b: Int, j: u32, desc: bool) -> bool {
    if i == INDEX_END || j == INDEX_END || i_eq(a, b) { return i < j; }
    return i_lt(a, b) != desc;
}

var<workgroup> index_keys: array<Int, INDEX_TILE>;
#endif
var<workgroup> index_ids: array<u32, INDEX_TILE>;

fn index_sort(x: Tensor, width: u32, stride: u32, desc: bool, group: u32, lane: u32) {
    let tiles = (width+INDEX_TILE-1u)/INDEX_TILE;
    let row = group/tiles;
    let col = group%tiles * INDEX_TILE;
    let base = row/stride*width*stride + row%stride;
    let start = row*width + col;
    let valid = min(width-col, INDEX_TILE);
    let offset = (index_rounds(width)&1u)*x.len;
    for (var j = lane; j < INDEX_TILE; j += 128u) {
        index_ids[j] = INDEX_END;
        if j < valid && start+j < x.len {
            let at = base+(col+j)*stride;
            index_ids[j] = at;
            index_keys[j] = index_key(x, at);
        }
    }
    workgroupBarrier();
    for (var span = 2u; span <= INDEX_TILE; span *= 2u) {
        for (var gap = span/2u; gap != 0u; gap /= 2u) {
            for (var j = lane; j < INDEX_TILE/2u; j += 128u) {
                let p = j + (j & ~(gap-1u));
                let q = p+gap;
                let a = index_keys[p];
                let b = index_keys[q];
                let i = index_ids[p];
                let k = index_ids[q];
                if index_before(b, k, a, i, desc) != ((p & span) != 0u) {
                    index_keys[p] = b;
                    index_keys[q] = a;
                    index_ids[p] = k;
                    index_ids[q] = i;
                }
            }
            workgroupBarrier();
        }
    }
    for (var j = lane; j < valid && start+j < x.len; j += 128u) {
        atomicStore(&tmp[offset+start+j], index_ids[j]);
    }
}

fn index_merge(x: Tensor, width: u32, desc: bool, s: u32, i: u32) {
    let to = ((index_rounds(width)-s)&1u)*x.len;
    let src = x.len-to;
    let span = INDEX_TILE << (s-1u);
    let col = i%width;
    let row = i-col;
    let run = col-col%span;
    let at = atomicLoad(&tmp[src+i]);
    let key = index_key(x, at);
    let other = row + (run ^ span);
    var lo = other;
    var hi = min(row+width, lo+span);
    while lo < hi {
        let mid = (lo+hi)/2u;
        let j = atomicLoad(&tmp[src+mid]);
        if index_before(index_key(x, j), j, key, at, desc) { lo = mid+1u; }
        else { hi = mid; }
    }
    // Rank within this run plus the number of earlier keys in its sibling.
    let dest = row + (run & ~span) + col%span + (lo-other);
    atomicStore(&tmp[to+dest], at);
}

// For Unique, mark group heads in sorted or original order. NonZero
// uses the same prefix sum to pack selected positions in input order.
fn index_position(i: u32) -> u32 {
    if (attr(7u)&128) != 0 { return i; }
    return atomicLoad(&tmp[i]);
}

fn index_mark(op: u32, x: Tensor, i: u32) {
    var p = i;
    var head: bool;
    if op == OP_NonZero {
#if NATIVE_64
        head = index_key(x, i) != i64(0);
    } else {
        let v = index_key(x, atomicLoad(&tmp[i]));
        head = i == 0u || v != index_key(x, atomicLoad(&tmp[i-1u])) ||
            ((x.kind == F32 || x.kind == F64) && v == INDEX_MAX);
#else
        head = !i_eq(index_key(x, i), I_ZERO);
    } else {
        let v = index_key(x, atomicLoad(&tmp[i]));
        head = i == 0u || !i_eq(v, index_key(x, atomicLoad(&tmp[i-1u]))) ||
            ((x.kind == F32 || x.kind == F64) && i_eq(v, I_MAX));
#endif
        p = index_position(i);
    }
    atomicStore(&tmp[x.len+p], select(0u, 1u, head));
}

var<workgroup> index_sums: array<u32, 128>;

fn index_prefix(v: u32, lane: u32) -> u32 {
    var sum = v;
    for (var gap = 1u; gap < 128u; gap *= 2u) {
        index_sums[lane] = sum;
        workgroupBarrier();
        if lane >= gap { sum += index_sums[lane-gap]; }
        workgroupBarrier();
    }
    return sum;
}

fn index_scan(n: u32, i: u32, lane: u32) {
    var flag = 0u;
    if i < n { flag = atomicLoad(&tmp[n+i]); }
    let sum = index_prefix(flag, lane);
    if i < n { atomicStore(&tmp[n+i], sum | (flag<<31u)); }
    if lane == 127u && i/128u*128u < n { atomicStore(&tmp[2u*n+i/128u], sum); }
}

fn index_offsets(op: u32, n: u32, lane: u32) {
    let count = (n+127u)/128u;
    let chunk = (count+127u)/128u;
    let start = 2u*n+lane*chunk;
    let end = min(start+chunk, 2u*n+count);
    var total = 0u;
    for (var i = start; i < end; i++) { total += atomicLoad(&tmp[i]); }
    let sum = index_prefix(total, lane);
    var offset = sum-total;
    for (var i = start; i < end; i++) {
        offset += atomicExchange(&tmp[i], offset);
    }
    if lane == 127u {
        for (var j = 0u; j < outputs(); j++) {
            if j != 2u {
                var out = dst(j);
                out.dims[out.rank-1u] = sum;
                out.len = sum;
                if op == OP_NonZero { out.len *= out.dims[0]; }
                save(j, out);
            }
        }
    }
}

fn index_rank(n: u32, p: u32) -> u32 {
    return atomicLoad(&tmp[2u*n+p/128u]) + (atomicLoad(&tmp[n+p]) & ~INDEX_HEAD) - 1u;
}

fn index_is_head(n: u32, i: u32) -> bool {
    return (atomicLoad(&tmp[n+index_position(i)]) & INDEX_HEAD) != 0u;
}

fn index_unique(x: Tensor, i: u32) {
    let n = x.len;
    let at = atomicLoad(&tmp[i]);
    let head = index_is_head(n, i);
    var first = i;
    if !head && (attr(7u)&128) == 0 {
        // Unsorted mode numbers groups by the first occurrence of each value.
        let key = index_key(x, at);
        var lo = 0u;
        while lo < first {
            let mid = (lo+first)/2u;
#if NATIVE_64
            if index_key(x, atomicLoad(&tmp[mid])) < key { lo = mid+1u; }
#else
            if i_lt(index_key(x, atomicLoad(&tmp[mid])), key) { lo = mid+1u; }
#endif
            else { first = mid; }
        }
    }
    let group = index_rank(n, index_position(first));
#if NATIVE_64
    if outputs() >= 3u { put_i(dst(2u), at, i64(group)); }
    if head {
        copy_elem(dst(0u), group, x, at);
        if outputs() >= 2u { put_i(dst(1u), group, i64(at)); }
#else
    if outputs() >= 3u { put_i(dst(2u), at, i_u(group)); }
    if head {
        copy_elem(dst(0u), group, x, at);
        if outputs() >= 2u { put_i(dst(1u), group, i_u(at)); }
#endif
        if outputs() == 4u {
            var end = i+1u;
            while end < n && !index_is_head(n, end) { end++; }
#if NATIVE_64
            put_i(dst(3u), group, i64(end-i));
#else
            put_i(dst(3u), group, i_u(end-i));
#endif
        }
    }
}

fn index_nonzero(x: Tensor, i: u32) {
    if (atomicLoad(&tmp[x.len+i]) & INDEX_HEAD) == 0u { return; }
    let out = dst(0u);
    let col = index_rank(x.len, i);
    var pos = i;
    for (var d = x.rank; d > 0u; d--) {
        let dim = x.dims[d-1u];
#if NATIVE_64
        put_i(out, (d-1u)*out.dims[1]+col, i64(pos%dim));
#else
        put_i(out, (d-1u)*out.dims[1]+col, i_u(pos%dim));
#endif
        pos /= dim;
    }
}

fn index_destination(x: Tensor, idx: Tensor, i: u32) -> u32 {
    if op_code() == OP_ScatterND {
        let k = idx.dims[idx.rank-1u];
        let inner = product(x,k,x.rank);
        var row = 0u;
        for (var d = 0u; d < k; d++) {
#if NATIVE_64
            let n = i64(x.dims[d]);
            let j = ops_bound(read_i(idx,i/inner*k+d),n);
            if j < 0 || j >= n { fail(); return INDEX_END; }
            row = row*x.dims[d]+u32(j);
#else
            let n = i_u(x.dims[d]);
            let j = ops_bound(read_i(idx,i/inner*k+d),n);
            if !u_lt(j, n) { fail(); return INDEX_END; }
            row = row*x.dims[d]+i_lo(j);
#endif
        }
        return row*inner+i%inner;
    }
    let a = axis(attr(0u), x.rank);
#if NATIVE_64
    let extent = i64(x.dims[a]);
    let index = read_i(idx, i);
    if index < -extent || index >= extent { fail(); return INDEX_END; }
#else
    let extent = i_u(x.dims[a]);
    let index = ops_bound(read_i(idx, i), extent);
    if !u_lt(index, extent) { fail(); return INDEX_END; }
    let row = i_lo(index);
#endif
    var rem = i;
    var stride = 1u;
    var dest = 0u;
    for (var d = x.rank; d > 0u; d--) {
        let dim = idx.dims[d-1u];
#if NATIVE_64
        let row = u32(select(index, index+extent, index < i64(0)));
#endif
        dest += stride * select(rem%dim, row, d-1u == a);
        rem /= dim;
        stride *= x.dims[d-1u];
    }
    return dest;
}

// Store one sorted list per destination. Applying updates in input order
// keeps repeated floating-point reductions deterministic.
fn index_insert(x: Tensor, idx: Tensor, i: u32) {
    var p = index_destination(x, idx, i);
    var j = i;
    while p != INDEX_END {
        let old = atomicMin(&tmp[p], j);
        if old == INDEX_END { break; }
        p = x.len+min(j, old);
        j = max(j, old);
    }
}

fn index_scatter(x: Tensor, idx: Tensor, i: u32) {
    let y = dst(0u);
    let updates = arg(2u);
    let mode = attr(3u);
#if NATIVE_64
    var iv: i64;
    var fv: f32;
    var dv: f64;
#else
    var iv: Int;
    var fv: f32;
    var dv: Double;
#endif
    if x.kind == F32 { fv = read_f(x, i); }
    else if x.kind == F64 { dv = read_d(x, i); }
    else { iv = read_i(x, i); }
    var j = 0u;
    if !in_loop() { j = atomicLoad(&tmp[i]); }
    while j < updates.len {
        if in_loop() && index_destination(x, idx, j) != i { j++; continue; }
        if x.kind == F32 {
            let v = read_f(updates, j);
            switch mode {
                case 1: { fv = min(fv, v); }
                case 2: { fv = max(fv, v); }
                case 3: { fv += v; }
                case 4: { fv *= v; }
                default: { fv = v; }
            }
        } else if x.kind == F64 {
            let v = read_d(updates, j);
            switch mode {
#if NATIVE_64
                case 1: { dv = min(dv, v); }
                case 2: { dv = max(dv, v); }
                case 3: { dv += v; }
                case 4: { dv *= v; }
#else
                case 1: { dv = d_min(dv, v); }
                case 2: { dv = d_max(dv, v); }
                case 3: { dv = d_add(dv, v); }
                case 4: { dv = d_mul(dv, v); }
#endif
                default: { dv = v; }
            }
        } else {
            let v = read_i(updates, j);
            switch mode {
#if NATIVE_64
                case 1: { iv = min(iv, v); }
                case 2: { iv = max(iv, v); }
                case 3: { iv += v; }
                case 4: { iv *= v; }
#else
                case 1: { iv = i_min(iv, v); }
                case 2: { iv = i_max(iv, v); }
                case 3: { iv = i_add(iv, v); }
                case 4: { iv = i_mul(iv, v); }
#endif
                default: { iv = v; }
            }
        }
        if in_loop() { j++; }
        else { j = atomicLoad(&tmp[x.len+j]); }
    }
    if x.kind == F32 { put_f(y, i, fv); }
    else if x.kind == F64 { put_d(y, i, dv); }
    else { put_i(y, i, iv); }
}

fn eval_index(op: u32, i: u32) {
    let x = arg(0u);
    let y = dst(0u);
    if op == OP_ScatterElements || op == OP_ScatterND { index_scatter(x, arg(1u), i); return; }
#if NATIVE_64
    let a = axis(i32(read_i(arg(1u), 0u)), x.rank);
#else
    let a = axis(i32(i_lo(read_i(arg(1u), 0u))), x.rank);
#endif
    let width = x.dims[a];
    let stride = product(x, a+1u, x.rank);
    let base = i/stride*width*stride+i%stride;
    let exclusive = (attr(7u)&1) != 0;
    let rev = (attr(7u)&2) != 0;
#if NATIVE_64
    var iv: i64;
    var fv: f32;
    var dv: f64;
#else
    var iv: Int;
    var fv: f32;
    var dv: Double;
#endif
    for (var j = 0u; j < width; j++) {
        let p = base+select(j, width-1u-j, rev)*stride;
        if x.kind == F32 {
            let next = fv+read_f(x, p);
            put_f(y, p, select(next, fv, exclusive));
            fv = next;
        } else if x.kind == F64 {
#if NATIVE_64
            let next = dv+read_d(x, p);
#else
            let next = d_add(dv, read_d(x, p));
#endif
            put_d(y, p, select(next, dv, exclusive));
            dv = next;
        } else {
#if NATIVE_64
            let next = iv+read_i(x, p);
#else
            let next = i_add(iv, read_i(x, p));
#endif
            put_i(y, p, select(next, iv, exclusive));
            iv = next;
        }
    }
}

@compute @workgroup_size(128)
fn sort_index(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let group = g.x+65535u*g.y;
    let i = group*128u+lane;
    let x = arg(0u);
    let op = op_code();
    let s = stage();
    var width = x.len;
    var stride = 1u;
    var k = 0u;
    if op == OP_TopK {
        let a = axis(attr(0u), x.rank);
        width = x.dims[a];
        stride = product(x, a+1u, x.rank);
        k = dst(0u).dims[a];
    }
    let desc = op == OP_TopK && attr(4u) != 0;
    if s == 0u { index_sort(x, width, stride, desc, group, lane); }
    else if s == 14u { index_scan(x.len, i, lane); }
    else if s == 15u { index_offsets(op, x.len, lane); }
    else if op == OP_ScatterElements || op == OP_ScatterND {
        let idx = arg(1u);
        let count = arg(2u).len;
        if s == 1u && i < x.len+count { atomicStore(&tmp[i], INDEX_END); }
        if s == 2u && i < count { index_insert(x, idx, i); }
        if s == 3u && i < x.len { index_scatter(x, idx, i); }
    } else if i < x.len {
        if s <= 12u { index_merge(x, width, desc, s, i); }
        else if op == OP_TopK {
            let col = i%width;
            if col < k {
                let row = i/width;
                let at = atomicLoad(&tmp[i]);
                let p = row/stride*k*stride+row%stride+col*stride;
                copy_elem(dst(0u), p, x, at);
#if NATIVE_64
                put_i(dst(1u), p, i64(at/stride%width));
#else
                put_i(dst(1u), p, i_u(at/stride%width));
#endif
            }
        } else if s == 13u { index_mark(op, x, i); }
        else if op == OP_NonZero { index_nonzero(x, i); }
        else { index_unique(x, i); }
    }
}
