// All offsets are in 32-bit words. Views share an allocation, including
// its reference count. Constants and the input precede the scratch heap.
const F32 = 1u;
const I64 = 7u;
const BOOL = 9u;
const F64 = 11u;
struct Tensor {
    base: u32, len: u32, rank: u32, kind: u32, dims: array<u32, 8>,
}
struct State {
    error: atomic<u32>, heap: u32, head: u32, tasks: u32,
    tensors: array<Tensor>,
}
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> state: State;
@group(0) @binding(2) var<storage, read> code: array<u32>;

@group(0) @binding(3) var<storage, read_write> tmp: array<atomic<u32>>;
@group(1) @binding(0) var<storage, read_write> indirect: array<u32>;
#if NATIVE_64
var<immediate> cmd: vec4<u32>;
#else
@group(0) @binding(4) var<uniform> cmd: vec4<u32>;
#endif
var<private> body_pc: u32;

fn in_loop() -> bool { return body_pc != 0u; }
fn pc() -> u32 { return select(cmd.x, body_pc, in_loop()); }
fn op_code() -> u32 { return select(cmd.y, code[pc()], in_loop()); }
fn stage() -> u32 { return cmd.z; }
fn fail() { _ = atomicMax(&state.error, pc() + 1u); }
fn inputs() -> u32 { return code[pc()+1u]; }
fn outputs() -> u32 { return code[pc()+2u]; }
fn attr(i: u32) -> i32 { return bitcast<i32>(code[pc()+4u+i]); }
fn slot(i: u32) -> u32 { return code[pc()+23u+i]; }
fn arg(i: u32) -> Tensor {
    if i >= inputs() { return Tensor(); }
    return state.tensors[slot(i)];
}
fn dst(i: u32) -> Tensor { return state.tensors[slot(inputs()+i)]; }
fn save(j: u32, t: Tensor) { state.tensors[slot(inputs()+j)] = t; }
fn axis(a: i32, rank: u32) -> u32 {
    let v = u32(select(a, a+i32(rank), a < 0));
    if v >= rank { fail(); return 0u; }
    return v;
}
fn product(t: Tensor, start: u32, end: u32) -> u32 {
    var n = 1u;
    for (var j = start; j < end; j++) { n *= t.dims[j]; }
    return n;
}
fn wide(t: Tensor) -> bool { return t.kind == I64 || t.kind == F64; }
fn read_f(t: Tensor, i: u32) -> f32 { return bitcast<f32>(data[t.base+i]); }
fn put_f(t: Tensor, i: u32, x: f32) { data[t.base+i] = bitcast<u32>(x); }
#if NATIVE_64
fn read_i(t: Tensor, i: u32) -> i64 {
    if t.kind == BOOL { return i64(data[t.base+i]); }
    let j = t.base+2u*i;
    return bitcast<i64>(u64(data[j]) | (u64(data[j+1u]) << 32u));
}
fn put_i(t: Tensor, i: u32, x: i64) {
    if t.kind == BOOL { data[t.base+i] = u32(x); return; }
    let j = t.base+2u*i;
    let v = vec2(u32(x), u32(x >> 32u));
    data[j] = v.x;
    data[j+1u] = v.y;
}
fn read_d(t: Tensor, i: u32) -> f64 {
    return bitcast<f64>(read_i(t,i));
}
fn put_d(t: Tensor, i: u32, x: f64) { put_i(t,i,bitcast<i64>(x)); }
#else
fn read_i(t: Tensor, i: u32) -> Int {
    if t.kind == BOOL { return i_u(data[t.base+i]); }
    let j = t.base+2u*i;
    return i_pair(data[j], data[j+1u]);
}
fn put_i(t: Tensor, i: u32, x: Int) {
    if t.kind == BOOL { data[t.base+i] = i_lo(x); return; }
    let j = t.base+2u*i;
    data[j] = i_lo(x);
    data[j+1u] = i_hi(x);
}
fn read_d(t: Tensor, i: u32) -> Double {
    return d_raw(read_i(t,i));
}
fn put_d(t: Tensor, i: u32, x: Double) { put_i(t,i,d_bits(x)); }
#endif
fn copy_elem(to: Tensor, j: u32, src: Tensor, i: u32) {
    if wide(src) {
        data[to.base+j*2u] = data[src.base+i*2u];
        data[to.base+j*2u+1u] = data[src.base+i*2u+1u];
    } else {
        data[to.base+j] = data[src.base+i];
    }
}
fn stage_groups(s: u32, x: u32, y: u32, z: u32) {
    if max(max(x,y),z) > 65535u { fail(); return; }
    indirect[3u*s] = x;
    indirect[3u*s+1u] = y;
    indirect[3u*s+2u] = z;
}
fn groups(x: u32, y: u32, z: u32) { stage_groups(0u,x,y,z); }
fn dispatch(n: u32) {
    state.tasks = n;
    let count = (n+127u)/128u;
    if !in_loop() { groups(min(count,65535u),(count+65534u)/65535u,1u); }
}
fn retain(t: Tensor) {
    if t.base > state.heap { data[t.base-1u]++; }
}
fn view(j: u32, t: Tensor) { retain(t); save(j, t); }

// A block header stores its size and either a live reference count or
// the next free block. Keep free blocks in address order for coalescing.
fn link(prev: u32, next: u32) {
    if prev == 0u { state.head = next; } else { data[prev+1u] = next; }
}
fn release(t: Tensor) {
    if t.base <= state.heap { return; }
    let p = t.base-2u;
    data[p+1u]--;
    if data[p+1u] != 0u { return; }
    var prev = 0u;
    var next = state.head;
    while next != 0u && next < p {
        prev = next;
        next = data[next+1u];
    }
    if p+data[p] == next {
        data[p] += data[next];
        next = data[next+1u];
    }
    if prev != 0u && prev+data[prev] == p {
        data[prev] += data[p];
        link(prev,next);
    } else {
        link(prev,p);
        link(p,next);
    }
}
fn reserve(shape: Tensor) -> Tensor {
    var t = shape;
    if t.rank > 8u { fail(); return Tensor(); }
    var n = 1u;
    for (var i = 0u; i < t.rank; i++) {
        let d = t.dims[i];
        if d > 268435456u / max(n,1u) { fail(); return Tensor(); }
        n *= d;
    }
    t.len = n;
    t.base = 0u;
    if n > 0u {
        var need = (n * select(1u,2u,wide(t)) + 5u) & ~3u;
        var prev = 0u;
        var p = state.head;
        while p != 0u && data[p] < need {
            prev = p;
            p = data[p+1u];
        }
        if p == 0u { _ = atomicMax(&state.error, 0x40000000u | need); return Tensor(); }
        let next = data[p+1u];
        if data[p] > need {
            data[p+need] = data[p]-need;
            link(p+need,next);
            link(prev,p+need);
        } else {
            link(prev,next);
        }
        data[p] = need;
        data[p+1u] = 1u;
        t.base = p+2u;
    }
    return t;
}
fn alloc(j: u32, shape: Tensor) -> Tensor {
    let t = reserve(shape);
    save(j,t);
    return t;
}
