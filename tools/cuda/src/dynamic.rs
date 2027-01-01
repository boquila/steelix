//! Device-side, word-addressed tensors for data-dependent ONNX graphs.
//! Only the status and declared outputs leave the device after replay.
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{SharedArray, device, kernel, thread, warp};

mod op {
    pub(super) const UNIQUE: u32 = 0;
    pub(super) const SCATTERELEMENTS: u32 = 1;
    pub(super) const SCATTERND: u32 = 2;
    pub(super) const CUMSUM: u32 = 3;
    pub(super) const NONZERO: u32 = 4;
    pub(super) const TOPK: u32 = 5;
    pub(super) const MATMUL: u32 = 6;
    pub(super) const GEMM: u32 = 7;
    pub(super) const LAYERNORMALIZATION: u32 = 8;
    pub(super) const BATCHNORMALIZATION: u32 = 9;
    pub(super) const REDUCESUM: u32 = 10;
    pub(super) const REDUCEMIN: u32 = 11;
    pub(super) const REDUCEMAX: u32 = 12;
    pub(super) const REDUCEL2: u32 = 13;
    pub(super) const REDUCEMEAN: u32 = 14;
    pub(super) const ARGMAX: u32 = 15;
    pub(super) const SOFTMAX: u32 = 16;
    pub(super) const ADD: u32 = 17;
    pub(super) const AND: u32 = 18;
    pub(super) const CAST: u32 = 19;
    pub(super) const CLIP: u32 = 20;
    pub(super) const CONCAT: u32 = 21;
    pub(super) const CONSTANTOFSHAPE: u32 = 22;
    pub(super) const COS: u32 = 23;
    pub(super) const DIV: u32 = 24;
    pub(super) const EQUAL: u32 = 25;
    pub(super) const ERF: u32 = 26;
    pub(super) const EXPAND: u32 = 27;
    pub(super) const FLATTEN: u32 = 28;
    pub(super) const FLOOR: u32 = 29;
    pub(super) const GATHER: u32 = 30;
    pub(super) const GATHERELEMENTS: u32 = 31;
    pub(super) const GREATER: u32 = 32;
    pub(super) const GREATEROREQUAL: u32 = 33;
    pub(super) const IDENTITY: u32 = 34;
    pub(super) const LEAKYRELU: u32 = 35;
    pub(super) const LESS: u32 = 36;
    pub(super) const LESSOREQUAL: u32 = 37;
    pub(super) const MAX: u32 = 38;
    pub(super) const MIN: u32 = 39;
    pub(super) const MOD: u32 = 40;
    pub(super) const MUL: u32 = 41;
    pub(super) const NEG: u32 = 42;
    pub(super) const NOT: u32 = 43;
    pub(super) const OR: u32 = 44;
    pub(super) const PAD: u32 = 45;
    pub(super) const POW: u32 = 46;
    pub(super) const RANGE: u32 = 47;
    pub(super) const RELU: u32 = 48;
    pub(super) const RESHAPE: u32 = 49;
    pub(super) const SHAPE: u32 = 50;
    pub(super) const SIGMOID: u32 = 51;
    pub(super) const SIN: u32 = 52;
    pub(super) const SLICE: u32 = 53;
    pub(super) const SPLIT: u32 = 54;
    pub(super) const SQUEEZE: u32 = 55;
    pub(super) const SUB: u32 = 56;
    pub(super) const TILE: u32 = 57;
    pub(super) const TRANSPOSE: u32 = 58;
    pub(super) const TRILU: u32 = 59;
    pub(super) const UNSQUEEZE: u32 = 60;
    pub(super) const WHERE: u32 = 61;
    pub(super) const LOOP: u32 = 62;
    pub(super) const ATAN: u32 = 63;
    pub(super) const EXP: u32 = 64;
    pub(super) const ROUND: u32 = 65;
    pub(super) const SQRT: u32 = 66;
    pub(super) const TANH: u32 = 67;
    pub(super) const LSTM: u32 = 68;
    pub(super) const CONV: u32 = 69;
    pub(super) const CONVTRANSPOSE: u32 = 70;
    pub(super) const STFT: u32 = 71;
    pub(super) const RESIZE: u32 = 72;
    pub(super) const SNAKE: u32 = 73;
}

mod arena;
mod attention;
mod conv;
mod index;
mod math;
mod ops;
mod prefix;
mod sampling;
mod signal;

const F32: u32 = 1;
const I64: u32 = 7;
const BOOL: u32 = 9;
const F64: u32 = 11;
const LIMIT: u32 = 1 << 28;
const META: u32 = 12; // Offset, length, rank, kind and eight extents.
const HEADER: u32 = 23; // Operation, three list lengths, nineteen attributes.

#[inline(always)]
fn lane() -> u32 {
    thread::threadIdx_x()
}
#[inline(always)]
fn block() -> u32 {
    thread::blockIdx_x()
}
#[inline(always)]
fn blocks() -> u32 {
    thread::gridDim_x()
}
#[inline(always)]
fn global() -> u32 {
    block() * 128 + lane()
}

#[derive(Clone, Copy)]
struct Tensor {
    base: u32,
    len: u32,
    rank: u32,
    kind: u32,
    dims: [u32; 8],
}

impl Tensor {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            base: 0,
            len: 0,
            rank: 0,
            kind: 0,
            dims: [0; 8],
        }
    }

    #[inline(always)]
    fn scalar(kind: u32) -> Self {
        Self {
            len: 1,
            kind,
            ..Self::empty()
        }
    }

    #[inline(always)]
    fn wide(self) -> bool {
        self.kind == I64 || self.kind == F64
    }

    #[inline(always)]
    fn dim(&self, j: u32) -> u32 {
        if j < 8 { self.dims[j as usize] } else { 0 }
    }

    #[inline(always)]
    fn set(&mut self, j: u32, x: u32) {
        if j < 8 {
            self.dims[j as usize] = x;
        }
    }
}

// One context per thread. The private constructor is only used at a
// kernel boundary after the host has checked all buffer lengths and the
// encoded graph. Every address derived from a tensor value is checked.
#[derive(Clone, Copy)]
struct Context {
    data: *mut u32,
    state: *mut u32,
    code: *const u32,
    temp: *mut u32,
    output: *mut u32,
    pc: u32,
    op: u32,
    stage: u32,
    prev: u32,
    data_len: u32,
    state_len: u32,
    code_len: u32,
    tmp_len: u32,
    out_len: u32,
    nested: bool,
}

impl Context {
    #[inline(always)]
    fn in_loop(self) -> bool {
        self.nested
    }

    #[inline(always)]
    fn error(self) -> u32 {
        unsafe { DeviceAtomicU32::from_ptr(self.state) }.load(Relaxed)
    }

    #[inline(always)]
    fn signal(self, code: u32) {
        unsafe { DeviceAtomicU32::from_ptr(self.state) }.fetch_max(code, Relaxed);
    }

    #[inline(always)]
    fn fail(self) {
        self.signal(self.pc + 1);
    }

    #[inline(always)]
    fn word(self, i: u32) -> u32 {
        if i >= self.code_len {
            self.fail();
            return 0;
        }
        unsafe { *self.code.add(i as usize) }
    }

    #[inline(always)]
    fn inputs(self) -> u32 {
        self.word(self.pc + 1)
    }
    #[inline(always)]
    fn outputs(self) -> u32 {
        self.word(self.pc + 2)
    }
    #[inline(always)]
    fn attr(self, i: u32) -> i32 {
        self.word(self.pc + 4 + i) as i32
    }
    #[inline(always)]
    fn slot(self, i: u32) -> u32 {
        self.word(self.pc + HEADER + i)
    }

    #[inline(always)]
    fn axis(self, a: i32, rank: u32) -> u32 {
        let v = if a < 0 { a + rank as i32 } else { a } as u32;
        if v >= rank {
            self.fail();
            return 0;
        }
        v
    }

    #[inline(always)]
    fn product(self, t: Tensor, start: u32, end: u32) -> u32 {
        if end > 8 {
            self.fail();
            return 1;
        }
        let mut n = 1u32;
        for i in start..end {
            let d = t.dim(i);
            if (n as u64) * (d as u64) > LIMIT as u64 {
                self.fail();
                return 1;
            }
            n *= d;
        }
        n
    }

    #[inline(always)]
    fn tasks(self) -> u32 {
        unsafe { *self.state.add(3) }
    }
    #[inline(always)]
    fn dispatch(self, n: u32) {
        unsafe {
            *self.state.add(3) = n;
        }
    }
    #[inline(always)]
    fn heap(self) -> u32 {
        unsafe { *self.state.add(1) }
    }
    #[inline(always)]
    fn slots(self) -> u32 {
        (self.state_len - 4) / (META + 12)
    }

    #[inline(always)]
    fn tensor(self, slot: u32) -> Tensor {
        if slot >= self.slots() {
            self.fail();
            return Tensor::empty();
        }
        let ptr = unsafe { self.state.add((4 + META * slot) as usize) };
        let mut t = Tensor::empty();
        unsafe {
            t.base = *ptr;
            t.len = *ptr.add(1);
            t.rank = *ptr.add(2);
            t.kind = *ptr.add(3);
            for i in 0..8 {
                t.dims[i] = *ptr.add(4 + i);
            }
        }
        t
    }

    #[inline(always)]
    fn store(self, slot: u32, t: Tensor) {
        if slot >= self.slots() || t.rank > 8 {
            self.fail();
            return;
        }
        let ptr = unsafe { self.state.add((4 + META * slot) as usize) };
        unsafe {
            *ptr = t.base;
            *ptr.add(1) = t.len;
            *ptr.add(2) = t.rank;
            *ptr.add(3) = t.kind;
            for i in 0..8 {
                *ptr.add(4 + i) = t.dims[i];
            }
        }
    }

    #[inline(always)]
    fn arg(self, i: u32) -> Tensor {
        if i >= self.inputs() {
            return Tensor::empty();
        }
        self.tensor(self.slot(i))
    }

    #[inline(always)]
    fn dst(self, j: u32) -> Tensor {
        if j >= self.outputs() {
            self.fail();
            return Tensor::empty();
        }
        self.tensor(self.slot(self.inputs() + j))
    }

    #[inline(always)]
    fn save(self, j: u32, t: Tensor) {
        if j >= self.outputs() {
            self.fail();
            return;
        }
        self.store(self.slot(self.inputs() + j), t);
    }

    #[inline(always)]
    fn load(self, i: u32) -> u32 {
        if i >= self.data_len {
            self.fail();
            return 0;
        }
        unsafe { *self.data.add(i as usize) }
    }

    #[inline(always)]
    fn put(self, i: u32, v: u32) {
        if i >= self.data_len || i < self.heap() {
            self.fail();
            return;
        }
        unsafe {
            *self.data.add(i as usize) = v;
        }
    }

    #[inline(always)]
    fn read_f(self, t: Tensor, i: u32) -> f32 {
        if i >= t.len || t.kind != F32 {
            self.fail();
            return 0.;
        }
        f32::from_bits(self.load(t.base + i))
    }

    #[inline(always)]
    fn read_i(self, t: Tensor, i: u32) -> i64 {
        if i >= t.len {
            self.fail();
            return 0;
        }
        if t.kind == BOOL {
            return self.load(t.base + i) as i64;
        }
        if !t.wide() {
            self.fail();
            return 0;
        }
        let j = t.base + 2 * i;
        // Inputs can begin at odd word offsets, including 64-bit values.
        (self.load(j) as i64) | ((self.load(j + 1) as i64) << 32)
    }

    #[inline(always)]
    fn read_d(self, t: Tensor, i: u32) -> f64 {
        f64::from_bits(self.read_i(t, i) as u64)
    }

    #[inline(always)]
    fn put_f(self, t: Tensor, i: u32, v: f32) {
        if i >= t.len || t.kind != F32 {
            self.fail();
            return;
        }
        self.put(t.base + i, v.to_bits());
    }

    #[inline(always)]
    fn put_i(self, t: Tensor, i: u32, v: i64) {
        if i >= t.len {
            self.fail();
            return;
        }
        if t.kind == BOOL {
            self.put(t.base + i, v as u32);
            return;
        }
        if !t.wide() {
            self.fail();
            return;
        }
        let j = t.base + 2 * i;
        self.put(j, v as u32);
        self.put(j + 1, (v >> 32) as u32);
    }

    #[inline(always)]
    fn put_d(self, t: Tensor, i: u32, v: f64) {
        self.put_i(t, i, v.to_bits() as i64);
    }

    #[inline(always)]
    fn copy_elem(self, to: Tensor, j: u32, src: Tensor, i: u32) {
        if to.kind != src.kind || j >= to.len || i >= src.len {
            self.fail();
            return;
        }
        if src.wide() {
            self.put(to.base + j * 2, self.load(src.base + i * 2));
            self.put(to.base + j * 2 + 1, self.load(src.base + i * 2 + 1));
        } else {
            self.put(to.base + j, self.load(src.base + i));
        }
    }

    #[inline(always)]
    fn scratch(self, words: u32) -> bool {
        if words > self.tmp_len {
            // The host rounds up to a power of two. Encode the largest
            // request without using the bit reserved for the arena.
            if words > 0x2000_0000 {
                self.fail();
            } else {
                self.signal(0x2000_0000 | words.min(0x1fff_ffff));
            }
            return false;
        }
        true
    }

    #[inline(always)]
    fn tmp(self, i: u32) -> u32 {
        if i >= self.tmp_len {
            self.fail();
            return 0;
        }
        unsafe { DeviceAtomicU32::from_ptr(self.temp.add(i as usize)) }.load(Relaxed)
    }

    #[inline(always)]
    fn set_tmp(self, i: u32, value: u32) {
        if i >= self.tmp_len {
            self.fail();
            return;
        }
        unsafe { DeviceAtomicU32::from_ptr(self.temp.add(i as usize)) }.store(value, Relaxed);
    }

    #[inline(always)]
    fn min_tmp(self, i: u32, value: u32) -> u32 {
        if i >= self.tmp_len {
            self.fail();
            return 0;
        }
        unsafe { DeviceAtomicU32::from_ptr(self.temp.add(i as usize)) }.fetch_min(value, Relaxed)
    }

    #[inline(always)]
    fn swap_tmp(self, i: u32, value: u32) -> u32 {
        if i >= self.tmp_len {
            self.fail();
            return 0;
        }
        unsafe { DeviceAtomicU32::from_ptr(self.temp.add(i as usize)) }.swap(value, Relaxed)
    }

    fn prepare(self) {
        self.dispatch(0);
        if self.op <= op::TOPK {
            index::prepare_index(self);
        } else if self.op <= op::SOFTMAX {
            math::prepare_math(self);
        } else if (op::LSTM..=op::RESIZE).contains(&self.op) {
            signal::prepare_signal(self);
        } else {
            ops::prepare_ops(self);
        }
    }

    fn publish(self) {
        let error = self.error();
        if error != 0 {
            if global() == 0 {
                unsafe {
                    *self.output = error;
                }
            }
            return;
        }
        let mut at = 1u32;
        for i in 0..self.op {
            let t = self.tensor(self.word(self.pc + i));
            let words = t.len << (t.wide() as u32);
            if at > 0x7fff_ffff - 11 - words || t.rank > 8 {
                if global() == 0 {
                    unsafe {
                        *self.output = u32::MAX;
                    }
                }
                return;
            }
            let end = at + 11 + words;
            if end <= self.out_len {
                let ptr = unsafe { self.output.add(at as usize) };
                if global() == 0 {
                    unsafe {
                        *ptr = t.kind;
                        *ptr.add(1) = t.rank;
                        *ptr.add(2) = t.len;
                        for d in 0..8 {
                            *ptr.add(3 + d) = t.dims[d];
                        }
                    }
                }
                let mut j = global();
                while j < words {
                    unsafe {
                        *ptr.add(11 + j as usize) = self.load(t.base + j);
                    }
                    j += blocks() * 128;
                }
            }
            at = end;
        }
        if global() == 0 {
            unsafe {
                *self.output = if at > self.out_len {
                    0x8000_0000 | at
                } else {
                    0
                };
            }
        }
    }
}

// Branches surrounding thread-block barriers must be uniform even if
// another block has just reported a bad index.
#[inline(always)]
fn agree(value: bool) -> bool {
    static mut FLAG: SharedArray<u32, 1> = SharedArray::UNINIT;
    let f = unsafe { SharedArray::as_raw_mut_ptr(&raw mut FLAG) };
    thread::sync_threads();
    if lane() == 0 {
        unsafe {
            *f = u32::from(value);
        }
    }
    thread::sync_threads();
    let result = unsafe { *f != 0 };
    thread::sync_threads();
    result
}

#[device]
fn iterate(c: Context) {
    if lane() == 0 {
        c.begin();
        if c.op != op::LOOP || c.inputs() != c.outputs() + 2 {
            c.fail();
        }
    }
    thread::sync_threads();
    if !agree(c.error() == 0) {
        return;
    }
    let c = if c.stage & (1 << 31) != 0 {
        let at = c.stage & 0x7fff_ffff;
        if sampling::sample(c, at) {
            return;
        }
        Context {
            stage: c.word(at),
            ..c
        }
    } else {
        c
    };
    let n = c.inputs();
    let m = c.outputs();
    let ids = c.pc + HEADER + n + m + c.word(c.pc + 3);
    let first = ids + n + n - 1;
    let limit = c.arg(0);
    let initial = c.arg(1);
    let mut condition = 1i64;
    let mut repeat = true;
    let mut bound = 0i64;
    if lane() == 0 {
        if limit.kind != I64
            || limit.len != 1
            || (initial.kind != 0 && (initial.kind != BOOL || initial.len != 1))
        {
            c.fail();
        } else {
            bound = c.read_i(limit, 0);
            repeat = initial.kind == 0 || c.read_i(initial, 0) != 0;
            for j in 0..m {
                c.view(j, c.arg(j + 2));
            }
        }
    }
    let mut step = 0;
    while agree(repeat && step < bound && c.error() == 0) {
        if lane() == 0 {
            let it = c.reserve(Tensor::scalar(I64));
            if it.len > 0 {
                c.put_i(it, 0, step);
            }
            c.store(c.word(ids), it);
            let cond = c.reserve(Tensor::scalar(BOOL));
            if cond.len > 0 {
                c.put_i(cond, 0, condition);
            }
            c.store(c.word(ids + 1), cond);
            for j in 0..m {
                c.store(c.word(ids + j + 2), c.dst(j));
            }
        }
        let mut pc = first;
        for _ in 0..c.stage {
            let body = Context {
                pc,
                op: c.word(pc),
                nested: true,
                stage: 0,
                ..c
            };
            if lane() == 0 && c.error() == 0 {
                body.prepare();
            }
            thread::sync_threads();
            if !agree(c.error() == 0) {
                return;
            }
            if body.op <= op::TOPK {
                index::run_index(body);
            } else if body.op <= op::SOFTMAX {
                math::run_math::<true>(body);
            } else {
                ops::run_ops(body);
            }
            thread::sync_threads();
            if lane() == 0 && c.error() == 0 {
                c.finish(pc);
            }
            pc += HEADER + body.inputs() + body.outputs() + c.word(pc + 3);
        }
        if lane() == 0 && c.error() == 0 {
            let outputs = ids + n;
            let cond = c.tensor(c.word(outputs));
            if cond.kind != BOOL || cond.len != 1 {
                c.fail();
            } else {
                condition = c.read_i(cond, 0);
                if initial.kind != 0 {
                    repeat = condition != 0;
                }
                // Every carried value needs its own reference. A body can
                // return an outer capture or return the same slot twice.
                for j in 0..m {
                    c.view(j, c.tensor(c.word(outputs + 1 + j)));
                }
                // Only local slots own references here. Clear each temporary
                // after releasing it so a repeated slot is released once.
                let first_local = c.word(ids);
                for j in 0..m + 1 {
                    let id = c.word(outputs + j);
                    if id >= first_local {
                        let t = c.tensor(id);
                        if t.base > c.heap() {
                            c.release(t);
                            c.store(id, Tensor::empty());
                        }
                    }
                }
            }
        }
        step += 1;
    }
}

macro_rules! entry {
    ($name:ident, $c:ident, $body:block) => {
        /// # Safety
        /// Launch with the encoded plan, disjoint word-aligned buffers
        /// and their exact word lengths. Commands must refer to validated
        /// locations in code and state. Issue every stage in plan order.
        /// Prepare uses one thread. Recur takes 128, 256, 512 or 1024.
        /// All other kernels take 128 threads per block. A loop or
        /// global prefix calculation uses one block.
        #[kernel]
        pub unsafe fn $name(
            data: *mut u32,
            state: *mut u32,
            code: *const u32,
            temp: *mut u32,
            output: *mut u32,
            pc: u32,
            op: u32,
            stage: u32,
            prev: u32,
            data_len: u32,
            state_len: u32,
            code_len: u32,
            tmp_len: u32,
            out_len: u32,
        ) {
            let $c = Context {
                data,
                state,
                code,
                temp,
                output,
                pc,
                op,
                stage,
                prev,
                data_len,
                state_len,
                code_len,
                tmp_len,
                out_len,
                nested: false,
            };
            $body
        }
    };
}

#[device]
fn prepare_step(c: Context) {
    c.begin();
    if c.error() == 0 {
        if c.stage == u32::MAX && c.tasks() == attention::FUSED {
            // Previous releases still happen in their original order.
            // Never release a stale intermediate from a nonfused replay.
            if c.op != op::MATMUL {
                c.save(0, Tensor::empty());
            }
        } else if c.stage == 0 || c.stage == u32::MAX || !attention::prepare(c) {
            c.prepare();
        }
    }
}
entry!(dyn_prepare, c, {
    if c.stage & 0xC000_0000 == prefix::PREFIX {
        prefix::prepare_prefix(c);
        return;
    }
    prepare_step(c);
});
entry!(dyn_attention, c, {
    if agree(c.error() == 0) {
        if c.tasks() == attention::FUSED {
            attention::compute(c);
        } else {
            math::run_math::<false>(c);
        }
    }
});
entry!(dyn_math, c, {
    if c.tasks() != attention::FUSED && agree(c.error() == 0) {
        math::run_math::<false>(c);
    }
});
entry!(dyn_index, c, {
    if agree(c.error() == 0) {
        index::run_index(c);
    }
});
entry!(dyn_ops, c, {
    if c.tasks() != attention::FUSED {
        ops::run_ops(c);
    }
});
entry!(dyn_recur, c, {
    if agree(c.error() == 0) {
        signal::recur(c);
    }
});
entry!(dyn_convolve, c, {
    if agree(c.error() == 0) {
        conv::convolve(c);
    }
});
entry!(dyn_spectrum, c, {
    if agree(c.error() == 0) {
        signal::spectrum(c);
    }
});
entry!(dyn_resize, c, {
    if agree(c.error() == 0) {
        conv::resize(c);
    }
});
entry!(dyn_iterate, c, {
    iterate(c);
});
entry!(dyn_publish, c, {
    c.publish();
});
