//! Small attention heads. A block keeps eight rows of probabilities
//! in shared memory, avoiding a pair of full score matrices.
use super::*;
use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32};

pub(super) const FUSED: u32 = 1 << 31;

#[inline(always)]
fn last(c: Context) -> Context {
    Context { pc: c.stage, ..c }
}

#[inline(always)]
fn scale(c: Context) -> Tensor {
    let next = c.pc + HEADER + 3 + c.word(c.pc + 3);
    Context { pc: next, ..c }.arg(1)
}

#[inline(always)]
fn valid(c: Context, t: Tensor) -> bool {
    t.kind == F32
        && t.len != 0
        && t.base <= c.data_len
        && t.len <= c.data_len - t.base
        && index::valid(t)
}

#[device]
pub(super) fn prepare(c: Context) -> bool {
    let q = c.arg(0);
    let k = c.arg(1);
    let s = scale(c);
    let v = last(c).arg(1);
    let rank = q.rank;
    if rank < 2
        || k.rank != rank
        || v.rank != rank
        || s.rank > rank
        || s.len != 1
        || !valid(c, q)
        || !valid(c, k)
        || !valid(c, v)
        || !valid(c, s)
    {
        return false;
    }
    for i in 0..rank - 2 {
        if q.dim(i) != k.dim(i) || q.dim(i) != v.dim(i) {
            return false;
        }
    }
    let depth = q.dim(rank - 1);
    let keys = k.dim(rank - 1);
    let cols = v.dim(rank - 1);
    if depth > 64
        || cols > 64
        || !(128..=1024).contains(&keys)
        || k.dim(rank - 2) != depth
        || v.dim(rank - 2) != keys
        || q.len / depth > LIMIT / keys
    {
        return false;
    }
    let mut y = q;
    y.set(rank - 1, cols);
    last(c).alloc(0, y);
    c.save(0, Tensor::empty());
    c.dispatch(FUSED);
    true
}

#[device]
pub(super) fn compute(c: Context) {
    use cuda_device::vector::F32x4;
    static mut SCORES: SharedArray<F32x4, 2048> = SharedArray::UNINIT;
    let vectors = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let scores = vectors.cast::<f32>();
    let q = c.arg(0);
    let k = c.arg(1);
    let v = last(c).arg(1);
    let y = last(c).dst(0);
    let scale = c.read_f(scale(c), 0);
    let rows = q.dim(q.rank - 2);
    let depth = q.dim(q.rank - 1);
    let keys = k.dim(k.rank - 1);
    let cols = v.dim(v.rank - 1);
    let per_head = rows.div_ceil(8);
    let groups = q.len / (rows * depth);
    let tid = lane();
    let r = tid / 32;
    let col = tid % 32;
    // SAFETY: prepare checked nonempty contiguous spans and matching
    // batch dimensions. Each head covers rows*depth, depth*keys and
    // keys*cols elements in the three input views, separate from the output. The
    // result has rows*cols elements, written once per active row/lane.
    let qptr = unsafe { c.data.add(q.base as usize).cast::<f32>() };
    let kptr = unsafe { c.data.add(k.base as usize).cast::<f32>() };
    let vptr = unsafe { c.data.add(v.base as usize).cast::<f32>() };
    let mut tile = block();
    while tile < groups * per_head {
        let head = tile / per_head;
        let row = tile % per_head * 8;
        let first = head * rows + row;
        let mut offsets = [0u32; 8];
        #[unroll]
        for a in 0..8 {
            offsets[a] = (head * rows + (row + a as u32).min(rows - 1)) * depth;
        }
        let mut dots = [[0.0f32; 8]; 8];
        #[unroll(2)]
        for d in 0..depth {
            let mut query = [0.0f32; 8];
            #[unroll]
            for a in 0..8 {
                query[a] = unsafe { *qptr.add((offsets[a] + d) as usize) };
            }
            #[unroll]
            for b in 0..8 {
                let key = tid + b as u32 * 128;
                let x = if key < keys {
                    unsafe { *kptr.add(((head * depth + d) * keys + key) as usize) }
                } else {
                    0.
                };
                #[unroll]
                for a in 0..8 {
                    dots[a][b] = fma_rn_f32(query[a], x, dots[a][b]);
                }
            }
        }
        // Retire this block's previous probability reads before overwriting them.
        thread::sync_threads();
        // Each warp normalizes its own rows. A lane owns the same four
        // eight-element partials as lanes i, i+32, i+64 and i+96 of
        // the general softmax. Keep the original addition order.
        #[unroll]
        for a in 0..8 {
            #[unroll]
            for b in 0..8 {
                let z = dots[a][b];
                let score = mul_rn_f32(
                    if rows < 8 || depth < 8 || depth % 8 == 0 {
                        z
                    } else {
                        add_rn_f32(z, 0.)
                    },
                    scale,
                );
                let key = b * 128 + tid as usize;
                unsafe {
                    *scores.add(a * 1024 + key) = if key < keys as usize {
                        score
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
        }
        thread::sync_threads();
        for slab in 0..2 {
            let base = (4 * slab + r as usize) * 1024 + col as usize;
            let mut logits = [0.0f32; 32];
            let mut top = f32::NEG_INFINITY;
            #[unroll]
            for i in 0..32 {
                logits[i] = unsafe { *scores.add(base + i * 32) };
                top = top.max(logits[i]);
            }
            let center = warp::reduce_max_f32(top);
            let mut part = [0.0f32; 4];
            #[unroll]
            for i in 0..32 {
                let weight = crate::exp(logits[i] - center);
                logits[i] = weight;
                if col as usize + i * 32 < keys as usize {
                    part[i % 4] += weight;
                }
            }
            let denom = warp::reduce_sum_f32((part[0] + part[2]) + (part[1] + part[3]));
            #[unroll]
            for i in 0..32 {
                unsafe {
                    *scores.add(base + i * 32) = div_rn_f32(logits[i], denom);
                }
            }
        }
        thread::sync_threads();
        // Each value is shared by adjacent query rows. Retain the
        // original increasing key order independently for both sums.
        let pair = tid / 32 * 2;
        let mut x = tid % 32;
        while x < cols && row + pair < rows {
            let mut u = 0.0;
            let mut v = 0.0;
            let at = (pair * 1024) as usize;
            let mut j = 0;
            while j + 16 <= keys {
                #[unroll]
                for part in 0..4 {
                    let i = j + part as u32 * 4;
                    let a = (at + i as usize) / 4;
                    // Shared storage and every 1024-word row have 16-byte alignment.
                    let p = unsafe { (*vectors.add(a)).0 };
                    let q = unsafe { (*vectors.add(a + 256)).0 };
                    #[unroll]
                    for d in 0..4 {
                        let w = unsafe {
                            *vptr.add(((head * keys + i + d as u32) * cols + x) as usize)
                        };
                        u = fma_rn_f32(p[d], w, u);
                        v = fma_rn_f32(q[d], w, v);
                    }
                }
                j += 16;
            }
            while j < keys {
                let w = unsafe { *vptr.add(((head * keys + j) * cols + x) as usize) };
                let p = unsafe { *scores.add(at + j as usize) };
                let q = unsafe { *scores.add(at + 1024 + j as usize) };
                u = fma_rn_f32(p, w, u);
                v = fma_rn_f32(q, w, v);
                j += 1;
            }
            if rows >= 8 && cols >= 8 && keys % 8 != 0 {
                u = add_rn_f32(u, 0.);
                v = add_rn_f32(v, 0.);
            }
            c.put_f(y, (first + pair) * cols + x, u);
            if row + pair + 1 < rows {
                c.put_f(y, (first + pair + 1) * cols + x, v);
            }
            x += 32;
        }
        tile += blocks();
    }
}
