//! Farthest point sampling for a bounded loop. A single block updates
//! the minimum distances and selects the next point in input order.
use super::*;
use cuda_device::float::mul_rn_f32;

// Together the point matrix and nearest distances occupy 32 KiB.
const MATRIX: usize = 6 << 10;
const ROWS: usize = 2 << 10;

// Return the earliest maximum across four warps. A NaN in position zero
// wins the scalar ArgMax scan, and all later NaNs are ignored.
#[device]
fn first_max(score: f32, position: u32) -> u32 {
    static mut SCORES: SharedArray<f32, 4> = SharedArray::UNINIT;
    static mut IDS: SharedArray<u32, 4> = SharedArray::UNINIT;
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let ids = unsafe { SharedArray::as_raw_mut_ptr(&raw mut IDS) };
    let peak = warp::reduce_max_f32(score);
    let mut at = if score == peak { position } else { u32::MAX };
    #[unroll]
    for j in 0..5 {
        at = at.min(warp::shuffle_xor(at, 1 << j));
    }
    // SAFETY: exactly one lane in each of four warps writes its result.
    if warp::lane_id() == 0 {
        let w = (lane() / 32) as usize;
        unsafe {
            *scores.add(w) = peak;
            *ids.add(w) = at;
        }
    }
    thread::sync_threads();
    let mut best = f32::NEG_INFINITY;
    let mut id = u32::MAX;
    #[unroll]
    for j in 0..4 {
        let v = unsafe { *scores.add(j) };
        let p = unsafe { *ids.add(j) };
        if v > best || (v == best && p < id) {
            best = v;
            id = p;
        }
    }
    thread::sync_threads();
    id
}

// Return false to run the ordinary body, including all error handling,
// if this input needs a different layout or exceeds the shared tile.
#[device]
pub(super) fn sample(c: Context, descriptor: u32) -> bool {
    let points = c.tensor(c.word(descriptor + 1));
    let mask_id = c.word(descriptor + 2);
    let mask = c.tensor(mask_id);
    let sentinel = f32::from_bits(c.word(descriptor + 3));
    let limit = c.arg(0);
    let initial = c.arg(1);
    let list = c.arg(2);
    let current = c.arg(3);
    let distances = c.arg(4);
    let n = points.dim(0);
    let d = points.dim(1);
    if points.kind != F32
        || points.rank != 2
        || !index::valid(points)
        || n == 0
        || d == 0
        || n > ROWS as u32
        || points.len > MATRIX as u32
        || distances.kind != F32
        || distances.rank != 1
        || distances.len != n
        || list.kind != I64
        || list.rank != 1
        || current.kind != I64
        || current.rank != 0
        || current.len != 1
        || limit.kind != I64
        || limit.len != 1
        || (initial.kind != 0
            && (initial.kind != BOOL || initial.len != 1 || c.read_i(initial, 0) == 0))
        || (mask_id != 0 && (mask.kind != BOOL || mask.rank != 1 || mask.len != n))
    {
        return false;
    }
    let count = c.read_i(limit, 0);
    let first = c.read_i(current, 0);
    if count <= 0 || count > list.len as i64 || first < 0 || first >= n as i64 {
        return false;
    }

    if lane() == 0 {
        c.alloc(0, list);
        c.alloc(1, current);
        c.alloc(2, distances);
    }
    thread::sync_threads();
    if !agree(c.error() == 0) {
        return true;
    }
    let selected = c.dst(0);
    let out_id = c.dst(1);
    let out_min = c.dst(2);
    let count = count as u32;
    static mut POINTS: SharedArray<f32, MATRIX> = SharedArray::UNINIT;
    static mut MINIMUM: SharedArray<f32, ROWS> = SharedArray::UNINIT;
    let x = unsafe { SharedArray::as_raw_mut_ptr(&raw mut POINTS) };
    let nearest = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MINIMUM) };
    // SAFETY: preparation checked n*d <= MATRIX and n <= ROWS.
    // Every lane owns the same rows throughout the entire loop.
    let mut i = lane();
    while i < points.len {
        unsafe {
            *x.add(i as usize) = c.read_f(points, i);
        }
        i += 128;
    }
    let mut enabled = 0u32;
    i = lane();
    while i < n {
        unsafe {
            *nearest.add(i as usize) = c.read_f(distances, i);
        }
        if mask_id == 0 || c.read_i(mask, i) != 0 {
            enabled |= 1 << (i / 128);
        }
        i += 128;
    }
    // Preserve positions beyond the actual trip count.
    i = count + lane();
    while i < list.len {
        c.put_i(selected, i, c.read_i(list, i));
        i += 128;
    }
    thread::sync_threads();
    let mut next = first as u32;
    for step in 0..count {
        if lane() == 0 {
            c.put_i(selected, step, next as i64);
        }
        let mut best = f32::NEG_INFINITY;
        let mut chosen = u32::MAX;
        i = lane();
        while i < n {
            let mut sum = 0f64;
            // Keep the two FP32 roundings and ordered FP64 ReduceSum.
            // SAFETY: next comes from the checked initial point or a
            // winning row in 0..n. Row zero always supplies a candidate.
            #[unroll(4)]
            for j in 0..d {
                let delta =
                    unsafe { *x.add((i * d + j) as usize) - *x.add((next * d + j) as usize) };
                sum += mul_rn_f32(delta, delta) as f64;
            }
            let distance = unsafe { *nearest.add(i as usize) }.min(sum as f32);
            unsafe {
                *nearest.add(i as usize) = distance;
            }
            let mut v = if enabled & (1 << (i / 128)) != 0 {
                distance
            } else {
                sentinel
            };
            if i == 0 && v.is_nan() {
                v = f32::INFINITY;
            }
            if v > best || (v == best && i < chosen) {
                best = v;
                chosen = i;
            }
            i += 128;
        }
        next = first_max(best, chosen);
        if next >= n {
            c.fail();
            return true;
        }
    }
    if lane() == 0 {
        c.put_i(out_id, 0, next as i64);
    }
    i = lane();
    while i < n {
        c.put_f(out_min, i, unsafe { *nearest.add(i as usize) });
        i += 128;
    }
    true
}
