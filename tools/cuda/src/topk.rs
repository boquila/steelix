//! Last-axis TopK. GatherElements reads the selected values separately.
use cuda_device::{SharedArray, kernel, thread, warp};

// An unsigned comparison orders scores, then favors the smaller column.
// As on CPU, NaNs tie with negative infinity and both zeros compare equal.
// A legal column can be exactly 2^24, so reserve 25 low bits for it.
#[inline(always)]
fn key(v: f32, j: u32) -> u64 {
    let bits = if v.is_nan() {
        f32::NEG_INFINITY.to_bits()
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    };
    let score = if bits >> 31 == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    };
    ((score as u64) << 25) | (0x01ff_ffff - j) as u64
}

/// # Safety
/// Launch one 256-thread block per row. The disjoint input and output
/// contain rows * width and rows * k floats, each at most 2^28 elements.
/// Require 0 < k <= width <= 2^24 + 1.
#[kernel]
pub unsafe fn topk(x: *const f32, dst: *mut f32, width: u32, k: u32) {
    static mut COUNTS: SharedArray<u32, 8> = SharedArray::UNINIT;
    let counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let row = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let x = unsafe { x.add((row * width) as usize) };
    let dst = unsafe { dst.add((row * k) as usize) };

    // Find a threshold admitting exactly k distinct keys. The final
    // population scan also gives each lane a disjoint range in the output.
    let mut cutoff = 0u64;
    let mut bit = 1u64 << 56;
    let mut offset = 0;
    while bit != 0 && k != width {
        let trial = cutoff | bit;
        let mut count = 0u32;
        let mut j = tid;
        while j < width {
            count += (key(unsafe { *x.add(j as usize) }, j) >= trial) as u32;
            j += 256;
        }
        let mut sum = count;
        #[unroll]
        for i in 0..5 {
            let prev = warp::shuffle_up(sum, 1 << i);
            if lane >= 1 << i {
                sum += prev;
            }
        }
        if lane == 31 {
            unsafe { *counts.add((tid / 32) as usize) = sum };
        }
        thread::sync_threads();
        let mut total = 0;
        offset = sum - count;
        #[unroll]
        for i in 0..8 {
            let n = unsafe { *counts.add(i) };
            total += n;
            if i < (tid / 32) as usize {
                offset += n;
            }
        }
        thread::sync_threads();
        if total >= k {
            cutoff = trial;
        }
        if total == k {
            break;
        }
        bit >>= 1;
    }

    let mut j = tid;
    while j < width {
        if k == width {
            unsafe { *dst.add(j as usize) = j as f32 };
        } else if key(unsafe { *x.add(j as usize) }, j) >= cutoff {
            unsafe { *dst.add(offset as usize) = j as f32 };
            offset += 1;
        }
        j += 256;
    }
    thread::sync_threads();

    // Merge descending runs by comparing mirrored pairs first, then
    // halving the distance. Every exchange sends the winner left, so
    // omitting padding after the last partial run is safe.
    let mut run = 1;
    while run < k {
        let mut step = run;
        while step > 0 {
            let mask = if step == run { 2 * run - 1 } else { step };
            let mut pair = tid;
            while pair < k {
                let left = pair + (pair & !(step - 1));
                let right = left ^ mask;
                if right < k {
                    unsafe {
                        let a = *dst.add(left as usize) as u32;
                        let b = *dst.add(right as usize) as u32;
                        if key(*x.add(b as usize), b) > key(*x.add(a as usize), a) {
                            *dst.add(left as usize) = b as f32;
                            *dst.add(right as usize) = a as f32;
                        }
                    }
                }
                pair += 256;
            }
            thread::sync_threads();
            step >>= 1;
        }
        run *= 2;
    }
}
