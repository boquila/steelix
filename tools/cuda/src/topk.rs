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

// Select two bits per scan. Stop as soon as the candidates fit in
// shared memory, then sort their exact keys without rereading the row.
#[cuda_device::device]
unsafe fn compact(
    x: *const f32,
    dst: *mut f32,
    width: u32,
    k: u32,
    counts: *mut u32,
    keys: *mut u64,
) {
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let warp_id = (tid / 32) as usize;
    let items = (width + 255 - tid) / 256;
    let mut cutoff = 0u64;
    let mut size = width;
    let mut offset = tid;
    let mut bit = 1u64 << 55;
    while size > 512 {
        let low = cutoff | bit;
        let mid = cutoff | (bit << 1);
        let high = mid | bit;
        // A whole row has at most 65535 elements, so additions and
        // prefix subtraction cannot carry or borrow between halves.
        let (mut pair, mut last) = (0u32, 0u32);
        #[unroll(4)]
        for t in 0..items {
            let j = tid + 256 * t;
            let v = key(unsafe { *x.add(j as usize) }, j);
            pair += (v >= low) as u32 | (((v >= mid) as u32) << 16);
            last += (v >= high) as u32;
        }
        let (mut a, mut b) = (pair, last);
        #[unroll]
        for i in 0..5 {
            let p = warp::shuffle_up(a, 1 << i);
            let q = warp::shuffle_up(b, 1 << i);
            if lane >= 1 << i {
                a += p;
                b += q;
            }
        }
        if lane == 31 {
            unsafe {
                *counts.add(2 * warp_id) = a;
                *counts.add(2 * warp_id + 1) = b;
            }
        }
        thread::sync_threads();
        let (mut first, mut end) = (a - pair, b - last);
        let (mut total, mut top) = (0u32, 0u32);
        #[unroll]
        for i in 0..8 {
            let p = unsafe { *counts.add(2 * i) };
            let q = unsafe { *counts.add(2 * i + 1) };
            total += p;
            top += q;
            if i < warp_id {
                first += p;
                end += q;
            }
        }
        thread::sync_threads();
        if top >= k {
            (cutoff, size, offset) = (high, top, end);
        } else if total >> 16 >= k {
            (cutoff, size, offset) = (mid, total >> 16, first >> 16);
        } else if total & 65535 >= k {
            (cutoff, size, offset) = (low, total & 65535, first & 65535);
        }
        // The last digit leaves exactly k unique keys, even for equal scores.
        if bit == 1 << 25 {
            // After the score, all legal keys have 9 one bits followed
            // by the inverted 16-bit index. Skip those fixed digits.
            cutoff |= 0x01ff_0000;
            bit = 1 << 14;
        } else {
            bit >>= 2;
        }
    }
    // With no selection scan, width <= 512 and lane t owns t and t+256.
    // Otherwise the last prefix gives each lane a disjoint range below size.
    for t in 0..items {
        let j = tid + 256 * t;
        let value = key(unsafe { *x.add(j as usize) }, j);
        if cutoff == 0 {
            unsafe { *keys.add(j as usize) = value };
        } else if value >= cutoff {
            unsafe { *keys.add(offset as usize) = value };
            offset += 1;
        }
    }
    thread::sync_threads();

    // At most 256 disjoint pairs, with the winner always sent left.
    let mut run = 1;
    while run < size {
        let mut step = run;
        while step > 0 {
            let mask = if step == run { 2 * run - 1 } else { step };
            let left = tid + (tid & !(step - 1));
            let right = left ^ mask;
            if right < size {
                unsafe {
                    let a = *keys.add(left as usize);
                    let b = *keys.add(right as usize);
                    *keys.add(left as usize) = a.max(b);
                    *keys.add(right as usize) = a.min(b);
                }
            }
            thread::sync_threads();
            step >>= 1;
        }
        run *= 2;
    }
    let mut i = tid;
    while i < k {
        let v = unsafe { *keys.add(i as usize) };
        unsafe { *dst.add(i as usize) = (0x01ff_ffff - (v as u32 & 0x01ff_ffff)) as f32 };
        i += 256;
    }
}

/// # Safety
/// Launch one 256-thread block per row. The disjoint input and output
/// contain rows * width and rows * k floats, each at most 2^28 elements.
/// Require 0 < k <= width <= 2^24 + 1.
#[kernel]
pub unsafe fn topk(x: *const f32, dst: *mut f32, width: u32, k: u32) {
    static mut COUNTS: SharedArray<u32, 16> = SharedArray::UNINIT;
    let counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let row = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let x = unsafe { x.add((row * width) as usize) };
    let dst = unsafe { dst.add((row * k) as usize) };

    if (128..=512).contains(&k) && width <= 65535 {
        static mut KEYS: SharedArray<u64, 512> = SharedArray::UNINIT;
        let keys = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
        // SAFETY: compact handles one row within the two verified buffers.
        unsafe { compact(x, dst, width, k, counts, keys) };
        return;
    }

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
