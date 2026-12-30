//! FP32 activations times losslessly packed constants.
use cuda_device::{
    SharedArray,
    convert::{cvt_bf16x2_f32, cvt_f32x2_bf16x2, cvt_rz_bf16x2_f32},
    device, float, kernel, thread,
    vector::{F32x4, U32x4},
    warp,
    wmma::{mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16},
};

use crate::gelu;

const WARPS: u32 = 4;
pub mod checked;
use checked::{CENTER, HIGH_SCALE, LOW_SCALE, restore, split_half};

// The storage format and number of MMA terms are fixed at compile time.
const BF16: u32 = 0;
const TWO_TERM: u32 = 1;
const RESTORE_BF16: u32 = 2;

// Truncate once so that even a finite input near f32::MAX has a finite
// leading component. Round both residuals to nearest. The final residual
// can underflow for values near the lower limit of BF16.
#[inline(always)]
fn split(x: f32, y: f32) -> (u32, u32, u32) {
    let high = cvt_rz_bf16x2_f32(x, y);
    let (a, b) = cvt_f32x2_bf16x2(high);
    // Keep an infinite leading term intact. Subtracting it from itself
    // would introduce a spurious NaN into both residual products.
    let dx = if x.is_finite() { x - a } else { 0. };
    let dy = if y.is_finite() { y - b } else { 0. };
    let mid = cvt_bf16x2_f32(dx, dy);
    let (c, d) = cvt_f32x2_bf16x2(mid);
    let low = cvt_bf16x2_f32(dx - c, dy - d);
    (high, mid, low)
}

/// Compare each row with its immediate predecessor. A whole 16-row panel
/// can reuse the previous panel's final result only when no word changes.
/// Four blocks check four rows each, including signed zeros and NaN bits.
///
/// # Safety
/// Launch m / 4 blocks of 128 threads. A holds one m by k matrix, flags
/// holds m / 16 u32 entries, both disjoint and aligned to 16 bytes. Positive
/// m and k must be multiples of 16 and 128, with m * k <= 2^28.
#[kernel]
pub unsafe fn panel_changes(a: *const u32, flags: *mut u32, k: u32) {
    static mut DIFFS: SharedArray<u32, 4> = SharedArray::UNINIT;
    let block = thread::blockIdx_x();
    // Four disjoint bytes form one aligned flag word for the reader.
    let flags = flags.cast::<u8>();
    let tid = thread::threadIdx_x();
    // Bound a representative's output work to eight consecutive panels.
    if block % 32 < 4 {
        if tid == 0 {
            unsafe { *flags.add(block as usize) = 1 };
        }
        return;
    }
    // A group changes if any of its four rows differs from the
    // preceding group's final row. Read that reference only once.
    let width = k / 4;
    let first = block * k + tid;
    let ptr = a.cast::<U32x4>();
    let mut diff = 0u32;
    let mut col = tid;
    while col < width {
        let pos = first + (col - tid);
        let prev = unsafe { *ptr.add((pos - width) as usize) };
        #[unroll]
        for i in 0..4u32 {
            let row = unsafe { *ptr.add((pos + i * width) as usize) };
            #[unroll]
            for c in 0..4 {
                diff |= row.0[c] ^ prev.0[c];
            }
        }
        col += 128;
    }
    let changed = warp::any(diff != 0);
    let partial = unsafe { SharedArray::as_raw_mut_ptr(&raw mut DIFFS) };
    if warp::lane_id() == 0 {
        unsafe { *partial.add((tid / 32) as usize) = changed as u32 };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut flag = 0u32;
        #[unroll]
        for j in 0..4 {
            flag |= unsafe { *partial.add(j) };
        }
        unsafe { *flags.add(block as usize) = flag as u8 };
    }
}

#[inline(always)]
unsafe fn starts(flags: *const u32, tile: u32) -> bool {
    unsafe { *flags.add(tile as usize) != 0 }
}

/// Four warps split the reduction of a 16 by 32 output tile. The two
/// residual products have their own FP32 accumulator to preserve low bits.
///
/// # Safety
/// SM80+, 128 threads, ceil(m/16) * (n/32) blocks. Positive
/// dimensions, k divisible by 128 and n divisible by 32. Arrays have
/// 16-byte alignment, disjoint output and at most 2^28 logical elements
/// apiece. A and output contain m*k and m*n row-major floats.
/// B contains k/2*n words. Pack adjacent K rows at the same column
/// into one word, with the earlier BF16 in its low half. Only pack finite
/// constants exactly representable in BF16. When reuse != 0, m must be
/// divisible by 16. A zero flag certifies equal input rows. A scan
/// can also cover outputs of deterministic operations on the same rows.
/// Otherwise flags is an unused read-only pointer.
#[kernel]
pub unsafe fn matmul_panels(
    a: *const f32,
    b: *const u32,
    flags: *const u32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    reuse: u32,
) {
    let block = thread::blockIdx_x();
    let across = n / 32;
    let tile = block / across;
    let col = block % across * 32;
    unsafe {
        project::<false, 4, false, BF16>(
            a, b, flags, dst, m, k, n, reuse, tile, col, a, a, 0, b, 1., 0.,
        )
    };
}

/// Combine independent products of the same left matrix. Adjacent blocks
/// traverse all the projections of a row tile before starting the next tile.
///
/// # Safety
/// Same dimensions, alignment, reuse and buffer conditions as [`matmul_panels`]
/// for each product with its own n. Outputs must be disjoint from all other
/// buffers. Use n2 = 0 for a pair, in which case b2 and d2 are ignored.
/// Launch ceil(m/16) * ((n0+n1+n2)/32) blocks of 128 threads.
#[kernel]
pub unsafe fn matmul_panels_group(
    a: *const f32,
    flags: *const u32,
    b0: *const u32,
    b1: *const u32,
    b2: *const u32,
    d0: *mut f32,
    d1: *mut f32,
    d2: *mut f32,
    m: u32,
    k: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    reuse: u32,
) {
    let block = thread::blockIdx_x();
    let across = (n0 + n1 + n2) / 32;
    let tile = block / across;
    let col = block % across * 32;
    // Projection boundaries are whole 32-column tiles, so this selection
    // is uniform across a block and each product keeps its original stride.
    let (b, dst, n, local) = if col < n0 {
        (b0, d0, n0, col)
    } else if col < n0 + n1 {
        (b1, d1, n1, col - n0)
    } else {
        (b2, d2, n2, col - n0 - n1)
    };
    unsafe {
        project::<false, 4, false, BF16>(
            a, b, flags, dst, m, k, n, reuse, tile, local, a, a, 0, b, 1., 0.,
        )
    };
}

/// Keep the final FP32 bias and activation or residual in registers.
///
/// # Safety
/// Same launch, storage and alignment as matmul_panels. Bias holds n
/// elements. The low five bits of post are 15 or 17 for GELU or 0 to add
/// an m*n residual. Bits 5 and 6 put bias and residual on the left.
/// All read-only operands are disjoint from the destination.
#[kernel]
pub unsafe fn matmul_panels_post(
    a: *const f32,
    b: *const u32,
    flags: *const u32,
    bias: *const f32,
    skip: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    reuse: u32,
    post: u32,
) {
    let block = thread::blockIdx_x();
    let across = n / 32;
    let tile = block / across;
    let col = block % across * 32;
    unsafe {
        project::<true, 4, false, BF16>(
            a, b, flags, dst, m, k, n, reuse, tile, col, bias, skip, post, b, 1., 0.,
        )
    };
}

/// Reuse each input across eight fragments without comparing adjacent rows.
///
/// # Safety
/// Same buffers and dimensions as matmul_panels_post without reuse, with
/// n divisible by 64. Post 5 skips both bias and activation. Launch
/// ceil(m/16) * (n/64) blocks of 128 threads.
#[kernel]
#[cuda_device::launch_bounds(128, 4)]
pub unsafe fn matmul_panels_wide(
    a: *const f32,
    b: *const u32,
    bias: *const f32,
    skip: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    post: u32,
) {
    let block = thread::blockIdx_x();
    let across = n / 64;
    let tile = block / across;
    let col = block % across * 64;
    unsafe {
        project::<true, 8, false, BF16>(
            a,
            b,
            a.cast(),
            dst,
            m,
            k,
            n,
            0,
            tile,
            col,
            bias,
            skip,
            post,
            b,
            1.,
            0.,
        )
    };
}

/// Both matrices use the ordinary packed k/2 by n format. The first
/// supplies the GELU input. Each output row retains all three MMA terms.
///
/// # Safety
/// SM80+, 128 threads, ceil(m/16) * (n/32) blocks. Positive dimensions,
/// k divisible by 128 and n by 32. The 16-byte aligned, row-major inputs
/// and disjoint output hold at most 2^28 logical floats apiece.
/// With reuse, m is divisible by 16 and flags are panel_changes for A
/// or a certified source. Only active 16-row panels are written. The
/// sole reader must be a packed product using exactly the same flags.
#[kernel]
#[cuda_device::launch_bounds(128, 4)]
pub unsafe fn matmul_gate_wide(
    a: *const f32,
    b: *const u32,
    flags: *const u32,
    other: *const u32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    reuse: u32,
) {
    let block = thread::blockIdx_x();
    let across = n / 32;
    let tile = block / across;
    let col = block % across * 32;
    unsafe {
        project::<false, 8, true, BF16>(
            a, b, flags, dst, m, k, n, reuse, tile, col, a, a, 0, other, 1., 0.,
        )
    };
}

// The residual may vary even when adjacent input rows are equal.
// Apply the tail separately at every output address, never to the
// representative row used for subsequent panels.
#[device]
unsafe fn finish(
    mut result: [f32; 4],
    bias: *const f32,
    skip: *const f32,
    channel: u32,
    out: u32,
    post: u32,
) -> F32x4 {
    let b = unsafe { *bias.add(channel as usize).cast::<F32x4>() };
    #[unroll]
    for j in 0..4 {
        result[j] = if post & 32 != 0 {
            float::add_rn_f32(b.0[j], result[j])
        } else {
            float::add_rn_f32(result[j], b.0[j])
        };
    }
    if post & 31 == 0 {
        let v = unsafe { *skip.add(out as usize).cast::<F32x4>() };
        #[unroll]
        for j in 0..4 {
            result[j] = if post & 64 != 0 {
                float::add_rn_f32(v.0[j], result[j])
            } else {
                float::add_rn_f32(result[j], v.0[j])
            };
        }
    } else {
        #[unroll]
        for j in 0..4 {
            result[j] = gelu(result[j], post & 31);
        }
    }
    F32x4(result)
}

// Four or eight interleaved fragments share the same four-warp reduction.
#[device]
unsafe fn project<const POST: bool, const FRAGMENTS: usize, const GATE: bool, const MODE: u32>(
    a: *const f32,
    b: *const u32,
    flags: *const u32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    reuse: u32,
    tile: u32,
    col: u32,
    bias: *const f32,
    skip: *const f32,
    post: u32,
    other: *const u32,
    inverse: f32,
    ceiling: f32,
) -> bool {
    let sums = if FRAGMENTS == 4 {
        static mut NARROW: SharedArray<F32x4, 512> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut NARROW) }
    } else {
        static mut WIDE: SharedArray<F32x4, 1024> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut WIDE) }
    };
    let down = m.div_ceil(16);
    if (FRAGMENTS == 4 || GATE) && reuse != 0 && !unsafe { starts(flags, tile) } {
        return true;
    }
    let warp = thread::threadIdx_x() / 32;
    let lane = warp::lane_id();
    let group = lane / 4;
    let sub = lane % 4;
    let row = tile * 16 + group;
    let first = warp * 16 + sub * 4;
    let top = row.min(m - 1) * k + first;
    let bottom = (row + 8).min(m - 1) * k + first;
    let panel = first / 2 * n + col + group * 4;
    let mut main = [[0.0f32; 4]; FRAGMENTS];
    let mut carry = [[0.0f32; 4]; FRAGMENTS];
    // Limit the live weight and accumulator registers on the wider tile.
    #[unroll(16 / FRAGMENTS as u32)]
    for step in 0..k / (WARPS * 32) {
        // Stage two independent 16-wide slices before dependent arithmetic.
        // Both A and B apply the same permutation within the K slice.
        let mut lhs = [[[0.0f32; 4]; 2]; 2];
        let mut rhs = [[[0u32; 4]; 4]; 2];
        #[unroll]
        for i in 0..2 {
            let p = (step * 2 + i as u32) * WARPS * 16;
            let q = panel + p / 2 * n;
            unsafe {
                lhs[i][0] = (*a.add((top + p) as usize).cast::<F32x4>()).0;
                lhs[i][1] = (*a.add((bottom + p) as usize).cast::<F32x4>()).0;
                rhs[i][0] = (*b.add(q as usize).cast::<U32x4>()).0;
                rhs[i][1] = (*b.add((q + n) as usize).cast::<U32x4>()).0;
                if GATE {
                    rhs[i][2] = (*other.add(q as usize).cast::<U32x4>()).0;
                    rhs[i][3] = (*other.add((q + n) as usize).cast::<U32x4>()).0;
                } else if FRAGMENTS == 8 {
                    rhs[i][2] = (*b.add((q + 32) as usize).cast::<U32x4>()).0;
                    rhs[i][3] = (*b.add((q + n + 32) as usize).cast::<U32x4>()).0;
                }
            }
        }
        #[unroll]
        for i in 0..2 {
            let mut hi = [0u32; 4];
            let mut mid = [0u32; 4];
            let mut lo = [0u32; 4];
            #[unroll]
            for j in 0..4 {
                let v = lhs[i][j % 2];
                let p = j / 2 * 2;
                if MODE == TWO_TERM {
                    (hi[j], lo[j]) = split_half(v[p], v[p + 1]);
                } else {
                    (hi[j], mid[j], lo[j]) = split(v[p], v[p + 1]);
                }
            }
            #[unroll]
            for c in 0..FRAGMENTS {
                let j = c / 4 * 2;
                let w = [rhs[i][j][c % 4], rhs[i][j + 1][c % 4]];
                unsafe {
                    if MODE == TWO_TERM {
                        main[c] = mma_m16n8k16_f32_f16(main[c], hi, w);
                        carry[c] = mma_m16n8k16_f32_f16(carry[c], lo, w);
                    } else {
                        let w = if MODE == RESTORE_BF16 {
                            [restore(w[0], inverse), restore(w[1], inverse)]
                        } else {
                            w
                        };
                        main[c] = mma_m16n8k16_f32_bf16(main[c], hi, w);
                        let small = mma_m16n8k16_f32_bf16(carry[c], lo, w);
                        carry[c] = mma_m16n8k16_f32_bf16(small, mid, w);
                    }
                }
            }
        }
    }

    // Pack four adjacent channels per store in each 32-column stripe.
    let mut peaks = [0.0f32; 4];
    let stride = FRAGMENTS as u32 * 32;
    #[unroll]
    for j in 0..FRAGMENTS {
        let mut partial = [0.0f32; 4];
        #[unroll]
        for c in 0..4 {
            let t = j / 4 * 4 + c;
            let base = main[t][j % 4];
            let residual = carry[t][j % 4];
            partial[c] = if MODE == TWO_TERM {
                base + float::fma_rn_f32(base, CENTER, residual * (HIGH_SCALE / LOW_SCALE))
            } else {
                base + residual
            };
            if MODE == TWO_TERM {
                peaks[c] = peaks[c].max(partial[c].abs());
            }
        }
        let pos = warp * stride + j as u32 * 32 + lane;
        unsafe { *sums.add(pos as usize) = F32x4(partial) };
    }
    if MODE == TWO_TERM {
        // Vote while publishing the partials. Every thread makes the same
        // decision and a rejected tile has not touched the destination.
        static mut REJECT: SharedArray<U32x4, 1> = SharedArray::UNINIT;
        let flags = unsafe { SharedArray::as_raw_mut_ptr(&raw mut REJECT) };
        let peak = peaks[0].max(peaks[1]).max(peaks[2].max(peaks[3]));
        let reject = warp::any(peak > ceiling);
        if lane == 0 {
            unsafe { *flags.cast::<u32>().add(warp as usize) = reject as u32 };
        }
        thread::sync_threads();
        let v = unsafe { *flags }.0;
        if (v[0] | v[1] | v[2] | v[3]) != 0 {
            return false;
        }
    } else {
        thread::sync_threads();
    }
    let r = row + warp / 2 * 8;
    if r < m {
        let mut gate = [0.0; 4];
        for stripe in 0..FRAGMENTS as u32 / 4 {
            let mut result = [0.0f32; 4];
            #[unroll]
            for w in 0..WARPS {
                let pos = w * stride + stripe * 128 + warp * 32 + lane;
                let partial = unsafe { *sums.add(pos as usize) };
                #[unroll]
                for c in 0..4 {
                    result[c] += partial.0[c];
                }
            }
            if MODE == TWO_TERM {
                #[unroll]
                for c in 0..4 {
                    result[c] *= inverse * (1. / HIGH_SCALE);
                }
            }
            if GATE {
                if stripe == 0 {
                    gate = result;
                    continue;
                }
                #[unroll]
                for c in 0..4 {
                    result[c] = float::mul_rn_f32(gelu(gate[c], 16), result[c]);
                }
            }
            let channel = col + if GATE { 0 } else { stripe * 32 } + sub * 8 + warp % 2 * 4;
            let mut out = r * n + channel;
            let mut next = tile + 1;
            loop {
                let value = if POST && (FRAGMENTS == 4 || post != 5) {
                    unsafe { finish(result, bias, skip, channel, out, post) }
                } else {
                    F32x4(result)
                };
                unsafe { *dst.add(out as usize).cast::<F32x4>() = value };
                if FRAGMENTS == 8 || reuse == 0 || next >= down || unsafe { starts(flags, next) } {
                    break;
                }
                // Broadcast the last row, even when this panel starts
                // with distinct inputs. The following panels are constant.
                if next == tile + 1 {
                    result = [0.; 4];
                    #[unroll]
                    for w in 0..WARPS {
                        let pos = w * 128 + (2 + warp % 2) * 32 + 28 + sub;
                        let partial = unsafe { *sums.add(pos as usize) };
                        #[unroll]
                        for c in 0..4 {
                            result[c] += partial.0[c];
                        }
                    }
                }
                next += 1;
                out += 16 * n;
            }
        }
    }
    true
}
