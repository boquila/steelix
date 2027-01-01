//! Read the importer's packed tables directly, including partial panels.
use crate::index;
use cuda_device::{
    atomic::{AtomicOrdering, DeviceAtomicU32},
    convert::{cvt_f32x2_bf16x2, cvt_f32x2_f16x2},
    float::fma_rn_f32,
    kernel,
};

#[inline(always)]
fn pair(word: u32, fp16: u32) -> (f32, f32) {
    if fp16 == 1 {
        cvt_f32x2_f16x2(word)
    } else {
        cvt_f32x2_bf16x2(word)
    }
}

/// # Safety
/// Launch one thread per output. The checked table has width rows of
/// inner elements, packed as 32-row panels (0 BF16, 1 FP16) or groups
/// of four bytes (2 unsigned, 3 signed). ids has len / inner values.
/// The shared error flag is a separate aligned device word.
#[kernel]
pub unsafe fn packed_gather(
    table: *const u32,
    ids: *const f32,
    dst: *mut f32,
    error: *mut u32,
    len: u32,
    width: u32,
    inner: u32,
    format: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let value = unsafe { *ids.add((i / inner) as usize) };
    let raw = value as i32;
    let row = (if raw < 0 { raw + width as i32 } else { raw }) as u32;
    let col = i % inner;
    let result = if value != raw as f32 || row >= width {
        unsafe { DeviceAtomicU32::from_ptr(error) }.store(1, AtomicOrdering::Relaxed);
        0.0
    } else if format < 2 {
        let addr = (row / 32 * inner + col) * 16 + row % 16;
        let (lo, hi) = pair(unsafe { *table.add(addr as usize) }, format);
        if row & 16 == 0 { lo } else { hi }
    } else {
        let word = unsafe { *table.add(((row * inner + col) / 4) as usize) };
        let byte = (word >> (col % 4 * 8)) as u8;
        if format == 3 {
            byte as i8 as f32
        } else {
            byte as f32
        }
    };
    unsafe { *dst.add(i as usize) = result };
}

/// # Safety
/// Launch 16 threads per 32-column panel for each of m rows. Input holds
/// m * k floats, the table holds ceil(n / 32) * k * 16 words and the
/// disjoint output holds m * n floats. All dimensions are positive.
#[kernel]
pub unsafe fn half_projection(
    x: *const f32,
    table: *const u32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    fp16: u32,
) {
    let i = index();
    let panels = n.div_ceil(32);
    let row = i / 16 / panels;
    let panel = i / 16 % panels;
    let col = panel * 32 + i % 16;
    if row >= m || col >= n {
        return;
    }
    // One word supplies columns 16 apart. Accumulate in FP32 in K order.
    let mut a = 0.0;
    let mut b = 0.0;
    for j in 0..k {
        let v = unsafe { *x.add((row * k + j) as usize) };
        let addr = (panel * k + j) * 16 + i % 16;
        let (lo, hi) = pair(unsafe { *table.add(addr as usize) }, fp16);
        a = fma_rn_f32(v, lo, a);
        b = fma_rn_f32(v, hi, b);
    }
    unsafe { *dst.add((row * n + col) as usize) = a };
    if col + 16 < n {
        unsafe { *dst.add((row * n + col + 16) as usize) = b };
    }
}
