//! Double-buffered FP32 convolution over NHWC images.
use crate::activate;
use cuda_device::{
    SharedArray, device,
    float::fma_rn_f32,
    kernel, thread,
    vector::{F32x2, F32x4},
};

/// # Safety
/// Launch ceil(pixels/64)*ceil(oc/64) blocks of 128 threads. One group,
/// 3 by 3 filters, NHWC input and output, strides in 1..=2, padding <= 1.
/// Require ic divisible by 16 and oc divisible by 4, both positive. The
/// inputs and output must be 16-byte aligned, full-sized and disjoint from
/// the output, with at most 2^28 floats each. Weights use [3, 3, ic, oc].
#[kernel]
pub unsafe fn conv_pipeline(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    ic: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, groups);
    unsafe {
        pipeline::<8, 3, 16>(
            x, weights, bias, out, pixels, h, w, ic, oh, ow, oc, sy, sx, py, px, kind, 3,
        )
    };
}

/// # Safety
/// Same geometry, layout and alignment as conv_pipeline. Require ic
/// divisible by eight. Carry the bias through every valid tap, matching
/// conv_tiled even when its reduction crosses several channel groups.
#[kernel]
pub unsafe fn conv_pipeline8(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    ic: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, groups);
    unsafe {
        pipeline::<8, 3, 8>(
            x, weights, bias, out, pixels, h, w, ic, oh, ow, oc, sy, sx, py, px, kind, 3,
        )
    };
}

/// # Safety
/// Same layout and bounds as conv_pipeline, with at most 32 output
/// channels. Launch ceil(pixels/64) blocks of 128 threads.
#[kernel]
pub unsafe fn conv_pipeline_narrow(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    ic: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, groups);
    unsafe {
        pipeline::<4, 3, 16>(
            x, weights, bias, out, pixels, h, w, ic, oh, ow, oc, sy, sx, py, px, kind, 3,
        )
    };
}

/// # Safety
/// Same launch, bounds and alignment as conv_pipeline_narrow with
/// 2 by 2 filters. Preserve the bias-first sum used by conv and conv_tiled.
#[kernel]
pub unsafe fn conv_square2(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    ic: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, groups);
    unsafe {
        pipeline::<4, 2, 16>(
            x, weights, bias, out, pixels, h, w, ic, oh, ow, oc, sy, sx, py, px, kind, 2,
        )
    };
}

/// Filter each horizontal line independently, including tails and
/// tiles spanning multiple rows. Carry the original bias-first FMA order.
///
/// # Safety
/// Same launch, alignment and channel constraints as conv_pipeline.
/// Each of pixels / ow input rows has w pixels. Weights hold kw * ic * oc
/// floats. Require kw > 1, sx in 1..=2, px <= kw, one group and no
/// vertical stride or padding.
#[kernel]
pub unsafe fn conv_line(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    w: u32,
    ic: u32,
    ow: u32,
    oc: u32,
    kw: u32,
    sx: u32,
    px: u32,
    kind: u32,
) {
    unsafe {
        pipeline::<8, 1, 16>(
            x, weights, bias, out, pixels, 1, w, ic, 1, ow, oc, 1, sx, 0, px, kind, kw,
        )
    };
}

// Each lane accumulates four channels at ROWS pixels. Both tile widths
// load the same 64 input pixels and preserve the reduction order per tap.
#[device]
unsafe fn pipeline<const ROWS: usize, const SIDE: u32, const DEPTH: u32>(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    ic: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    kind: u32,
    kw: u32,
) {
    static mut INPUT: SharedArray<F32x4, 576> = SharedArray::UNINIT;
    static mut VALID: SharedArray<u32, 128> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
    let right = if ROWS == 4 || DEPTH == 8 {
        static mut NARROW: SharedArray<F32x4, 256> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut NARROW) }
    } else {
        static mut WIDE: SharedArray<F32x4, 512> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut WIDE) }
    };
    let mask = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALID) };
    let tid = thread::threadIdx_x();
    let block = thread::blockIdx_x();
    let lanes = ROWS as u32 * 2;
    let lane = tid % lanes;
    let group = tid / lanes;
    let (row, col) = if ROWS == 4 {
        (block * 64, lane * 4)
    } else {
        let across = oc.div_ceil(64);
        (block / across * 64, block % across * 64 + lane * 4)
    };
    let channel = col.min(oc - 4);
    let mut total = [unsafe { (*bias.add(channel as usize).cast::<F32x4>()).0 }; ROWS];
    // SIDE one denotes a horizontal filter of runtime width kw.
    // The aligned 3x3 path alone rounds each tap before adding it.
    let continuous = SIDE != 3 || DEPTH == 8;
    let mut acc = if continuous {
        total
    } else {
        [[0.0f32; 4]; ROWS]
    };
    // Stage 64 pixels with one or two vectors per thread. Pad each
    // shared row to separate the transposed stores of one warp.
    let vectors = DEPTH / 4;
    let loads = (DEPTH / 8) as usize;
    let pitch = 64 + 32 / vectors;
    let mut base = [0u32; 2];
    let mut top = [0u32; 2];
    let mut first = [0u32; 2];
    #[unroll(2)]
    for i in 0..loads {
        let pixel = (row + tid / vectors + i as u32 * 32).min(pixels - 1);
        let y = pixel / ow;
        top[i] = y % oh * sy;
        first[i] = pixel % ow * sx;
        let source = (y / oh * h + top[i]) * w + first[i];
        base[i] = source.wrapping_sub(py * w + px).wrapping_mul(ic) + tid % vectors * 4;
    }

    // The filter is a dense matrix along the reduction axis. Advance the
    // pixel addresses to the next tap only when the channel panel ends.
    let b = group * oc + channel;
    let mut lo = unsafe { *weights.add(b as usize).cast::<F32x4>() };
    let mut hi = lo;
    if ROWS == 8 && DEPTH == 16 {
        hi = unsafe { *weights.add((b + 8 * oc) as usize).cast::<F32x4>() };
    }
    let mut src = [0u32; 2];
    let mut valid = [false; 2];
    let mut values = [F32x4([0.0; 4]); 2];
    #[unroll(2)]
    for i in 0..loads {
        valid[i] = top[i].wrapping_sub(py) < h && first[i].wrapping_sub(px) < w;
        src[i] = if valid[i] { base[i] } else { 0 };
        values[i] = unsafe { *x.add(src[i] as usize).cast::<F32x4>() };
    }
    let mut k = 0u32;
    let mut tap = 0u32;
    let steps = (if SIDE == 1 { kw } else { SIDE * SIDE }) * (ic / DEPTH);
    for step in 0..steps {
        let stage = step % 2;
        let l = unsafe { left.add((stage * 288) as usize) };
        let r = unsafe { right.add((stage * DEPTH * lanes) as usize) };
        let valid_rows = unsafe { mask.add((stage * 64) as usize) };
        #[unroll]
        for i in 0..4 {
            let pos = (i as u32 * vectors + tid % vectors) * pitch + tid / vectors;
            unsafe {
                *l.cast::<f32>().add(pos as usize) = values[0].0[i];
                if DEPTH == 16 {
                    *l.cast::<f32>().add((pos + 32) as usize) = values[1].0[i];
                }
            }
        }
        unsafe {
            *r.add(tid as usize) = lo;
            if ROWS == 8 && DEPTH == 16 {
                *r.add((tid + 128) as usize) = hi;
            }
        }
        k += DEPTH;
        let end = k == ic;
        if end && tid % vectors == 0 {
            unsafe {
                *valid_rows.add((tid / vectors) as usize) = valid[0] as u32;
                if DEPTH == 16 {
                    *valid_rows.add((tid / vectors + 32) as usize) = valid[1] as u32;
                }
            }
        }
        thread::sync_threads();
        if step + 1 < steps {
            let next = b + (step + 1) * DEPTH * oc;
            unsafe {
                lo = *weights.add(next as usize).cast::<F32x4>();
                if ROWS == 8 && DEPTH == 16 {
                    hi = *weights.add((next + 8 * oc) as usize).cast::<F32x4>();
                }
            }
            if end {
                tap += 1;
                k = 0;
                let (dy, dx) = if SIDE == 1 {
                    (0, tap)
                } else {
                    (tap / SIDE, tap % SIDE)
                };
                let shift = (dy * w + dx) * ic;
                #[unroll(2)]
                for i in 0..loads {
                    valid[i] =
                        (top[i] + dy).wrapping_sub(py) < h && (first[i] + dx).wrapping_sub(px) < w;
                    src[i] = if valid[i] {
                        base[i].wrapping_add(shift)
                    } else {
                        0
                    };
                }
            }
            #[unroll(2)]
            for i in 0..loads {
                values[i] = unsafe { *x.add((src[i] + k) as usize).cast::<F32x4>() };
            }
        }
        #[unroll]
        for p in 0..DEPTH {
            let filter = unsafe { *r.add((p * lanes + lane) as usize) };
            let pos = (p % 4 * vectors + p / 4) * (pitch / 4) + group;
            #[unroll]
            for half in 0..ROWS / 4 {
                let a = unsafe { *l.add((pos + half as u32 * 8) as usize) };
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        let s = &mut acc[half * 4 + i][j];
                        *s = fma_rn_f32(a.0[i], filter.0[j], *s);
                    }
                }
            }
        }
        if end {
            // Padded taps never contribute, even with NaN or infinite weights.
            #[unroll]
            for i in 0..ROWS {
                let local = group * 4 + i as u32 % 4 + i as u32 / 4 * 32;
                let inside = unsafe { *valid_rows.add(local as usize) != 0 };
                #[unroll]
                for j in 0..4 {
                    if continuous {
                        // Continue the same accumulator across all valid taps.
                        // Discard a padded tap even if its product was NaN.
                        if inside {
                            total[i][j] = acc[i][j];
                        }
                        acc[i][j] = total[i][j];
                    } else {
                        if inside {
                            total[i][j] += acc[i][j];
                        }
                        acc[i][j] = 0.0;
                    }
                }
            }
        }
    }
    #[unroll]
    for i in 0..ROWS {
        let pixel = row + group * 4 + i as u32 % 4 + i as u32 / 4 * 32;
        if pixel < pixels && col < oc {
            let mut v = total[i];
            #[unroll]
            for j in 0..4 {
                v[j] = if SIDE == 1 && kind >= 15 {
                    crate::map::gelu(v[j], kind)
                } else {
                    activate(v[j], kind)
                };
            }
            unsafe { *out.add((pixel * oc + col) as usize).cast::<F32x4>() = F32x4(v) };
        }
    }
}

/// Project 32 patches by 32 output channels directly from the image. Each
/// lane follows the same sequence of fused multiply-adds as conv_tiled.
///
/// # Safety
/// Launch ceil(pixels/32) * ceil(oc/32) blocks of 128 threads. The validated
/// NHWC convolution has one group, no padding, kw = sx = 1, kh = sy, h = oh * kh
/// and w = ow. Require ic divisible by 16 and oc divisible by 4. All buffers
/// are 16-byte aligned, full-sized and disjoint from the output. Each
/// holds at most 2^28 floats. Weights are ordered [kh, 1, ic, oc].
#[kernel]
pub unsafe fn conv_patches(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    ic: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (h, oh, kw, sx, py, px, groups);
    static mut INPUT: SharedArray<F32x2, 640> = SharedArray::UNINIT;
    static mut FILTER: SharedArray<F32x4, 256> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut FILTER) };
    let tid = thread::threadIdx_x();
    let block = thread::blockIdx_x();
    let across = oc.div_ceil(32);
    let row = block / across * 32;
    let lane = tid % 8;
    let group = tid / 8;
    let col = block % across * 32 + lane * 4;
    let channel = col.min(oc - 4);
    let mut acc = [unsafe { (*bias.add(channel as usize).cast::<F32x4>()).0 }; 2];

    // Load four channels from one patch and four adjacent filters. Advance
    // input by one image row each time the contiguous patch segment ends.
    let pixel = (row + tid / 4).min(pixels - 1);
    // Every input row is covered, so the batch index folds into the row.
    let line = pixel / ow * sy;
    let mut src = (line * w + pixel % ow) * ic + tid % 4 * 4;
    let mut tap = group * oc + channel;
    let mut a = unsafe { *x.add(src as usize).cast::<F32x4>() };
    let mut b = unsafe { *weights.add(tap as usize).cast::<F32x4>() };
    let mut k = 0u32;
    let steps = kh * (ic / 16);
    for step in 0..steps {
        let stage = step % 2;
        let l = unsafe { left.add((stage * 320) as usize) };
        let r = unsafe { right.add((stage * 128) as usize) };
        // Transpose into padded rows. A warp writes all 32 banks once.
        #[unroll]
        for i in 0..4 {
            let pos = (i as u32 * 4 + tid % 4) * 40 + tid / 4;
            unsafe { *l.cast::<f32>().add(pos as usize) = a.0[i] };
        }
        unsafe { *r.add(tid as usize) = b };
        thread::sync_threads();
        if step + 1 < steps {
            k += 16;
            src += 16;
            if k == ic {
                k = 0;
                src += (w - 1) * ic;
            }
            tap += 16 * oc;
            unsafe {
                a = *x.add(src as usize).cast::<F32x4>();
                b = *weights.add(tap as usize).cast::<F32x4>();
            }
        }
        #[unroll]
        for p in 0..16u32 {
            let pos = (p % 4 * 4 + p / 4) * 20 + group;
            let values = unsafe { *l.add(pos as usize) };
            let filter = unsafe { *r.add((p * 8 + lane) as usize) };
            #[unroll]
            for i in 0..2 {
                #[unroll]
                for j in 0..4 {
                    acc[i][j] = fma_rn_f32(values.0[i], filter.0[j], acc[i][j]);
                }
            }
        }
    }

    #[unroll]
    for i in 0..2 {
        let pixel = row + group * 2 + i as u32;
        if pixel < pixels && col < oc {
            let mut v = acc[i];
            #[unroll]
            for j in 0..4 {
                v[j] = activate(v[j], kind);
            }
            unsafe { *out.add((pixel * oc + col) as usize).cast::<F32x4>() = F32x4(v) };
        }
    }
}

/// Project 32 patches by 64 output channels directly from a planar RGB image.
/// Four lanes load a 16-pixel strip across all three color planes.
///
/// # Safety
/// Launch ceil(pixels/32) * ceil(n/64) blocks of 128 threads. Input is
/// [batch,3,h,w], output [batch,oh,ow,n]. Positive dimensions h=oh*kh,
/// w=ow*kw, pixels=batch*oh*ow, kw divisible by 16 and n by four. Weights
/// are [kh,kw,3,n] with n bias values. All buffers are 16-byte aligned,
/// at most 2^28 floats each and disjoint from the output.
#[kernel]
pub unsafe fn conv_patches_rgb(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    kh: u32,
    kw: u32,
    n: u32,
    kind: u32,
) {
    // Two stages of 48 input terms by 40 padded rows and 16 terms by 64 filters.
    static mut INPUT: SharedArray<F32x2, 1920> = SharedArray::UNINIT;
    static mut FILTER: SharedArray<F32x4, 512> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut FILTER) };
    let tid = thread::threadIdx_x();
    let block = thread::blockIdx_x();
    let across = n.div_ceil(64);
    let row = block / across * 32;
    let lane = tid % 16;
    let group = tid / 16;
    let col = block % across * 64 + 4 * lane;
    let channel = col.min(n - 4);
    let mut acc = [unsafe { (*bias.add(channel as usize).cast::<F32x4>()).0 }; 4];
    let plane = h * w;
    let ow = w / kw;
    let pixel = (row + tid / 4).min(pixels - 1);
    // The flattened patch row includes the image index. Skip the other
    // two color planes for every completed image.
    let line = pixel / ow * kh;
    let mut src = (line / h * 2 * h + line) * w + pixel % ow * kw + tid % 4 * 4;
    let mut tap = group * n + channel;
    let mut rgb = [F32x4([0.; 4]); 3];
    let mut b = [F32x4([0.; 4]); 2];
    #[unroll]
    for c in 0..3 {
        rgb[c] = unsafe { *x.add((src + c as u32 * plane) as usize).cast::<F32x4>() };
    }
    #[unroll]
    for j in 0..2 {
        let pos = tap + j as u32 * 8 * n;
        b[j] = unsafe { *weights.add(pos as usize).cast::<F32x4>() };
    }
    let strips = kh * (kw / 16);
    let mut offset = 0u32;
    for strip in 0..strips {
        let l = unsafe { left.add((strip % 2 * 960) as usize) };
        // The extra eight rows in each column rotate the four interleaved lanes.
        #[unroll]
        for c in 0..3 {
            #[unroll]
            for i in 0..4 {
                let pos = ((16 * c + 4 * i) as u32 + tid % 4) * 40 + tid / 4;
                unsafe { *l.cast::<f32>().add(pos as usize) = rgb[c].0[i] };
            }
        }
        if strip + 1 < strips {
            offset += 16;
            src += 16;
            if offset == kw {
                offset = 0;
                src += w - kw;
            }
            #[unroll]
            for c in 0..3 {
                rgb[c] = unsafe { *x.add((src + c as u32 * plane) as usize).cast::<F32x4>() };
            }
        }
        // Alternate both filter stages continuously, including across strips.
        #[unroll]
        for part in 0..3u32 {
            let r = unsafe { right.add(((strip + part) % 2 * 256) as usize) };
            #[unroll]
            for j in 0..2 {
                unsafe { *r.add(j * 128 + tid as usize) = b[j] };
            }
            thread::sync_threads();
            if part < 2 || strip + 1 < strips {
                tap += 16 * n;
                #[unroll]
                for j in 0..2 {
                    let pos = tap + j as u32 * 8 * n;
                    b[j] = unsafe { *weights.add(pos as usize).cast::<F32x4>() };
                }
            }
            // Read the three planes in HWC order, preserving every FP32 FMA.
            #[unroll]
            for p in 0..16u32 {
                let filter = unsafe { *r.add((p * 16 + lane) as usize) };
                let term = part * 16 + p;
                let column = term / 3;
                let base = ((term % 3) * 16 + column % 4 * 4 + column / 4) * 20;
                #[unroll]
                for j in 0..2 {
                    let a = unsafe { *l.add(base as usize + group as usize * 2 + j) };
                    #[unroll]
                    for i in 0..2 {
                        #[unroll]
                        for c in 0..4 {
                            let s = &mut acc[2 * j + i][c];
                            *s = fma_rn_f32(a.0[i], filter.0[c], *s);
                        }
                    }
                }
            }
        }
    }
    #[unroll]
    for i in 0..4 {
        let pixel = row + group * 4 + i as u32;
        if pixel < pixels && col < n {
            let mut v = acc[i];
            #[unroll]
            for c in 0..4 {
                v[c] = activate(v[c], kind);
            }
            unsafe { *out.add((pixel * n + col) as usize).cast::<F32x4>() = F32x4(v) };
        }
    }
}
