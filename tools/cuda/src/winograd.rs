//! F(2x2, 3x3) with all sixteen planes kept on chip.
use crate::activate;
use cuda_device::{SharedArray, device, float::fma_rn_f32, kernel, thread, vector::F32x4};

/// One block accumulates eight output tiles and 32 output channels. Each
/// lane owns one plane and four output channels across all eight tiles.
///
/// # Safety
/// Launch ceil(tiles/8) * (n/32) blocks of 128 threads. Positive h,w,k,n,
/// tiles=batch*ceil(h/2)*ceil(w/2), k divisible by 16 and n by 32.
/// Input/output are [batch,h,w,k/n], bias has n values, weights contain
/// [16,k,n] transformed filter coefficients divided by 16384, y-major.
/// Buffers are 16-byte aligned, at most 2^28 floats, output disjoint.
/// Use only with a dense 3x3 convolution, stride 1 and one-pixel padding.
#[kernel]
pub unsafe fn wino_fused(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    tiles: u32,
    h: u32,
    w: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { tiles8::<32>(x, weights, bias, out, tiles, h, w, k, n, kind) };
}

/// # Safety
/// Same filter transform, buffers and shapes as wino_fused, with k divisible
/// by eight and n by 16. Launch ceil(tiles/8) * (n/16) blocks of 64 threads.
#[kernel]
pub unsafe fn wino_short(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    tiles: u32,
    h: u32,
    w: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { tiles8::<16>(x, weights, bias, out, tiles, h, w, k, n, kind) };
}

/// # Safety
/// Same filter transform, buffers and shapes as wino_fused, with k divisible
/// by 32 and n by 64. Launch ceil(tiles/8) * (n/64) blocks of 256 threads.
/// Each group of eight lanes loads 32 contiguous input channels, shared
/// across all 64 outputs. Each half warp handles one transform plane.
#[kernel]
pub unsafe fn wino_wide(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    tiles: u32,
    h: u32,
    w: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { tiles8::<64>(x, weights, bias, out, tiles, h, w, k, n, kind) };
}

// Each block computes eight tiles across N output channels. One thread
// handles a four-channel vector in one of the sixteen transform planes.
#[device]
unsafe fn tiles8<const N: u32>(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    tiles: u32,
    h: u32,
    w: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let input_vectors = N / 8;
    let output_vectors = N / 4;
    let threads = N * 4;
    // Two stages of four columns. Pad the short rows by four vectors and
    // shift each column to separate the horizontal broadcasts across banks.
    let row_stride = if N == 16 { 20 } else { N };
    let column_stride = 4 * row_stride + N / 16;
    let data = if N == 16 {
        static mut SHORT: SharedArray<F32x4, 648> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut SHORT) }
    } else if N == 32 {
        static mut WIDE: SharedArray<F32x4, 1040> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut WIDE) }
    } else {
        // Two stages, each holding four columns of 4 * 64 + 4 vectors.
        static mut WIDEST: SharedArray<F32x4, 2080> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut WIDEST) }
    };
    let tid = thread::threadIdx_x();
    let block = thread::blockIdx_x();
    let first = block / (n / N) * 8;
    let col = block % (n / N) * output_vectors + tid % output_vectors;
    let plane = tid / output_vectors;
    let span = w.div_ceil(2);
    let high = h.div_ceil(2);
    let tile = (first + tid / input_vectors % 8).min(tiles - 1);
    let row = tile / span;
    let top = (row % high * 2 + tid / N).wrapping_sub(1);
    let left = (tile % span * 2).wrapping_sub(1);
    let channels = k / 4;
    let outputs = n / 4;
    let origin = ((row / high * h + top.min(h - 1)) * w) * channels + tid % input_vectors;
    let input = x.cast::<F32x4>();
    let weights = weights.cast::<F32x4>();
    let filter = (plane * k) * outputs + col;
    let y = plane / 4;
    let row0 = if y == 3 { 1 } else { y };
    let row1 = if y < 2 { 2 } else { 2 * y - 3 };
    let sign = if y == 1 { 1.0 } else { -1.0 };
    let u = (plane % 4 * column_stride + row0 * row_stride) as usize;
    let v = (plane % 4 * column_stride + row1 * row_stride) as usize;
    let mut acc = [[0.0f32; 4]; 8];
    let write = (tid / N * row_stride + tid % N) as usize;
    for step in 0..k / (N / 2) {
        let stage = unsafe { data.add((step % 2 * 4 * column_stride) as usize) };
        // Each lane produces one four-channel row. Duplicate the last
        // whole tile at a partial edge so no lane leaves before a barrier.
        let mut a = [[0.0f32; 4]; 4];
        #[unroll]
        for i in 0..4 {
            let px = left.wrapping_add(i as u32);
            if px < w && top < h {
                let offset = origin + px * channels + step * input_vectors;
                let values = unsafe { *input.add(offset as usize) };
                #[unroll]
                for j in 0..4 {
                    a[i][j] = values.0[j] * 0.25;
                }
            }
        }
        let mut b = [[0.0f32; 4]; 4];
        #[unroll]
        for j in 0..4 {
            b[0][j] = a[0][j] - a[2][j];
            b[1][j] = a[1][j] + a[2][j];
            b[2][j] = a[2][j] - a[1][j];
            b[3][j] = a[1][j] - a[3][j];
        }
        #[unroll]
        for i in 0..4 {
            unsafe { *stage.add(i * column_stride as usize + write) = F32x4(b[i]) };
        }
        thread::sync_threads();
        // Finish the vertical transform as each input slice is consumed.
        #[unroll(4)]
        for q in 0..input_vectors as usize {
            let mut f = [[0.0f32; 4]; 4];
            #[unroll]
            for i in 0..4 {
                let pos = filter + (step * (N / 2) + (4 * q + i) as u32) * outputs;
                f[i] = unsafe { (*weights.add(pos as usize)).0 };
            }
            #[unroll]
            for r in 0..8 {
                let hi = unsafe { *stage.add(u + r * input_vectors as usize + q) };
                let lo = unsafe { *stage.add(v + r * input_vectors as usize + q) };
                #[unroll]
                for i in 0..4 {
                    let input = fma_rn_f32(sign, lo.0[i], hi.0[i]);
                    #[unroll]
                    for j in 0..4 {
                        acc[r][j] = fma_rn_f32(input, f[i][j], acc[r][j]);
                    }
                }
            }
        }
    }

    // Reuse both input stages. Each thread writes one vector
    // per tile, then half the threads read all planes of a single tile.
    thread::sync_threads();
    #[unroll]
    for r in 0..8 {
        unsafe { *data.add(r * threads as usize + tid as usize) = F32x4(acc[r]) };
    }
    thread::sync_threads();
    let tile = first + tid / output_vectors;
    if tid < threads / 2 && tile < tiles {
        let row = tile / span;
        let top = row % high * 2;
        let left = tile % span * 2;
        let base = ((row / high * h + top) * w + left) * outputs + col;
        let offset = (tid / output_vectors * threads + tid % output_vectors) as usize;
        let b = unsafe { *bias.cast::<F32x4>().add(col as usize) };
        let mut horizontal = [[[0.0f32; 4]; 2]; 4];
        #[unroll]
        for r in 0..4 {
            let mut p = [[0.0f32; 4]; 4];
            #[unroll]
            for i in 0..4 {
                p[i] = unsafe { (*data.add(offset + (r * 4 + i) * output_vectors as usize)).0 };
            }
            #[unroll]
            for c in 0..4 {
                horizontal[r][0][c] = p[0][c] + (p[1][c] + p[2][c]);
                horizontal[r][1][c] = (p[1][c] - p[2][c]) - p[3][c];
            }
        }
        #[unroll]
        for x in 0..2 {
            let mut pixels = [[0.0f32; 4]; 2];
            #[unroll]
            for c in 0..4 {
                let a = horizontal[0][x][c];
                let p = horizontal[1][x][c];
                let q = horizontal[2][x][c];
                let d = horizontal[3][x][c];
                pixels[0][c] = activate(fma_rn_f32(a + (p + q), 65536., b.0[c]), kind);
                pixels[1][c] = activate(fma_rn_f32((p - q) - d, 65536., b.0[c]), kind);
            }
            #[unroll]
            for y in 0..2 {
                if top + (y as u32) < h && left + (x as u32) < w {
                    let dst = base + (y as u32 * w + x as u32) * outputs;
                    unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(pixels[y]) };
                }
            }
        }
    }
}
