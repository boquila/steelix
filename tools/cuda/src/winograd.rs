//! F(2x2, 3x3) with all sixteen planes kept on chip.
use crate::activate;
use cuda_device::{SharedArray, device, float::fma_rn_f32, kernel, thread, vector::F32x4, warp};

/// One block accumulates eight output tiles and 32 output channels. Each
/// lane owns one plane and four output channels across all eight tiles.
///
/// # Safety
/// Launch ceil(tiles/8) * ceil(n/32) blocks of 128 threads. Positive h,w,k,n,
/// tiles=batch*ceil(h/2)*ceil(w/2), k divisible by 16 and n by 16.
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
    unsafe {
        convolve::<32, 8, false, 1, false>(x, weights, bias, x, out, tiles, h, w, k, n, kind)
    };
}

/// Share one filter panel across eight horizontal pairs of output tiles.
///
/// # Safety
/// Same tensors as wino_fused. Require ceil(w/2) even so both tiles
/// lie in one row. Launch ceil(tiles/16) * ceil(n/32) blocks of 128.
#[kernel]
pub unsafe fn wino_pairs(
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
    unsafe { convolve::<32, 8, false, 2, true>(x, weights, bias, x, out, tiles, h, w, k, n, kind) };
}

/// Reuse each input transform for two adjacent 32-channel panels.
///
/// # Safety
/// Same buffers and dimensions as wino_fused. Require n divisible by 64.
/// Launch ceil(tiles/8) * (n/64) blocks of 128 threads.
#[kernel]
pub unsafe fn wino_dual(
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
    unsafe {
        convolve::<32, 8, false, 2, false>(x, weights, bias, x, out, tiles, h, w, k, n, kind)
    };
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
    unsafe {
        convolve::<16, 8, false, 1, false>(x, weights, bias, x, out, tiles, h, w, k, n, kind)
    };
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
    unsafe {
        convolve::<64, 8, false, 1, false>(x, weights, bias, x, out, tiles, h, w, k, n, kind)
    };
}

/// Four tiles give a short grid more independent blocks. Each lane does
/// the inverse transform for one pixel and four output channels.
///
/// # Safety
/// Same buffers and geometry as wino_fused, with k and n divisible by 32.
/// Launch ceil(tiles/4) * (n/32) blocks of 128 threads.
#[kernel]
pub unsafe fn wino_small(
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
    unsafe {
        convolve::<32, 4, false, 1, false>(x, weights, bias, x, out, tiles, h, w, k, n, kind)
    };
}

/// # Safety
/// Same buffers and geometry as wino_short, with k divisible by 16.
/// Launch ceil(tiles/4) * (n/16) blocks of 64 threads.
#[kernel]
pub unsafe fn wino_small_short(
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
    unsafe {
        convolve::<16, 4, false, 1, false>(x, weights, bias, x, out, tiles, h, w, k, n, kind)
    };
}

// Compile out the skip load and add entirely for the ordinary kernels.
macro_rules! residual {
    ($entry:ident, $n:literal, $tiles:literal, $panels:literal, $adjacent:literal) => {
        /// # Safety
        /// All requirements of the corresponding kernel without `_add`
        /// apply. In particular, `wino_pairs_add` requires ceil(w/2) even
        /// and sixteen tiles per block. The skip tensor has the output
        /// shape, 16-byte alignment and no overlap with the destination.
        #[kernel]
        pub unsafe fn $entry(
            x: *const f32,
            weights: *const f32,
            bias: *const f32,
            skip: *const f32,
            out: *mut f32,
            tiles: u32,
            h: u32,
            w: u32,
            k: u32,
            n: u32,
            kind: u32,
        ) {
            unsafe {
                convolve::<$n, $tiles, true, $panels, $adjacent>(
                    x, weights, bias, skip, out, tiles, h, w, k, n, kind,
                )
            };
        }
    };
}

residual!(wino_short_add, 16, 8, 1, false);
residual!(wino_fused_add, 32, 8, 1, false);
residual!(wino_pairs_add, 32, 8, 2, true);
residual!(wino_wide_add, 64, 8, 1, false);
residual!(wino_small_short_add, 16, 4, 1, false);
residual!(wino_small_add, 32, 4, 1, false);

#[device]
unsafe fn store<const ADD: bool>(out: *mut f32, skip: *const f32, dst: u32, mut pixel: [f32; 4]) {
    if ADD {
        let lhs = unsafe { *skip.cast::<F32x4>().add(dst as usize) };
        #[unroll]
        for c in 0..4 {
            pixel[c] = cuda_device::float::add_rn_f32(lhs.0[c], pixel[c]);
        }
    }
    unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(pixel) };
}

// Each thread accumulates four channels per panel in one transform
// plane. A second panel shares either the transformed input (more
// channels) or the filters (two horizontally adjacent output tiles).
#[device]
unsafe fn convolve<
    const N: u32,
    const TILES: usize,
    const ADD: bool,
    const PANELS: usize,
    const ADJACENT: bool,
>(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    skip: *const f32,
    out: *mut f32,
    tiles: u32,
    h: u32,
    w: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let input_vectors = N / TILES as u32;
    let channels_per_step = 4 * input_vectors;
    let output_vectors = N / 4;
    let threads = N * 4;
    // Two stages of four columns. Pad the short rows by four vectors and
    // shift each column to separate the horizontal broadcasts across banks.
    let neighbors = if ADJACENT { 2 } else { 1 };
    let filters = if ADJACENT { 1 } else { PANELS };
    let row_stride = if N == 16 { 20 } else { N * neighbors };
    let column_stride = 4 * row_stride + N / 16;
    let data = if ADJACENT {
        // Two stages of four columns, each column has 4*64+2 vectors.
        static mut PAIRS: SharedArray<F32x4, 2064> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut PAIRS) }
    } else if PANELS == 2 {
        // Two 8-tile panels of 128 vectors for the inverse transform.
        static mut PAIR: SharedArray<F32x4, 2048> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut PAIR) }
    } else if N == 16 {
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
    // On large grids keep a group of filters hot while consecutive
    // blocks advance through the image, then start the next group.
    let per_block = TILES as u32 * neighbors;
    let rows = tiles.div_ceil(per_block);
    let width = N * filters as u32;
    let tail = N == 32 && TILES == 8 && filters == 1;
    let columns = if tail { n.div_ceil(width) } else { n / width };
    let (down, across) = if ADJACENT && rows > 128 && n > width {
        // Revisit a strip of inputs before advancing through a large image.
        let start = block / 128 / columns * 128;
        let count = (rows - start).min(128);
        let local = block - start * columns;
        (start + local % count, local / count)
    } else if TILES == 8 && rows >= 128 && n > width {
        (block % rows, block / rows)
    } else {
        (block / columns, block % columns)
    };
    let first = down * per_block;
    let col = across * filters as u32 * output_vectors + tid % output_vectors;
    let plane = tid / output_vectors;
    let span = w.div_ceil(2);
    let high = h.div_ceil(2);
    // Each warp loads four rows of eight vectors. The same lane within
    // each row owns the same tile and four input channels.
    let input_row = tid / 8 % 4;
    let vector = tid / 32 * 8 + tid % 8;
    let tile = (first + vector / input_vectors * neighbors).min(tiles - neighbors);
    let row = tile / span;
    let top = (row % high * 2 + input_row).wrapping_sub(1);
    let left = (tile % span * 2).wrapping_sub(1);
    let channels = k / 4;
    let outputs = n / 4;
    let origin = ((row / high * h + top.min(h - 1)) * w) * channels + vector % input_vectors;
    let input = x.cast::<F32x4>();
    let weights = weights.cast::<F32x4>();
    // Keep every lane active through the shuffles and barriers. Extra
    // columns borrow a valid filter vector and never publish a result.
    let filter = (plane * k) * outputs + if tail { col.min(outputs - 1) } else { col };
    let peer = (if input_row < 2 { 16 } else { 8 }) + tid % 8;
    let sign = if input_row == 1 { 1.0 } else { -1.0 };
    let read = (plane % 4 * column_stride + plane / 4 * row_stride) as usize;
    let mut acc = [[[0.0f32; 4]; TILES]; PANELS];
    let write = (input_row * row_stride + vector) as usize;
    for step in 0..k / channels_per_step {
        let stage = unsafe { data.add((step % 2 * 4 * column_stride) as usize) };
        // Each lane produces one four-channel row. Duplicate the last
        // whole tile at a partial edge so no lane leaves before a barrier.
        // Adjacent four-pixel windows overlap in two samples.
        let mut a = [[0.0f32; 4]; 6];
        #[unroll]
        for i in 0..6 {
            let px = left.wrapping_add(i as u32);
            if (ADJACENT || i < 4) && px < w && top < h {
                let offset = origin + px * channels + step * input_vectors;
                let values = unsafe { *input.add(offset as usize) };
                #[unroll]
                for j in 0..4 {
                    a[i][j] = values.0[j] * 0.25;
                }
            }
        }
        #[unroll]
        for side in 0..2 {
            if ADJACENT || side == 0 {
                let mut b = [[0.0f32; 4]; 4];
                #[unroll]
                for j in 0..4 {
                    let (l, x, y, r) = if side == 0 {
                        (a[0][j], a[1][j], a[2][j], a[3][j])
                    } else {
                        (a[2][j], a[3][j], a[4][j], a[5][j])
                    };
                    b[0][j] = l - y;
                    b[1][j] = x + y;
                    b[2][j] = y - x;
                    b[3][j] = x - r;
                }
                // Transform vertically once per input vector. Even padded lanes
                // participate in every shuffle. From rows a,b,c,d form a-c, b+c,
                // c-b, b-d with the same FMA operands as the per-output transform.
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        let own = b[i][j];
                        let other = warp::shuffle_f32(own, peer);
                        let hi = if input_row == 3 { other } else { own };
                        let lo = if input_row == 3 { own } else { other };
                        b[i][j] = fma_rn_f32(sign, lo, hi);
                    }
                    unsafe {
                        *stage.add(i * column_stride as usize + write + side * N as usize) =
                            F32x4(b[i])
                    };
                }
            }
        }
        thread::sync_threads();
        #[unroll(4 / PANELS as u32)]
        for q in 0..input_vectors as usize {
            let mut f = [[[0.0f32; 4]; 4]; PANELS];
            #[unroll]
            for i in 0..4 {
                let pos = filter + (step * channels_per_step + (4 * q + i) as u32) * outputs;
                #[unroll]
                for p in 0..filters {
                    let at = pos + p as u32 * output_vectors;
                    f[p][i] = unsafe { (*weights.add(at as usize)).0 };
                }
            }
            #[unroll]
            for r in 0..TILES {
                #[unroll]
                for p in 0..PANELS {
                    let side = if ADJACENT { p } else { 0 };
                    let filter = if ADJACENT { 0 } else { p };
                    let pos = read + side * N as usize + r * input_vectors as usize + q;
                    let input = unsafe { *stage.add(pos) };
                    #[unroll]
                    for i in 0..4 {
                        #[unroll]
                        for j in 0..4 {
                            let value = &mut acc[p][r][j];
                            *value = fma_rn_f32(input.0[i], f[filter][i][j], *value);
                        }
                    }
                }
            }
        }
    }

    // Reuse both input stages. Each thread writes a vector per tile.
    thread::sync_threads();
    #[unroll]
    for r in 0..TILES {
        #[unroll]
        for p in 0..PANELS {
            let i = (p * TILES + r) * threads as usize + tid as usize;
            unsafe { *data.add(i) = F32x4(acc[p][r]) };
        }
    }
    thread::sync_threads();
    if TILES == 4 {
        // Each of the four groups of N lanes handles one pixel position
        // across all tiles. Read only the 3x3 planes that contribute to it.
        let local = tid / output_vectors % 4;
        let tile = first + local;
        let x = tid / N % 2;
        let y = tid / N / 2;
        let row = tile / span;
        let top = row % high * 2 + y;
        let left = tile % span * 2 + x;
        if tile < tiles && top < h && left < w {
            let base = ((row / high * h + top) * w + left) * outputs + col;
            let offset = local * threads + (4 * y + x) * output_vectors + tid % output_vectors;
            let b = unsafe { *bias.cast::<F32x4>().add(col as usize) };
            let mut rows = [[0.0f32; 4]; 3];
            #[unroll]
            for r in 0..3 {
                let mut p = [[0.0f32; 4]; 3];
                #[unroll]
                for i in 0..3 {
                    let pos = offset + (r * 4 + i) as u32 * output_vectors;
                    p[i] = unsafe { (*data.add(pos as usize)).0 };
                }
                #[unroll]
                for c in 0..4 {
                    rows[r][c] = inverse(p[0][c], p[1][c], p[2][c], x);
                }
            }
            let mut pixel = [0.0; 4];
            #[unroll]
            for c in 0..4 {
                let value = inverse(rows[0][c], rows[1][c], rows[2][c], y);
                pixel[c] = activate(fma_rn_f32(value, 65536., b.0[c]), kind);
            }
            unsafe { store::<ADD>(out, skip, base, pixel) };
        }
        return;
    }
    // Each half block reconstructs one panel using its own 16 planes.
    let panel = if PANELS == 2 { tid / (threads / 2) } else { 0 };
    let lane = tid - panel * (threads / 2);
    let col = if ADJACENT {
        col
    } else {
        col + panel * output_vectors
    };
    let tile = first + lane / output_vectors * neighbors + if ADJACENT { panel } else { 0 };
    if lane < threads / 2 && tile < tiles && (!tail || col < outputs) {
        let row = tile / span;
        let top = row % high * 2;
        let left = tile % span * 2;
        let base = ((row / high * h + top) * w + left) * outputs + col;
        let source = panel * TILES as u32 + lane / output_vectors;
        let offset = (source * threads + lane % output_vectors) as usize;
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
                    unsafe { store::<ADD>(out, skip, dst, pixels[y]) };
                }
            }
        }
    }
}

// Preserve both rounding steps of the eight-tile inverse.
#[inline(always)]
fn inverse(a: f32, b: f32, c: f32, side: u32) -> f32 {
    if side == 0 { a + (b + c) } else { (a - b) - c }
}

// FP64 preserves the cancellation residue allowed by the host range check.
#[inline(always)]
fn filter_row(a: f64, b: f64, c: f64) -> [f64; 4] {
    [a, ((a + c) + b) * 0.5, ((a + c) - b) * 0.5, c]
}

/// # Safety
/// Launch one thread per input/output channel pair. The private allocation
/// holds 16 planes of pairs floats, with the original nine planes uploaded
/// in row-major order. Each thread owns one element of every plane.
#[kernel]
pub unsafe fn wino_expand(weights: *mut f32, pairs: u32) {
    let i = crate::index();
    if i >= pairs {
        return;
    }
    let stride = pairs as usize;
    let taps = unsafe { weights.add(i as usize) };
    // Load all nine original coefficients before any in-place store.
    let mut rows = [[0.0f64; 4]; 3];
    #[unroll]
    for r in 0..3 {
        let p = unsafe { taps.add(3 * r * stride) };
        rows[r] =
            unsafe { filter_row(*p as f64, *p.add(stride) as f64, *p.add(2 * stride) as f64) };
    }
    #[unroll]
    for x in 0..4 {
        let col = filter_row(rows[0][x], rows[1][x], rows[2][x]);
        #[unroll]
        for y in 0..4 {
            unsafe { *taps.add((y * 4 + x) * stride) = (col[y] / 16_384.) as f32 };
        }
    }
}
