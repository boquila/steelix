//! Matrix products with runtime row and column counts.
use super::*;

#[inline(always)]
fn write_product(c: Context, y: Tensor, b: Tensor, i: u32, n: u32, mut value: f32) {
    if b.kind != 0 {
        let j = if b.len == n && (b.rank == 1 || (b.rank == 2 && b.dim(0) == 1)) {
            i % n.max(1)
        } else {
            ops::index(c, b, y, i)
        };
        value = float::add_rn_f32(value, c.read_f(b, j));
    }
    c.put_f(y, i, value);
}

#[inline(always)]
fn matrix_data(c: Context, t: Tensor) -> bool {
    t.kind == F32 && t.base <= c.data_len && t.len <= c.data_len - t.base
}

// One warp per stripe of contiguous output columns. All lanes read
// the same left element. Taller stripes reuse the right element in
// registers, while short products spread their rows across more warps.
#[device]
unsafe fn stripes<const R: usize>(c: Context, a: Tensor, b: Tensor, y: Tensor, height: u32) {
    let k = a.dim(a.rank - 1);
    let n = cols(b);
    let bias = c.arg(2);
    let lhs = unsafe { c.data.add(a.base as usize) };
    let rhs = unsafe { c.data.add(b.base as usize) };
    let across = n.div_ceil(32);
    let down = height.div_ceil(R as u32);
    let count = y.len / (height * n) * down * across;
    let mut w = global() / 32;
    while w < count {
        let col = w % across * 32 + warp::lane_id();
        if col < n {
            let job = w / across;
            let batch = job / down;
            let first = job % down * R as u32;
            let base_b = batch * k * n + col;
            let mut offsets = [0; R];
            #[unroll]
            for r in 0..R {
                let row = (first + r as u32).min(height - 1);
                offsets[r] = (batch * height + row) * k;
            }
            let mut sums = [0.0f32; R];
            #[unroll(16)]
            for d in 0..k {
                let weight = f32::from_bits(unsafe { *rhs.add((base_b + d * n) as usize) });
                #[unroll]
                for r in 0..R {
                    let x = f32::from_bits(unsafe { *lhs.add((offsets[r] + d) as usize) });
                    sums[r] = float::fma_rn_f32(x, weight, sums[r]);
                }
            }
            #[unroll]
            for r in 0..R {
                let row = first + r as u32;
                if row < height {
                    let mut value = sums[r];
                    // Preserve the tiled path's positive-zero FMA tail.
                    if rows(a) >= 8 {
                        for _ in k..k.next_multiple_of(8) {
                            value = float::fma_rn_f32(0.0, 0.0, value);
                        }
                    }
                    write_product(c, y, bias, (batch * height + row) * n + col, n, value);
                }
            }
        }
        w += blocks() * 4;
    }
}

// The caller bounds all four row starts and the column in the matrix.
#[inline(always)]
unsafe fn panel(
    lhs: *const u32,
    rhs: *const u32,
    rows: [u32; 4],
    col: u32,
    k: u32,
    n: u32,
    start: u32,
) -> [f32; 12] {
    let mut values = [0.0; 12];
    let d = start + lane() % 16;
    if start + 16 <= k {
        for j in 0..4 {
            values[j] = f32::from_bits(unsafe { *lhs.add((rows[j] + d) as usize) });
        }
        for j in 0..8 {
            let p = start + lane() / 64 + j as u32 * 2;
            values[j + 4] = f32::from_bits(unsafe { *rhs.add((p * n + col) as usize) });
        }
        return values;
    }
    if d < k {
        for j in 0..4 {
            values[j] = f32::from_bits(unsafe { *lhs.add((rows[j] + d) as usize) });
        }
    }
    for j in 0..8 {
        let p = start + lane() / 64 + j as u32 * 2;
        if p < k {
            values[j + 4] = f32::from_bits(unsafe { *rhs.add((p * n + col) as usize) });
        }
    }
    values
}

// Each 128-thread block multiplies a 32x16 and a 16x64 panel. Thread
// (r,x) accumulates the adjacent 4x4 patch at row 4*r, column 4*x.
#[device]
pub(super) fn multiply<const NESTED: bool>(c: Context, a: Tensor, b: Tensor, y: Tensor) {
    use cuda_device::vector::F32x4;
    static mut A: SharedArray<F32x4, 288> = SharedArray::UNINIT;
    static mut B: SharedArray<F32x4, 512> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut A) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut B) };
    let m = rows(a);
    let n = cols(b);
    let k = a.dim(a.rank.saturating_sub(1));
    if m == 0
        || n == 0
        || m > y.len / n.max(1)
        || a.rank == 0
        || b.rank == 0
        || k != b.dim(b.rank.saturating_sub(2))
        || !matrix_data(c, a)
        || !matrix_data(c, b)
        || !matrix_data(c, y)
        || y.base < c.heap()
        || (y.base < a.base + a.len && a.base < y.base + y.len)
        || (y.base < b.base + b.len && b.base < y.base + y.len)
    {
        c.fail();
        return;
    }
    // Equal batch counts imply no broadcast on that operand. A single
    // shared right matrix also lets us flatten all leading left dimensions.
    if !NESTED
        && k >= 8
        && n >= 8
        && (n <= 32 || m < 32)
        && y.len.is_multiple_of(m * n)
        && a.len / k == y.len / n
        && (b.len == k * n || b.len / (k * n) == y.len / (m * n))
    {
        let height = if b.len == k * n { y.len / n } else { m };
        // SAFETY: index::valid bounds k*n and m*n. matrix_data checked
        // both full input spans. Every output row has a matching input
        // row and every group of height rows has a complete right matrix.
        unsafe {
            if n <= 32 && m >= 32 {
                stripes::<4>(c, a, b, y, height);
            } else {
                stripes::<1>(c, a, b, y, height);
            }
        }
        return;
    }
    let ab = batch(c, a, a.rank);
    let bb = batch(c, b, b.rank);
    let batches = batch(c, y, a.rank.max(b.rank));
    let bias = c.arg(2);
    let size = (m * n).max(1);
    if NESTED || m < 8 || n < 8 || k < 8 {
        let mut i = global();
        while i < y.len {
            let z = i / size;
            let base_a = (ops::index(c, ab, batches, z) * m + i / n % m) * k;
            let base_b = ops::index(c, bb, batches, z) * k * n + i % n;
            let mut value = 0.0;
            for j in 0..k {
                value =
                    float::fma_rn_f32(c.read_f(a, base_a + j), c.read_f(b, base_b + j * n), value);
            }
            write_product(c, y, bias, i, n, value);
            i += blocks() * 128;
        }
        return;
    }
    let across = n.div_ceil(64);
    let tiles = across * m.div_ceil(32);
    let tid = lane();
    let r = tid / 16;
    let x = tid % 16;
    let mut tile = block();
    while tile < (y.len / size) * tiles {
        let z = tile / tiles;
        let row = tile % tiles / across * 32;
        let col = tile % across * 64;
        let za = ops::index(c, ab, batches, z);
        let zb = ops::index(c, bb, batches, z);
        // Validate whole matrices once per tile. The descriptors are
        // uniform across the block, including around the panel barriers.
        if za >= a.len / (m * k) || zb >= b.len / (k * n) {
            c.fail();
            return;
        }
        // SAFETY: the two matrix spans fit the checked buffers. Each
        // panel load below checks its row and column within that span.
        let lhs = unsafe { c.data.add((a.base + za * m * k) as usize) };
        let rhs = unsafe { c.data.add((b.base + zb * k * n) as usize) };
        let mut sums = [[0.0f32; 4]; 4];
        // A clamped edge only feeds rows or columns discarded by the
        // store mask. K tails always contribute the same positive zeros.
        let mut offsets = [0; 4];
        #[unroll]
        for i in 0..4 {
            offsets[i] = (row + tid / 16 + i as u32 * 8).min(m - 1) * k;
        }
        let q = (col + tid % 64).min(n - 1);
        let mut next = unsafe { panel(lhs, rhs, offsets, q, k, n, 0) };
        let mut start = 0;
        while start < k {
            let stage = start / 16 % 2;
            let left = unsafe { left.add((stage * 144) as usize) };
            let right = unsafe { right.add((stage * 256) as usize) };
            // Swap pairs of rows in the upper half of the panel so each
            // warp writes 32 separate banks. Undo the swap in registers.
            let d = tid % 16;
            let pos = (d * 36 + (tid / 16 ^ (d / 8 * 2))) as usize;
            // SAFETY: per stage, at most word 15*36+31 and 15*64+63.
            #[unroll]
            for j in 0..4 {
                unsafe { *left.cast::<f32>().add(pos + j * 8) = next[j] };
            }
            #[unroll]
            for j in 0..8 {
                unsafe { *right.cast::<f32>().add(tid as usize + j * 128) = next[j + 4] };
            }
            // Also retires readers of the other stage. Issue the next
            // loads before the current panel's independent arithmetic.
            thread::sync_threads();
            start += 16;
            if start < k {
                next = unsafe { panel(lhs, rhs, offsets, q, k, n, start) };
            }
            #[unroll]
            for d in 0..16u32 {
                // Match the eight-wide zero padding exactly, including -0.
                if d < 8 || start < k + 8 {
                    let weights = unsafe { (*right.add((d * 16 + x) as usize)).0 };
                    let samples = unsafe { (*left.add((d * 9 + r) as usize)).0 };
                    #[unroll]
                    for i in 0..4 {
                        let value = samples[i ^ (d as usize / 8 * 2)];
                        #[unroll]
                        for j in 0..4 {
                            sums[i][j] = float::fma_rn_f32(value, weights[j], sums[i][j]);
                        }
                    }
                }
            }
        }
        // Finish readers before a new tile reuses stage zero.
        thread::sync_threads();
        // A per-column Gemm bias is shared by all four rows. The
        // general epilogue below also handles scalar and matrix biases.
        if bias.len == n
            && (bias.rank == 1 || (bias.rank == 2 && bias.dim(0) == 1))
            && matrix_data(c, bias)
            && (bias.base + bias.len <= y.base || y.base + y.len <= bias.base)
            && n.is_multiple_of(4)
        {
            let column = col + x * 4;
            if column < n {
                let mut offsets = [0.0f32; 4];
                #[unroll]
                for j in 0..4 {
                    let at = bias.base + column + j as u32;
                    offsets[j] = f32::from_bits(unsafe { *c.data.add(at as usize) });
                }
                #[unroll]
                for i in 0..4 {
                    let p = row + r * 4 + i as u32;
                    if p < m {
                        // SAFETY: four complete columns, p < m and
                        // z < y.len / (m * n) in the checked output.
                        let at = y.base + z * size + p * n + column;
                        #[unroll]
                        for j in 0..4 {
                            let v = float::add_rn_f32(sums[i][j], offsets[j]);
                            unsafe { *c.data.add(at as usize + j) = v.to_bits() };
                        }
                    }
                }
            }
            tile += blocks();
            continue;
        }
        #[unroll]
        for i in 0..4 {
            let p = row + r * 4 + i as u32;
            #[unroll]
            for j in 0..4 {
                let q = col + x * 4 + j as u32;
                if p < m && q < n {
                    write_product(c, y, bias, z * size + p * n + q, n, sums[i][j]);
                }
            }
        }
        tile += blocks();
    }
}
