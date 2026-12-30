//! Last-axis signal processing. ConvTranspose uses the same phase-packed
//! filters as CPU and WGPU, so every output has a single writer.
use super::*;
use cuda_device::float;

#[derive(Clone, Copy)]
struct Window {
    groups: u32,
    taps: u32,
    stride: u32,
    dilation: u32,
    pad: u32,
    pitch: u32,
    crop: u32,
}

impl Window {
    #[inline(always)]
    fn sample(self, c: Context, x: Tensor, base: u32, col: u32, k: u32) -> f32 {
        let channel = k / self.taps.max(1);
        let tap = k - channel * self.taps;
        // Empty positions still participate in the dot product, including
        // when their weights are infinite. Widen before applying the stride.
        let at =
            col as i64 * self.stride as i64 + tap as i64 * self.dilation as i64 - self.pad as i64;
        if at >= 0 && at < x.dim(2) as i64 {
            c.read_f(x, base + channel * x.dim(2) + at as u32)
        } else {
            0.
        }
    }
}

#[inline(always)]
fn finish(c: Context, bias: Tensor, f: u32, k: u32, mut value: f32) -> f32 {
    // WGPU pads the last panel to 16. A final +0 matters for signed zero.
    if k % 16 != 0 {
        value = float::add_rn_f32(value, 0.);
    }
    if bias.kind != 0 {
        value = float::add_rn_f32(value, c.read_f(bias, f));
    }
    value
}

#[device]
pub(super) fn convolve(c: Context) {
    if c.tasks() == 0 {
        return;
    }
    let w = c.arg(1);
    let y = c.dst(0);
    let window = Window {
        groups: (c.attr(0) as u32).max(1),
        taps: w.dim(2).max(1),
        stride: c.attr(2) as u32,
        dilation: c.attr(3) as u32,
        pad: c.attr(4) as u32,
        pitch: (c.attr(5) as u32).max(1),
        crop: c.attr(6) as u32,
    };
    let m = w.dim(0) / window.groups;
    let k = w.dim(1) * window.taps;
    // Skip fully cropped columns, even when the left crop is very large.
    let width = y.dim(2).max(1);
    let n = (width + window.crop % window.pitch).div_ceil(window.pitch);
    if c.in_loop() || width < window.pitch || m < 8 || n < 8 || k < 8 {
        let x = c.arg(0);
        let bias = c.arg(2);
        let per_group = (y.dim(1) / window.groups).max(1);
        let mut i = global();
        while i < y.len {
            let row = i / width;
            let f = row % y.dim(1).max(1);
            let q = i % width + window.crop;
            let base = (row / per_group) * w.dim(1) * x.dim(2);
            let filter = (f * window.pitch + q % window.pitch) * k;
            let col = q / window.pitch;
            let mut sum = 0.;
            for d in 0..k {
                let v = window.sample(c, x, base, col, d);
                sum = float::fma_rn_f32(c.read_f(w, filter + d), v, sum);
            }
            c.put_f(y, i, finish(c, bias, f, k, sum));
            i += blocks() * 128;
        }
        return;
    }
    // Small signals often leave too few tiles to keep the SMs busy.
    if n <= 256 {
        tiled::<2, 2>(c, window, m, n, k);
    } else {
        tiled::<8, 4>(c, window, m, n, k);
    }
}

#[inline(always)]
fn signal_input(c: Context, t: Tensor) -> bool {
    t.kind == F32
        && t.rank == 3
        && t.len != 0
        && t.base <= c.data_len
        && t.len <= c.data_len - t.base
        && index::valid(t)
}

// Each block forms the sliding window in shared storage only. Prepared
// shapes have m phase rows per group, k channels times taps, and n useful
// columns. Here width >= pitch, so m*n across all groups and batches is
// below 3*y.len, even for an unaligned crop and a partial last column.
#[device]
fn tiled<const ROWS: usize, const COLS: usize>(c: Context, window: Window, m: u32, n: u32, k: u32) {
    static mut A: SharedArray<f32, 2112> = SharedArray::UNINIT;
    static mut B: SharedArray<f32, 2048> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut A) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut B) };
    let x = c.arg(0);
    let w = c.arg(1);
    let bias = c.arg(2);
    let y = c.dst(0);
    // Validate the two contiguous spans once, before the inner dot products.
    if !signal_input(c, x)
        || !signal_input(c, w)
        || w.dim(1) as u64 * window.groups as u64 != x.dim(1) as u64
    {
        c.fail();
        return;
    }
    // SAFETY: all below offsets are relative to the two read-only spans.
    let signal = unsafe { c.data.add(x.base as usize) };
    let filters = unsafe { c.data.add(w.base as usize) };
    let rows = ROWS as u32 * 8;
    let cols = COLS as u32 * 16;
    // Two rows per warp. Adjacent rows use alternating shared banks.
    let stride = rows + 2;
    let length = x.dim(2);
    let taps = window.taps.max(1);
    let reciprocal = u32::MAX / taps;
    let pitch = window.pitch.max(1);
    let offset = window.crop / pitch;
    let shift = window.crop % pitch;
    let across = n.div_ceil(cols).max(1);
    let tiles = (across * m.div_ceil(rows)).max(1);
    let tid = lane();
    let r = tid / 16;
    let s = tid % 16;
    let mut tile = block();
    while tile < x.dim(0) * window.groups * tiles {
        let z = tile / tiles;
        let row = tile % tiles / across * rows;
        let col = tile % across * cols;
        let group = z % window.groups.max(1);
        let base = z * w.dim(1) * length;
        // Saturate far-right positions before narrowing. A negative origin
        // wraps back into range only when the tap clears the left pad.
        let q = offset + col + tid % cols;
        let pos = (q as u64 * window.stride as u64).min((window.pad + length) as u64);
        let origin = (pos as u32).wrapping_sub(window.pad);
        let mut sums = [[0.0f32; COLS]; ROWS];
        let mut start = 0;
        loop {
            // Prefetch the next panel while accumulating the previous one.
            // The final iteration only drains the last panel.
            let stage = start / 16 % 2;
            let mut weights = [0.0f32; ROWS];
            let mut inputs = [[0.0f32; 2]; COLS];
            if start < k {
                // SAFETY: each of the 128 lanes stores one cell per eight rows
                // and per eight columns. Padded rows and terms have zero weight.
                #[unroll]
                for j in 0..ROWS {
                    let p = tid / 16 + j as u32 * 8;
                    let d = tid % 16;
                    let v = if row + p < m && start + d < k {
                        let at = (group * m + row + p) * k + start + d;
                        f32::from_bits(unsafe { *filters.add(at as usize) })
                    } else {
                        0.
                    };
                    weights[j] = v;
                }
                #[unroll]
                for j in 0..COLS * 2 {
                    let d = tid / cols + j as u32 * (128 / cols);
                    let l = start + d;
                    // floor((2^32-1)/taps) underestimates l/taps by less
                    // than one. Correct it once, also for powers of two.
                    let approx = (l as u64 * reciprocal as u64 >> 32) as u32;
                    let channel = approx + (l - approx * taps >= taps) as u32;
                    let tap = l - channel * taps;
                    let at = origin.wrapping_add(tap * window.dilation);
                    let v = if l < k && at < length {
                        // SAFETY: channel < w.dim(1), z selects one complete
                        // group and the padded sample is inside this channel.
                        let index = base + channel * length + at;
                        f32::from_bits(unsafe { *signal.add(index as usize) })
                    } else {
                        0.
                    };
                    inputs[j / 2][j % 2] = v;
                }
            }
            if start != 0 {
                let prev = (stage ^ 1) * 16;
                let left = unsafe { left.add((prev * stride) as usize) };
                let right = unsafe { right.add((prev * cols) as usize) };
                #[unroll]
                for d in 0..16u32 {
                    let mut samples = [0.0f32; COLS];
                    #[unroll]
                    for j in 0..COLS {
                        samples[j] = unsafe { *right.add((d * cols + s) as usize + j * 16) };
                    }
                    #[unroll]
                    for i in 0..ROWS {
                        let a = unsafe { *left.add((d * stride + r) as usize + i * 8) };
                        #[unroll]
                        for j in 0..COLS {
                            sums[i][j] = float::fma_rn_f32(a, samples[j], sums[i][j]);
                        }
                    }
                }
            }
            if start >= k {
                break;
            }
            // Each lane owns one cell every eight rows / 128 linear samples.
            // The barrier makes these cells readable and retires all readers
            // of the other stage before it is reused on the next iteration.
            let a = ((stage * 16 + s) * stride + r) as usize;
            let b = (stage * 16 * cols + tid) as usize;
            #[unroll]
            for j in 0..ROWS {
                unsafe { *left.add(a + j * 8) = weights[j] };
            }
            #[unroll]
            for j in 0..COLS * 2 {
                unsafe { *right.add(b + j * 128) = inputs[j / 2][j % 2] };
            }
            thread::sync_threads();
            start += 16;
        }
        // A subsequent output tile starts at stage zero again.
        thread::sync_threads();
        #[unroll]
        for i in 0..ROWS {
            let p = row + r + i as u32 * 8;
            if p < m {
                let f = (group * m + p) / pitch;
                let out = (z * (m / pitch) + p / pitch) * y.dim(2);
                #[unroll]
                for j in 0..COLS {
                    let q = col + s + j as u32 * 16;
                    if q < n {
                        let at = (q * pitch + p % pitch).wrapping_sub(shift);
                        if at < y.dim(2) {
                            c.put_f(y, out + at, finish(c, bias, f, k, sums[i][j]));
                        }
                    }
                }
            }
        }
        tile += blocks();
    }
}

#[device]
pub(super) fn resize(c: Context) {
    if c.tasks() == 0 {
        return;
    }
    let x = c.arg(0);
    let scales = c.arg(2);
    let y = c.dst(0);
    let d = x.rank.saturating_sub(1);
    let width = x.dim(d).max(1);
    let len = y.dim(d).max(1);
    let mode = c.attr(0);
    let scale = if scales.len == 0 {
        float::div_rn_f32(len as f32, width as f32)
    } else {
        c.read_f(scales, d)
    };
    let mut i = global();
    while i < y.len {
        let base = (i / len) * width;
        let j = (i % len) as f32;
        if mode == 0 {
            let k = (float::div_rn_f32(j, scale) as u32).min(width - 1);
            c.copy_elem(y, i, x, base + k);
        } else {
            let pos = if mode == 2 && len == 1 {
                0.
            } else if mode == 3 {
                let v = float::mul_rn_f32(j, (width - 1) as f32);
                float::div_rn_f32(v, (len - 1).max(1) as f32)
            } else {
                float::div_rn_f32(j + 0.5, scale) - 0.5
            };
            let pos = pos.max(0.).min((width - 1) as f32);
            let k = (pos as u32).min(width - 1);
            let t = pos - k as f32;
            let a = float::mul_rn_f32(1. - t, c.read_f(x, base + k));
            let b = float::mul_rn_f32(t, c.read_f(x, base + (k + 1).min(width - 1)));
            c.put_f(y, i, float::add_rn_f32(a, b));
        }
        i += blocks() * 128;
    }
}
