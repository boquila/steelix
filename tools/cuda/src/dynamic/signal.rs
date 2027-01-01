//! Device-side shapes for signal operators. The importer already projects
//! LSTM inputs and packs the convolution filters and Fourier coefficients.
use super::*;
use cuda_device::float;

#[device]
fn prepare_convolution(c: Context, mut x: Tensor) {
    let w = c.arg(1);
    let bias = c.arg(2);
    let groups = c.attr(0) as u32;
    let taps = c.attr(1) as u32;
    let stride = c.attr(2) as u32;
    let dilation = c.attr(3) as u32;
    let pitch = c.attr(5) as u32;
    if c.inputs() > 3
        || x.rank != 3
        || w.kind != F32
        || w.rank != 3
        || x.dim(2) == 0
        || w.dim(1) == 0
        || taps == 0
        || w.dim(2) != taps
        || groups == 0
        || groups > LIMIT
        || stride == 0
        || stride > LIMIT
        || dilation == 0
        || taps as u64 * dilation as u64 > LIMIT as u64
        || pitch == 0
        || pitch > LIMIT
        || c.attr(4) as u32 > LIMIT
        || c.attr(6) as u32 > LIMIT
        || x.dim(1) as u64 != w.dim(1) as u64 * groups as u64
    {
        c.fail();
        return;
    }
    let filters = w.dim(0) / pitch;
    let width = (x.dim(2) as i64 * pitch as i64 + c.attr(7) as i64) / stride as i64;
    if w.dim(0) % pitch != 0
        || filters == 0
        || filters % groups != 0
        || width < 1
        || width > LIMIT as i64
        || (bias.kind != 0 && (bias.kind != F32 || bias.rank != 1 || bias.len != filters))
    {
        c.fail();
        return;
    }
    x.set(1, filters);
    x.set(2, width as u32);
    c.dispatch(c.alloc(0, x).len);
}

#[device]
fn prepare_resize(c: Context, mut x: Tensor) {
    if c.inputs() < 3 || c.inputs() > 4 || x.rank == 0 || c.attr(0) as u32 > 3 {
        c.fail();
        return;
    }
    let d = x.rank - 1;
    let scales = c.arg(2);
    let sizes = c.arg(3);
    let explicit = sizes.kind != 0;
    let v = if explicit { sizes } else { scales };
    if x.dim(d) == 0
        || v.rank != 1
        || v.len != x.rank
        || (explicit && (sizes.kind != I64 || scales.len != 0))
        || (!explicit && scales.kind != F32)
    {
        c.fail();
        return;
    }
    for i in 0..d {
        if (explicit && c.read_i(v, i) != x.dim(i) as i64) || (!explicit && c.read_f(v, i) != 1.0) {
            c.fail();
            return;
        }
    }
    let length = if explicit {
        let n = c.read_i(v, d);
        if n < 1 || n > LIMIT as i64 {
            c.fail();
            return;
        }
        n as u32
    } else {
        let n = float::mul_rn_f32(x.dim(d) as f32, c.read_f(v, d));
        if !(n >= 1.0 && n <= LIMIT as f32) {
            c.fail();
            return;
        }
        n as u32
    };
    x.set(d, length);
    c.dispatch(c.alloc(0, x).len);
}

#[device]
fn prepare_lstm(c: Context, mut x: Tensor) {
    let r = c.arg(1);
    let bias = c.arg(2);
    let lengths = c.arg(3);
    let batch = x.dim(1);
    let dirs = if c.attr(0) == 2 { 2 } else { 1 };
    let h = r.dim(1);
    if c.outputs() > 3
        || c.attr(0) as u32 > 2
        || x.rank != 3
        || batch == 0
        || r.kind != F32
        || r.rank != 3
        || r.dim(0) != dirs
        || h == 0
        || h > 1024
        || r.dim(2) != 4 * h
        || x.dim(2) != dirs * 4 * h
        || (bias.kind != 0
            && (bias.kind != F32 || bias.rank != 2 || bias.dim(0) != dirs || bias.dim(1) != 8 * h))
        || (lengths.kind != 0 && (lengths.kind != I64 || lengths.rank != 1 || lengths.len != batch))
    {
        c.fail();
        return;
    }
    for j in 4..c.inputs() {
        let state = c.arg(j);
        if state.kind != 0
            && (state.kind != F32
                || state.rank != 3
                || state.dim(0) != dirs
                || state.dim(1) != batch
                || state.dim(2) != h)
        {
            c.fail();
            return;
        }
    }
    x.rank = 4;
    x.set(1, dirs);
    x.set(2, batch);
    x.set(3, h);
    c.alloc(0, x);
    x.rank = 3;
    x.set(0, dirs);
    x.set(1, batch);
    x.set(2, h);
    for j in 1..c.outputs() {
        c.alloc(j, x);
    }
    // Even an empty sequence must return the initial states.
    c.dispatch(batch * dirs);
}

#[inline(always)]
fn complex_table(t: Tensor, size: u32) -> bool {
    t.kind == F32 && t.rank == 2 && t.dim(0) == size && t.dim(1) == 2
}

#[device]
fn prepare_stft(c: Context, mut x: Tensor) {
    let step = c.arg(1);
    let window = c.arg(2);
    let n = c.arg(3).dim(0);
    if !(x.rank == 2 || x.rank == 3 && x.dim(2) == 1)
        || step.kind != I64
        || step.len != 1
        || n == 0
        || n > 1024
        || x.dim(1) < n
        || c.attr(0) as u32 > 1
        || (window.kind != 0 && (window.kind != F32 || window.rank != 1 || window.len != n))
    {
        c.fail();
        return;
    }
    let hop = c.read_i(step, 0);
    let mut m = n;
    if n & (n - 1) != 0 {
        m = 1;
        while m < 2 * n - 1 {
            m *= 2;
        }
    }
    if hop <= 0
        || c.inputs() != (if m == n { 4 } else { 6 })
        || !complex_table(c.arg(c.inputs() - 1), m)
        || (m != n && (!complex_table(c.arg(3), n) || !complex_table(c.arg(4), m)))
    {
        c.fail();
        return;
    }
    let frames = ((x.dim(1) - n) as i64 / hop) as u32 + 1;
    x.rank = 4;
    x.set(1, frames);
    x.set(2, if c.attr(0) == 0 { n } else { n / 2 + 1 });
    x.set(3, 2);
    c.alloc(0, x);
    c.dispatch(frames * x.dim(0));
}

#[device]
pub(super) fn prepare_signal(c: Context) {
    if c.in_loop()
        || c.inputs() < 2
        || c.inputs() > 6
        || c.outputs() == 0
        || (c.op != op::LSTM && c.outputs() != 1)
        || c.arg(0).kind != F32
    {
        c.fail();
        return;
    }
    for i in 0..c.inputs() {
        let t = c.arg(i);
        if (t.kind == 0 && (t.len != 0 || t.rank != 0))
            || (t.kind != 0
                && (!index::valid(t)
                    || t.base > c.data_len
                    || (t.len << (t.wide() as u32)) > c.data_len - t.base))
        {
            c.fail();
            return;
        }
    }
    match c.op {
        op::CONV | op::CONVTRANSPOSE => prepare_convolution(c, c.arg(0)),
        op::RESIZE => prepare_resize(c, c.arg(0)),
        op::LSTM => prepare_lstm(c, c.arg(0)),
        op::STFT => prepare_stft(c, c.arg(0)),
        _ => c.fail(),
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    float::div_rn_f32(1.0, 1.0 + crate::exp(-x))
}

// One block processes a complete direction and batch row. Alternate two
// hidden-state pages so each time step needs only one block barrier.
#[device]
pub(super) fn recur(c: Context) {
    static mut STATE: SharedArray<f32, 3072> = SharedArray::UNINIT;
    let state = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STATE) };
    let rows = c.tasks();
    if block() >= rows {
        return;
    }
    let threads = thread::blockDim_x();
    let x = c.arg(0);
    let r = c.arg(1);
    let bias = c.arg(2);
    let lengths = c.arg(3);
    let initial_h = c.arg(4);
    let initial_c = c.arg(5);
    let y = c.dst(0);
    let steps = x.dim(0);
    let batch = x.dim(1);
    let dirs = r.dim(0);
    let h = r.dim(1);
    if h == 0 || h > 1024 || batch == 0 || dirs == 0 || dirs > 2 {
        c.fail();
        return;
    }
    // Validate the entire recurrent matrix once, outside the time loop.
    let words = dirs * h * 4 * h;
    if r.kind != F32
        || r.len != words
        || r.base > c.data_len
        || words > c.data_len - r.base
        || rows as u64 != batch as u64 * dirs as u64
    {
        c.fail();
        return;
    }
    // SAFETY: all words of the packed [dirs, h, 4*h] matrix are live
    // inputs. They cannot overlap this operation's output buffers.
    let weights = unsafe { c.data.add(r.base as usize) };
    let mut row = block();
    while row < rows {
        let d = row / batch;
        let b = row % batch;
        let reverse = d == 1 || c.attr(0) == 1;
        let base = row * h;
        // All lanes read the same immutable length before using any barriers.
        let count = if lengths.kind == 0 {
            steps
        } else {
            let n = c.read_i(lengths, b);
            if n < 0 || n > steps as i64 {
                c.fail();
                return;
            }
            n as u32
        };
        let mut i = lane();
        while i < h {
            let a = if initial_h.kind == 0 {
                0.0
            } else {
                c.read_f(initial_h, base + i)
            };
            let b0 = if initial_c.kind == 0 {
                0.0
            } else {
                c.read_f(initial_c, base + i)
            };
            // SAFETY: i < h <= 1024. The third page is private to the
            // lane owning the channel, including across grid-stride rows.
            unsafe {
                *state.add(i as usize) = a;
                *state.add(2048 + i as usize) = b0;
            }
            i += threads;
        }
        thread::sync_threads();
        let mut front = 0usize;
        if threads == h * 2 && h.is_multiple_of(32) && count != 0 {
            // SAFETY: exactly 2 lanes cover each channel, h is
            // warp-aligned and r's entire span was checked above.
            unsafe { gate_steps(c, state, weights, r.base, row, count, h, reverse) };
            front = (count as usize & 1) * 1024;
        } else {
            for t in 0..count {
                let time = if reverse { count - 1 - t } else { t };
                let at = ((time * batch + b) * dirs + d) * 4 * h;
                let mut j = lane();
                while j < h {
                    let mut v = [0.0f32; 4];
                    // Issue several independent rows of coalesced loads while
                    // preserving each gate's left-to-right sequence of FP32 FMAs.
                    let mut k = 0;
                    while k + 2 <= h {
                        #[unroll]
                        for q in 0..2u32 {
                            let at = k + q;
                            let weight = (d * h + at) * 4 * h + j;
                            // SAFETY: at and j are below h and d is below dirs.
                            // The largest offset is dirs*h*4*h - 1. The active
                            // hidden page fits 1024 channels.
                            let prev = unsafe { *state.add(front + at as usize) };
                            #[unroll]
                            for g in 0..4 {
                                let pos = weight + g as u32 * h;
                                let bits = unsafe { *weights.add(pos as usize) };
                                v[g] = float::fma_rn_f32(prev, f32::from_bits(bits), v[g]);
                            }
                        }
                        k += 2;
                    }
                    for k in k..h {
                        // SAFETY: front is 0 or 1024, and k is below 1024.
                        let prev = unsafe { *state.add(front + k as usize) };
                        let weight = (d * h + k) * 4 * h + j;
                        #[unroll]
                        for g in 0..4 {
                            v[g] =
                                float::fma_rn_f32(prev, c.read_f(r, weight + g as u32 * h), v[g]);
                        }
                    }
                    #[unroll]
                    for g in 0..4 {
                        let channel = j + g as u32 * h;
                        v[g] += c.read_f(x, at + channel);
                        if bias.kind != 0 {
                            let k = d * 8 * h + channel;
                            v[g] += c.read_f(bias, k) + c.read_f(bias, k + 4 * h);
                        }
                    }
                    // ONNX orders gates as input, output, forget, cell.
                    // SAFETY: j < 1024. No lane reads the back page until
                    // all lanes finish this step and swap front and back.
                    let cell = unsafe { state.add(2048 + j as usize) };
                    let next_c = float::mul_rn_f32(sigmoid(v[2]), unsafe { *cell })
                        + float::mul_rn_f32(sigmoid(v[0]), crate::map::tanh(v[3]));
                    let next_h = float::mul_rn_f32(sigmoid(v[1]), crate::map::tanh(next_c));
                    unsafe {
                        *cell = next_c;
                        *state.add((front ^ 1024) + j as usize) = next_h;
                    }
                    c.put_f(y, time * rows * h + base + j, next_h);
                    j += threads;
                }
                thread::sync_threads();
                front ^= 1024;
            }
        }
        let mut j = lane();
        while j < h {
            for t in count..steps {
                c.put_f(y, t * rows * h + base + j, 0.0);
            }
            // SAFETY: these are the same channel's initialized pages.
            if c.outputs() >= 2 {
                c.put_f(c.dst(1), base + j, unsafe {
                    *state.add(front + j as usize)
                });
            }
            if c.outputs() >= 3 {
                c.put_f(c.dst(2), base + j, unsafe { *state.add(2048 + j as usize) });
            }
            j += threads;
        }
        row += blocks();
    }
}

// One block per sequence and direction. Keep channel state in the
// owner lane and combine gates within the warp, never across blocks.
#[device]
unsafe fn gate_steps(
    c: Context,
    state: *mut f32,
    weights: *const u32,
    offset: u32,
    row: u32,
    count: u32,
    h: u32,
    reverse: bool,
) {
    let x = c.arg(0);
    let bias = c.arg(2);
    let y = c.dst(0);
    let batch = x.dim(1);
    let rows = c.tasks();
    let d = row / batch;
    let projection = (row % batch * (rows / batch) + d) * 4 * h;
    // Rotate ownership to start most coalesced reads at a 32-byte
    // boundary, even when the matrix begins on an odd word.
    let shift = 0u32.wrapping_sub(offset) & 7;
    let j = lane() / 32 * 16 + lane() % 16 + shift;
    let j = if j >= h { j - h } else { j };
    // Pair lanes 16 apart. Low lanes own input and candidate,
    // high lanes own output and forget.
    let side = warp::lane_id() / 16;
    let cols = [side * h + j, (3 - side) * h + j];
    let owner = side != 0;
    let mut add = [0.0f32; 2];
    if bias.kind != 0 {
        #[unroll]
        for g in 0..2 {
            let i = d * 8 * h + cols[g];
            add[g] = c.read_f(bias, i) + c.read_f(bias, i + 4 * h);
        }
    }
    let mut cell = if owner {
        unsafe { *state.add(2048 + j as usize) }
    } else {
        0.0
    };
    for t in 0..count {
        let time = if reverse { count - 1 - t } else { t };
        let at = time * rows * 4 * h + projection;
        let front = (t as usize & 1) * 1024;
        let mut v = [0.0f32; 2];
        let mut k = 0;
        while k < h {
            #[unroll]
            for q in 0..4u32 {
                let i = k + q;
                let base = (d * h + i) * 4 * h;
                // SAFETY: the unroll divides h. All column indices are
                // below 4*h. Every lane reads the completed front page.
                let prev = unsafe { *state.add(front + i as usize) };
                #[unroll]
                for g in 0..2 {
                    let bits = unsafe { *weights.add((base + cols[g]) as usize) };
                    v[g] = float::fma_rn_f32(prev, f32::from_bits(bits), v[g]);
                }
            }
            k += 4;
        }
        #[unroll]
        for g in 0..2 {
            v[g] += c.read_f(x, at + cols[g]);
            if bias.kind != 0 {
                v[g] += add[g];
            }
        }
        let output_gate = sigmoid(v[0]);
        let forget_gate = sigmoid(v[1]);
        // The channel owner receives its already rounded input term.
        let input = float::mul_rn_f32(output_gate, crate::map::tanh(v[1]));
        let input_term = warp::shuffle_xor_f32(input, 16);
        if owner {
            cell = float::mul_rn_f32(forget_gate, cell) + input_term;
            let hidden = float::mul_rn_f32(output_gate, crate::map::tanh(cell));
            // SAFETY: each channel has exactly one owner. The normal
            // epilogue reads the final cell only after the barrier.
            unsafe {
                *state.add((front ^ 1024) + j as usize) = hidden;
                if t + 1 == count {
                    *state.add(2048 + j as usize) = cell;
                }
            }
            c.put_f(y, time * rows * h + row * h + j, hidden);
        }
        thread::sync_threads();
    }
}

type Complex = [f32; 2];

#[inline(always)]
fn coefficient(c: Context, t: Tensor, i: u32) -> Complex {
    [c.read_f(t, i * 2), c.read_f(t, i * 2 + 1)]
}

#[inline(always)]
fn cmul(a: Complex, b: Complex) -> Complex {
    // Keep the separately rounded products used to build the host filter.
    [
        float::mul_rn_f32(a[0], b[0]) - float::mul_rn_f32(a[1], b[1]),
        float::mul_rn_f32(a[0], b[1]) + float::mul_rn_f32(a[1], b[0]),
    ]
}

// SAFETY: the two disjoint planes hold 2048 entries each. The butterflies,
// permutations and frequency bins below all use indices less than m <= 2048.
#[inline(always)]
unsafe fn wave_read(w: *mut f32, i: u32) -> Complex {
    unsafe { [*w.add(i as usize), *w.add(2048 + i as usize)] }
}

#[inline(always)]
unsafe fn wave_write(w: *mut f32, i: u32, v: Complex) {
    unsafe {
        *w.add(i as usize) = v[0];
        *w.add(2048 + i as usize) = v[1];
    }
}

// Each block owns a frame. Non-power-of-two frames use the importer's
// Bluestein coefficients and two passes through the same radix-2 loop.
#[device]
pub(super) fn spectrum(c: Context) {
    static mut WAVE: SharedArray<f32, 4096> = SharedArray::UNINIT;
    let wave = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WAVE) };
    let x = c.arg(0);
    let window = c.arg(2);
    let chirp = c.arg(3);
    let filter = c.arg(4);
    let roots = c.arg(c.inputs().saturating_sub(1));
    let y = c.dst(0);
    let n = chirp.dim(0);
    let m = roots.dim(0);
    let bins = y.dim(2);
    let frames = y.dim(1);
    if frames == 0 || n == 0 || n > m || m > 2048 || m & (m - 1) != 0 || bins > n {
        c.fail();
        return;
    }
    let hop = c.read_i(c.arg(1), 0).min(x.dim(1) as i64) as u32;
    let shift = (m.leading_zeros() + 1).min(31);
    let passes = if m == n { 1 } else { 2 };
    let mut frame = block();
    while frame < c.tasks() {
        let first = frame / frames * x.dim(1) + frame % frames * hop;
        for pass in 0..passes {
            let mut i = lane();
            while i < m {
                let j = i.reverse_bits() >> shift;
                if pass == 0 {
                    let mut v = [0.0, 0.0];
                    if i < n {
                        let mut sample = c.read_f(x, first + i);
                        if window.kind != 0 {
                            sample *= c.read_f(window, i);
                        }
                        v = if m == n {
                            [sample, 0.0]
                        } else {
                            let phase = coefficient(c, chirp, i);
                            [sample * phase[0], sample * phase[1]]
                        };
                    }
                    // SAFETY: bit reversal permutes 0..m (including m=1).
                    unsafe { wave_write(wave, j, v) };
                } else if i <= j {
                    // SAFETY: each reversal pair has just one owner. Read
                    // both endpoints before writing either one in place.
                    unsafe {
                        let u = cmul(wave_read(wave, i), coefficient(c, filter, i));
                        let v = cmul(wave_read(wave, j), coefficient(c, filter, j));
                        wave_write(wave, i, v);
                        wave_write(wave, j, u);
                    }
                }
                i += 128;
            }
            thread::sync_threads();
            let mut half = 1u32;
            while half < m {
                let mut p = lane();
                while p < m / 2 {
                    let t = p & (half - 1);
                    let a = 2 * p - t;
                    let k = t * (m / (2 * half));
                    // SAFETY: each butterfly owns both a and a + half
                    // within one 2*half chunk. Stages are synchronized.
                    unsafe {
                        let u = wave_read(wave, a);
                        let v = wave_read(wave, a + half);
                        let lo = cmul(coefficient(c, roots, k), v);
                        let hi = cmul(coefficient(c, roots, k + m / 2), v);
                        wave_write(wave, a, [u[0] + lo[0], u[1] + lo[1]]);
                        wave_write(wave, a + half, [u[0] + hi[0], u[1] + hi[1]]);
                    }
                    p += 128;
                }
                thread::sync_threads();
                half *= 2;
            }
        }
        let mut i = lane();
        while i < bins {
            // SAFETY: bins <= n <= m. The inverse uses frequency reversal.
            let j = if m == n { i } else { (m - i) & (m - 1) };
            let mut v = unsafe { wave_read(wave, j) };
            if m != n {
                v = cmul(v, coefficient(c, chirp, i));
                v[0] = float::div_rn_f32(v[0], m as f32);
                v[1] = float::div_rn_f32(v[1], m as f32);
            }
            let at = (frame * bins + i) * 2;
            c.put_f(y, at, v[0]);
            c.put_f(y, at + 1, v[1]);
            i += 128;
        }
        thread::sync_threads();
        frame += blocks();
    }
}
