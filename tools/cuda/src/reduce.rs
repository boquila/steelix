//! Row and column reductions, probability normalization and vector norms.
use crate::exp;
use cuda_device::{
    SharedArray,
    float::{add_rn_f32, sqrt_rn_f32},
    kernel, thread, warp,
};

/// Use one lane per pair instead of a whole warp for complex magnitudes.
///
/// # Safety
/// Launch one thread per output in 1D. A 16-byte aligned input holds 2*len
/// floats, the disjoint output holds len floats. Both lengths fit in 2^28.
#[kernel]
pub unsafe fn magnitude(x: *const f32, out: *mut f32, len: u32) {
    let i = crate::index();
    if i < len {
        let [a, b] = unsafe { (*x.cast::<cuda_device::vector::F32x2>().add(i as usize)).0 };
        unsafe { *out.add(i as usize) = sqrt_rn_f32(a * a + b * b) };
    }
}

/// Read groups of eight adjacent channels, then transpose the 32 partial
/// sums per channel. Each warp finishes one sum in the same order as reduce.
///
/// # Safety
/// Launch ceil(rows / 8) blocks of 256 threads. Input and output are
/// disjoint and hold rows * width and rows floats. Positive dimensions,
/// inner divides rows, input length at most 2^28. Kind 0 sums, 1 averages.
#[kernel]
pub unsafe fn reduce_columns(
    x: *const f32,
    out: *mut f32,
    rows: u32,
    width: u32,
    inner: u32,
    kind: u32,
) {
    static mut SUMS: SharedArray<f32, 256> = SharedArray::UNINIT;
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let first = thread::blockIdx_x() * 8;
    let tid = thread::threadIdx_x();
    let part = tid / 8;
    let col = tid % 8;
    let row = first + col;
    let mut sum = 0.0;
    if row < rows {
        let base = row / inner * width * inner + row % inner;
        // Full groups keep the loads independent of the tail predicate.
        #[unroll(8)]
        for i in 0..width / 32 {
            let pos = base + (i * 32 + part) * inner;
            sum += unsafe { *x.add(pos as usize) };
        }
        let j = width / 32 * 32 + part;
        if j < width {
            sum += unsafe { *x.add((base + j * inner) as usize) };
        }
    }

    // XOR the channel with the upper three bits of the partial index.
    // Both sides of the transpose use all 32 banks once per warp.
    let write = part * 8 + (col ^ (part / 4));
    unsafe { *sums.add(write as usize) = sum };
    thread::sync_threads();
    let lane = warp::lane_id();
    let warp = tid / 32;
    let read = lane * 8 + (warp ^ (lane / 4));
    let total = warp::reduce_sum_f32(unsafe { *sums.add(read as usize) });
    let dst = first + warp;
    if lane == 0 && dst < rows {
        let value = if kind == 1 {
            total / width as f32
        } else {
            total
        };
        unsafe { *out.add(dst as usize) = value };
    }
}

const MEAN: u32 = 1;
const L2: u32 = 2;
const MAX: u32 = 3;
const ARG_MAX: u32 = 4;

#[inline(always)]
fn row_index() -> u32 {
    // The global thread index can exceed u32 even for a legal tensor.
    thread::blockIdx_x() * (thread::blockDim_x() / 32) + thread::threadIdx_x() / 32
}

#[inline(always)]
fn row_start(row: u32, width: u32, inner: u32) -> u32 {
    row / inner * width * inner + row % inner
}

/// # Safety
/// Launch a 1D grid of whole warps covering `rows`. The disjoint buffers
/// contain `rows * width` inputs and `rows` outputs. All dimensions are
/// positive, `inner` divides `rows`, and the input length is at most 2^28.
#[kernel]
pub unsafe fn reduce(x: *const f32, out: *mut f32, rows: u32, width: u32, inner: u32, kind: u32) {
    let row = row_index();
    if row >= rows {
        return;
    }
    let base = row_start(row, width, inner);
    let mut j = warp::lane_id();
    let result = if kind == MAX || kind == ARG_MAX {
        let mut best = f32::NEG_INFINITY;
        let mut first = 0;
        while j < width {
            let v = unsafe { *x.add((base + j * inner) as usize) };
            if v > best {
                best = v;
                first = j;
            }
            j += 32;
        }
        let peak = warp::reduce_max_f32(best);
        if kind == ARG_MAX || peak == 0.0 {
            // Lane order differs from element order across successive tiles.
            // Only keep candidates from lanes that reached the global peak.
            let mut winner = if best == peak { first } else { u32::MAX };
            let mut offset = 16;
            while offset > 0 {
                winner = winner.min(warp::shuffle_xor(winner, offset));
                offset /= 2;
            }
            if kind == ARG_MAX {
                winner as f32
            } else {
                // Preserve the first zero's sign, as on CPU.
                unsafe { *x.add((base + winner * inner) as usize) }
            }
        } else {
            peak
        }
    } else {
        let mut sum = 0.0;
        while j < width {
            let v = unsafe { *x.add((base + j * inner) as usize) };
            sum += if kind == L2 { v * v } else { v };
            j += 32;
        }
        let total = warp::reduce_sum_f32(sum);
        match kind {
            MEAN => total / width as f32,
            L2 => sqrt_rn_f32(total),
            _ => total,
        }
    };
    if warp::lane_id() == 0 {
        unsafe { *out.add(row as usize) = result };
    }
}

/// # Safety
/// Same launch and shape requirements as [`reduce`], but the output must
/// have the same size as the input.
#[kernel]
pub unsafe fn softmax(x: *const f32, out: *mut f32, rows: u32, width: u32, inner: u32) {
    let row = row_index();
    if row >= rows {
        return;
    }
    let base = row_start(row, width, inner);
    let mut j = warp::lane_id();
    let mut peak = f32::NEG_INFINITY;
    while j < width {
        let v = unsafe { *x.add((base + j * inner) as usize) };
        peak = peak.max(v);
        j += 32;
    }
    peak = warp::reduce_max_f32(peak);
    let mut sum = 0.0;
    j = warp::lane_id();
    while j < width {
        let v = unsafe { *x.add((base + j * inner) as usize) };
        sum += exp(v - peak);
        j += 32;
    }
    let inv = 1.0 / warp::reduce_sum_f32(sum);
    // Recomputing one exponential avoids writing a temporary row to global memory.
    j = warp::lane_id();
    while j < width {
        let i = (base + j * inner) as usize;
        unsafe { *out.add(i) = exp(*x.add(i) - peak) * inv };
        j += 32;
    }
}

#[inline(always)]
unsafe fn inv_rms(x: *const f32, base: u32, width: u32, mean: f32, epsilon: f32) -> f32 {
    let mut sum = 0.0;
    let mut j = warp::lane_id();
    while j < width {
        let v = unsafe { *x.add((base + j) as usize) } - mean;
        sum += v * v;
        j += 32;
    }
    1.0 / sqrt_rn_f32(warp::reduce_sum_f32(sum) / width as f32 + epsilon)
}

/// # Safety
/// Launch one whole warp per contiguous row in a 1D grid. Both `x` and
/// `out` must hold `rows * width` values (at most 2^28). Scale and bias
/// must each hold `width` values. No input may overlap the output.
#[kernel]
pub unsafe fn layer_norm(
    x: *const f32,
    scale: *const f32,
    bias: *const f32,
    out: *mut f32,
    rows: u32,
    width: u32,
    epsilon: f32,
) {
    let row = row_index();
    if row >= rows {
        return;
    }
    let base = row * width;
    // Two independent accumulators per lane reduce the dependency chain.
    let mut a = 0.0;
    let mut b = 0.0;
    let mut j = warp::lane_id();
    while j < width {
        a += unsafe { *x.add((base + j) as usize) };
        if j + 32 < width {
            b += unsafe { *x.add((base + j + 32) as usize) };
        }
        j += 64;
    }
    let mean = warp::reduce_sum_f32(a + b) / width as f32;
    let inv = unsafe { inv_rms(x, base, width, mean, epsilon) };
    j = warp::lane_id();
    while j < width {
        let i = (base + j) as usize;
        unsafe {
            *out.add(i) = (*x.add(i) - mean) * inv * *scale.add(j as usize) + *bias.add(j as usize);
        }
        j += 32;
    }
}

/// # Safety
/// Same launch and shape requirements as [`layer_norm`], without bias.
#[kernel]
pub unsafe fn rms_norm(
    x: *const f32,
    scale: *const f32,
    out: *mut f32,
    rows: u32,
    width: u32,
    epsilon: f32,
) {
    let row = row_index();
    if row >= rows {
        return;
    }
    let base = row * width;
    let inv = unsafe { inv_rms(x, base, width, 0.0, epsilon) };
    let mut j = warp::lane_id();
    while j < width {
        let i = (base + j) as usize;
        unsafe { *out.add(i) = *x.add(i) * inv * *scale.add(j as usize) };
        j += 32;
    }
}

// Match the original unrolled kernels. The first two squares have one
// rounding between them. Keep it on stripe 1 even when the previous
// normalization produced these values in registers.
#[cuda_device::device]
fn stripe_inverse<const N: usize>(v: &[f32; N], width: u32, epsilon: f32) -> f32 {
    use cuda_device::float::{fma_rn_f32, mul_rn_f32};
    let square = mul_rn_f32(v[1], v[1]);
    let mut sum = fma_rn_f32(v[0], v[0], square);
    #[unroll]
    for i in 2..N {
        sum = fma_rn_f32(v[i], v[i], sum);
    }
    1.0 / sqrt_rn_f32(warp::reduce_sum_f32(sum) / width as f32 + epsilon)
}

// Load each contiguous 32-float segment across an entire warp. This
// preserves the source order of every lane's additions in reduce.rs.
macro_rules! unrolled_norm {
    ($name:ident, $items:literal $(, with $bias:ident)? $(, add $residual:ident)? $(, then $next:ident, $normalized:ident, $eps:ident)?) => {
        /// # Safety
        /// One warp per row. The positive width is divisible by 128 and
        /// fits the chosen number of 32-float segments. The input,
        /// optional residual and output each hold rows * width
        /// floats (at most 2^28). Each can exactly alias another or be
        /// disjoint. Both outputs, when present, are disjoint. Scales and
        /// optional bias hold width floats outside both outputs.
        #[kernel]
        pub unsafe fn $name(
            x: *const f32, scale: *const f32,
            $($bias: *const f32,)? $($residual: *const f32,)?
            $($next: *const f32,)? out: *mut f32, $($normalized: *mut f32,)?
            rows: u32, width: u32, epsilon: f32, $($eps: f32,)?
        ) {
            let row = row_index();
            if row >= rows {
                return;
            }
            let first = row * width;
            let mut values = [0.0f32; $items];
            let mut weights = [0.0f32; $items];
            $(let mut offsets = [0.0f32; $items]; let _ = $bias;)?
            $(let mut skip = [0.0f32; $items]; let _ = $residual;)?
            #[unroll]
            for i in 0..$items {
                if i as u32 * 32 < width {
                    let j = warp::lane_id() + i as u32 * 32;
                    unsafe {
                        values[i] = *x.add((first + j) as usize);
                        weights[i] = *scale.add(j as usize);
                        $(offsets[i] = *$bias.add(j as usize);)?
                        $(skip[i] = *$residual.add((first + j) as usize);)?
                    }
                }
            }
            $(
                let _ = $bias;
                let mut a = 0.0;
                let mut b = 0.0;
                #[unroll]
                for i in 0..$items / 2 {
                    a += values[2 * i];
                    b += values[2 * i + 1];
                }
                let mean = warp::reduce_sum_f32(a + b) / width as f32;
                #[unroll]
                for i in 0..$items {
                    if i as u32 * 32 < width {
                        values[i] -= mean;
                    }
                }
            )?
            let inv = stripe_inverse(&values, width, epsilon);
            #[unroll]
            for i in 0..$items {
                if i as u32 * 32 < width {
                    let j = first + warp::lane_id() + i as u32 * 32;
                    let v = values[i] * inv * weights[i];
                    $(let _ = $bias; let v = v + offsets[i];)?
                    // Explicit rounding prevents contraction across the
                    // original FP32 buffer between normalization and add.
                    $(let _ = $residual; let v = add_rn_f32(skip[i], v);)?
                    $(
                        values[i] = v;
                        weights[i] = unsafe { *$next.add((j - first) as usize) };
                    )?
                    unsafe { *out.add(j as usize) = v };
                }
            }
            $(
                // Read the rounded residual for the second RMS.
                let inv = stripe_inverse(&values, width, $eps);
                #[unroll]
                for i in 0..$items {
                    if i as u32 * 32 < width {
                        let j = first + warp::lane_id() + i as u32 * 32;
                        unsafe { *$normalized.add(j as usize) = values[i] * inv * weights[i] };
                    }
                }
            )?
        }
    };
}
unrolled_norm!(rms_norm_next, 32, add residual, then next, normalized, next_epsilon);
unrolled_norm!(rms_norm_unrolled, 32);
unrolled_norm!(rms_norm_residual, 32, add residual);
unrolled_norm!(layer_norm_unrolled, 32, with bias);
// Hold at most 12 values, scales and biases per lane for rows up to 384.
unrolled_norm!(layer_norm_short, 12, with bias);

// A graph built from two ReduceMean steps has a different FP32 order
// from LayerNormalization. Each lane uses one running sum, Pow(x, 2)
// rounds before the second sum, and Div divides by the root directly.
macro_rules! decomposed_norm {
    ($name:ident, $items:literal) => {
        /// # Safety
        /// One whole warp per row. The positive width fits in $items
        /// segments of 32 floats. Input and output cover rows * width
        /// (at most 2^28), scale and bias cover width, output is disjoint.
        #[kernel]
        pub unsafe fn $name(
            x: *const f32,
            scale: *const f32,
            bias: *const f32,
            out: *mut f32,
            rows: u32,
            width: u32,
            epsilon: f32,
        ) {
            use cuda_device::float::mul_rn_f32;
            let row = row_index();
            if row >= rows {
                return;
            }
            let first = row * width;
            let mut values = [0.0f32; $items];
            let mut sum = 0.0;
            #[unroll]
            for i in 0..$items {
                let j = warp::lane_id() + 32 * i as u32;
                if j < width {
                    values[i] = unsafe { *x.add((first + j) as usize) };
                    sum = add_rn_f32(sum, values[i]);
                }
            }
            // Separate reductions publish lane zero to every reader.
            let mean = warp::shuffle_f32(warp::reduce_sum_f32(sum), 0) / width as f32;
            let mut squares = 0.0;
            #[unroll]
            for i in 0..$items {
                let j = warp::lane_id() + 32 * i as u32;
                if j < width {
                    let v = values[i] - mean;
                    values[i] = v;
                    squares = add_rn_f32(squares, mul_rn_f32(v, v));
                }
            }
            let total = warp::shuffle_f32(warp::reduce_sum_f32(squares), 0);
            let root = sqrt_rn_f32(add_rn_f32(total / width as f32, epsilon));
            #[unroll]
            for i in 0..$items {
                let j = warp::lane_id() + 32 * i as u32;
                if j < width {
                    unsafe {
                        let v = mul_rn_f32(values[i] / root, *scale.add(j as usize));
                        *out.add((first + j) as usize) = add_rn_f32(v, *bias.add(j as usize));
                    }
                }
            }
        }
    };
}
decomposed_norm!(decomposed_norm_short, 12);
decomposed_norm!(decomposed_norm_full, 32);

/// Normalize and rotate one 256-channel head per warp. Each lane holds
/// the same four columns in both halves, so no intermediate write is needed.
///
/// # Safety
/// Launch ceil(rows / 4) blocks of 128 threads. Positive rows, heads and
/// positions, with heads dividing rows. Input and output have rows * 256
/// floats, scale has 256, pos has rows / heads, and cos and sin each have
/// positions * 128. Each array has at most 2^28 floats. Output is disjoint
/// from all inputs.
#[kernel]
pub unsafe fn rms_rotary_embedding(
    x: *const f32,
    scale: *const f32,
    pos: *const f32,
    cos: *const f32,
    sin: *const f32,
    out: *mut f32,
    rows: u32,
    heads: u32,
    positions: u32,
    epsilon: f32,
) {
    use cuda_device::float::{fma_rn_f32, mul_rn_f32};
    let row = row_index();
    if row >= rows {
        return;
    }
    let lane = warp::lane_id();
    let first = row * 256 + lane;
    let id = unsafe { *pos.add((row / heads) as usize) };
    let table = (id.max(0.0) as u32).min(positions - 1) * 128 + lane;
    let mut values = [0.0f32; 8];
    let mut weights = [0.0f32; 8];
    let mut sum = 0.0;
    // Keep the lane order and rounding of rms_norm_unrolled, including
    // the division by 256 before the addition of epsilon.
    #[unroll]
    for i in 0..8 {
        let offset = i as u32 * 32;
        values[i] = unsafe { *x.add((first + offset) as usize) };
        weights[i] = unsafe { *scale.add((lane + offset) as usize) };
        sum += values[i] * values[i];
    }
    let mean = mul_rn_f32(warp::reduce_sum_f32(sum), 1.0 / 256.0);
    let inv = 1.0 / sqrt_rn_f32(mean + epsilon);
    #[unroll]
    for i in 0..4 {
        let offset = i as u32 * 32;
        let j = (table + offset) as usize;
        let lo = (first + offset) as usize;
        let (c, s) = unsafe { (*cos.add(j), *sin.add(j)) };
        // Round at the former tensor boundary, then match rotary_embedding.
        let a = mul_rn_f32(values[i] * inv, weights[i]);
        let b = mul_rn_f32(values[i + 4] * inv, weights[i + 4]);
        unsafe {
            *out.add(lo) = fma_rn_f32(a, c, -mul_rn_f32(b, s));
            *out.add(lo + 128) = fma_rn_f32(b, c, mul_rn_f32(a, s));
        }
    }
}
