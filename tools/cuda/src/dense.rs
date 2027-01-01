//! FP32 matrix products that overlap vector loads with arithmetic.
mod compact;

use crate::{activate, map::gelu};
use cuda_device::{
    SharedArray, device,
    float::{add_rn_f32, fma_rn_f32, mul_rn_f32},
    kernel, thread,
    vector::F32x4,
    warp,
};

// Keep the same FP32 addition order whether the groups are computed by
// one block in sequence or several blocks in parallel.
const GROUP: u32 = 256;

// Select the input and output transforms at compile time. Ordinary
// products and split partial products never load a scale or residual.
const STANDARD: u32 = 0;
const GATED: u32 = 1;
const POST: u32 = 2;
const JOINED: u32 = 3;
const PAIR: u32 = 4;
const RESIZED: u32 = 5;
const POINTWISE: u32 = 6;
const UNIFORM: u32 = 7;
const ONE_GROUP: u32 = 8;
const TRANSPOSED: u32 = 9;

// Flattened nearest-neighbor 2x expansion. Each pair of output rows
// maps to one input row, including when a tile crosses an image.
#[inline(always)]
fn smaller(row: u32, ow: u32) -> u32 {
    (row - (row / ow).div_ceil(2) * ow) / 2
}

// Each source row holds a contiguous set of channels. A complete
// 16-channel reduction tile is always read from a single source.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    inputs: [*const f32; 8],
    first: u32,
    second: u32,
}

impl Rows {
    #[inline(always)]
    pub(super) fn plain(a: *const f32) -> Self {
        Self {
            inputs: [a; 8],
            first: 0,
            second: 0,
        }
    }

    #[inline(always)]
    pub(super) fn joined(
        a: *const f32,
        b: *const f32,
        c: *const f32,
        first: u32,
        second: u32,
    ) -> Self {
        Self {
            inputs: [a, b, c, a, a, a, a, a],
            first,
            second,
        }
    }

    #[inline(always)]
    unsafe fn sample<const MODE: u32>(self, k: u32, row: u32, small: u32, col: u32) -> F32x4 {
        if MODE == UNIFORM {
            // A whole 16-channel tile reads one source. Compare against
            // boundaries instead of dividing or dynamically indexing an
            // array of pointers in local memory.
            let a = self.first;
            let w = self.second;
            let p = self.inputs;
            let (src, stride, offset) = if col < a + 3 * w {
                if col < a + w {
                    if col < a { (p[0], a, 0) } else { (p[1], w, a) }
                } else if col < a + 2 * w {
                    (p[2], w, a + w)
                } else {
                    (p[3], w, a + 2 * w)
                }
            } else if col < a + 5 * w {
                if col < a + 4 * w {
                    (p[4], w, a + 3 * w)
                } else {
                    (p[5], w, a + 4 * w)
                }
            } else if col < a + 6 * w {
                (p[6], w, a + 5 * w)
            } else {
                (p[7], w, a + 6 * w)
            };
            let index = row * stride + col - offset;
            return unsafe { *src.add(index as usize).cast::<F32x4>() };
        }
        let row = if MODE == RESIZED && col < self.first {
            small
        } else {
            row
        };
        unsafe { self.read(MODE == JOINED || MODE == RESIZED, k, row, col) }
    }

    #[inline(always)]
    pub(super) unsafe fn read(self, joined: bool, k: u32, row: u32, col: u32) -> F32x4 {
        let boundary = self.first + self.second;
        let (src, width, offset) = if !joined {
            (self.inputs[0], k, 0)
        } else if col < self.first {
            (self.inputs[0], self.first, 0)
        } else if col < boundary {
            (self.inputs[1], self.second, self.first)
        } else {
            (self.inputs[2], k - boundary, boundary)
        };
        unsafe {
            *src.add((row * width + col - offset) as usize)
                .cast::<F32x4>()
        }
    }
}

/// Four warps share a 64 by 16 left tile and a 16 by 64 right tile.
/// Each thread accumulates eight rows by four consecutive columns.
///
/// # Safety
/// Launch 128 threads and batch * ceil(m/64) * ceil(n/64) blocks in 1D.
/// Positive dimensions, K divisible by 16 and N divisible by four. The
/// 16-byte aligned, row-major inputs hold batch*m*k and batch*k*n floats.
/// The disjoint 16-byte aligned output holds batch*m*n floats. Each length
/// must be within the runtime's 2^28 limit. For a pointwise convolution
/// (kind != 5), bias holds n floats and the batch count is one.
#[kernel]
pub unsafe fn matmul_pipeline(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, STANDARD, 8, 64>(
            Rows::plain(a),
            b,
            bias,
            [dst; 2],
            m,
            k,
            n,
            kind,
            0,
            work,
            a,
            a,
            1,
        )
    };
}

macro_rules! single_group {
    ($entry:ident, $rows:literal, $width:literal) => {
        /// A single set of accumulators covers the entire dot product.
        ///
        /// # Safety
        /// Same buffers and alignment as matmul_pipeline with k at most 256.
        /// Launch batch * ceil(m/64) * ceil(n/width) blocks of 128 threads.
        /// Width is 32 for matmul_half_width and 64 for matmul_one_group.
        #[kernel]
        pub unsafe fn $entry(
            a: *const f32,
            b: *const f32,
            bias: *const f32,
            dst: *mut f32,
            m: u32,
            k: u32,
            n: u32,
            kind: u32,
        ) {
            let work = thread::blockIdx_x();
            unsafe {
                product::<16, false, ONE_GROUP, $rows, $width>(
                    Rows::plain(a),
                    b,
                    bias,
                    [dst; 2],
                    m,
                    k,
                    n,
                    kind,
                    0,
                    work,
                    a,
                    a,
                    1,
                )
            };
        }
    };
}

single_group!(matmul_half_width, 4, 32);
single_group!(matmul_one_group, 8, 64);

/// Store four adjacent spatial values of each channel per lane.
///
/// # Safety
/// Launch ceil(m/64)*ceil(n/32) blocks of 128 threads. One m-by-k
/// matrix of flattened samples shares one k-by-n right operand. Require
/// 0 < k <= 256, k divisible by 16, n and spatial positive multiples
/// of four, m a positive multiple of spatial. Bias holds n values unless
/// kind == 5. Output [m/spatial,n,spatial] is disjoint from all inputs.
/// All buffers are 16-byte aligned, full-sized and at most 2^28 floats.
#[kernel]
pub unsafe fn matmul_half_transpose(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    spatial: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, TRANSPOSED, 4, 32>(
            Rows::plain(a),
            b,
            bias,
            [dst; 2],
            m,
            k,
            n,
            kind,
            0,
            work,
            a,
            a,
            spatial,
        )
    };
}

/// Write the two halves of each channel row directly into their final layout.
///
/// # Safety
/// Same dimensions and launch as matmul_pipeline with a single matrix
/// and n divisible by eight. For width == 0, left and right each hold
/// m * (n / 2) floats and are disjoint. Otherwise width divides m and
/// left == right points to a single [m / width, 2, width, n / 2] output.
/// Outputs are aligned to 16 bytes and disjoint from all inputs.
#[kernel]
pub unsafe fn matmul_pair(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    left: *mut f32,
    right: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    width: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, PAIR, 8, 64>(
            Rows::plain(a),
            b,
            bias,
            [left, right],
            m,
            k,
            n,
            kind,
            0,
            work,
            a,
            a,
            width,
        )
    };
}

/// Read two or three channel groups without materializing their concatenation.
///
/// # Safety
/// Same launch and buffers as matmul_pipeline with batch one. The rows
/// of A are split into consecutive groups of first, second and optionally
/// k - first - second floats. All used widths are positive multiples of
/// 16. The matching a, b and c buffers each hold m rows. With two groups
/// the c pointer is ignored. The output is disjoint from all inputs.
#[kernel]
pub unsafe fn matmul_join(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    weights: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    first: u32,
    second: u32,
) {
    let rows = Rows::joined(a, b, c, first, second);
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, JOINED, 8, 64>(
            rows, weights, bias, [dst; 2], m, k, n, kind, 0, work, a, a, 1,
        )
    };
}

/// Read one leading group and 3 to 7 equally wide groups without copying rows.
///
/// # Safety
/// Same launch, weights, bias and output as matmul_pipeline with batch one.
/// Both widths are positive multiples of 16. Input a has m aligned rows
/// of first floats. The next 3 to 7 inputs have m rows of width floats
/// each, totaling k channels including a. The unused pointers repeat a.
#[kernel]
pub unsafe fn matmul_uniform(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    d: *const f32,
    e: *const f32,
    f: *const f32,
    g: *const f32,
    h: *const f32,
    weights: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    first: u32,
    width: u32,
) {
    let rows = Rows {
        inputs: [a, b, c, d, e, f, g, h],
        first,
        second: width,
    };
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, UNIFORM, 8, 64>(
            rows, weights, bias, [dst; 2], m, k, n, kind, 0, work, a, a, 1,
        )
    };
}

/// Fuse nearest-neighbor 2x expansion of the first of two channel groups.
///
/// # Safety
/// Same launch and buffers as matmul_join. The first source has m/4
/// rows of first channels, the second has m rows of k-first channels.
/// Both widths are positive multiples of 16. The output width ow is
/// positive and even, m is a multiple of 2*ow. Each image doubles in
/// height and width.
#[kernel]
pub unsafe fn matmul_join_resize(
    a: *const f32,
    b: *const f32,
    weights: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    first: u32,
    ow: u32,
) {
    let rows = Rows::joined(a, b, a, first, k - first);
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, RESIZED, 8, 64>(
            rows, weights, bias, [dst; 2], m, k, n, kind, 0, work, a, a, ow,
        )
    };
}

/// Fuse per-image channel scaling, pointwise projection and residual addition.
///
/// # Safety
/// Launch ceil(m/64) * ceil(n/64) blocks of 128 threads. Positive dimensions,
/// k divisible by 16, n divisible by 4 and m divisible by spatial. Inputs
/// x, gate, weights, bias, residual and the disjoint output hold m*k,
/// (m/spatial)*k, k*n, n, m*n and m*n floats respectively. All arrays are
/// 16-byte aligned, row-major and bounded by 2^28 floats apiece.
#[kernel]
pub unsafe fn matmul_gated_residual(
    x: *const f32,
    gate: *const f32,
    weights: *const f32,
    bias: *const f32,
    residual: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    spatial: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, GATED, 8, 64>(
            Rows::plain(x),
            weights,
            bias,
            [dst; 2],
            m,
            k,
            n,
            0,
            0,
            work,
            gate,
            residual,
            spatial,
        )
    };
}

/// Apply the projection bias and either GELU or a residual before
/// the result leaves the matrix tile.
///
/// # Safety
/// Same dimensions, alignment and launch as matmul_pipeline. Bias holds
/// n floats. For post=0 or 2, skip holds batch*m*n floats. Only post=2
/// reads the n scale values before adding the residual.
/// For post=15 or 17, scale and skip are ignored. Bits 5 and 6 put
/// the bias and skip on the left of their additions, respectively.
/// Bit 7 omits the skip in modes 0 and 2. Mode 2 then reads one
/// scalar instead of n factors. Output is disjoint from inputs.
#[kernel]
pub unsafe fn matmul_post(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    scale: *const f32,
    skip: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    post: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, POST, 8, 64>(
            Rows::plain(x),
            weights,
            bias,
            [dst; 2],
            m,
            k,
            n,
            post,
            0,
            work,
            scale,
            skip,
            1,
        )
    };
}

/// Eight warps share the same 64 input rows across 128 output columns.
///
/// # Safety
/// Same buffers, dimensions and post-operation as matmul_post. Launch
/// batch * ceil(m/64) * (n/128) blocks of 256 threads with n divisible by 128.
#[kernel]
pub unsafe fn matmul_wide_post(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    scale: *const f32,
    skip: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    post: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, POST, 8, 128>(
            Rows::plain(x),
            weights,
            bias,
            [dst; 2],
            m,
            k,
            n,
            post,
            0,
            work,
            scale,
            skip,
            1,
        )
    };
}

/// Use eight-term tiles when the reduction would end in a half tile.
///
/// # Safety
/// Same launch and buffers as matmul_pipeline, with K divisible by eight.
#[kernel]
pub unsafe fn matmul_narrow(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<8, false, STANDARD, 8, 64>(
            Rows::plain(a),
            b,
            bias,
            [dst; 2],
            m,
            k,
            n,
            kind,
            0,
            work,
            a,
            a,
            1,
        )
    };
}

/// Feed the bias directly into the first FMA, as in conv_tiled. The
/// last panel has four missing channels on both sides of the product.
///
/// # Safety
/// Same launch and buffers as matmul_pipeline with a single matrix,
/// n aligned bias floats, k >= 28 and k % 16 == 12.
#[kernel]
pub unsafe fn matmul_pointwise(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, POINTWISE, 8, 64>(
            Rows::plain(a),
            b,
            bias,
            [dst; 2],
            m,
            k,
            n,
            kind,
            0,
            work,
            a,
            a,
            1,
        )
    };
}

/// Apply the same gate as matmul_gated_residual to one 256-term group.
///
/// # Safety
/// Same x, gate, weights and dimensions as matmul_gated_residual. Launch
/// ceil(m/64) * ceil(n/64) * ceil(k/256) blocks of 128. The disjoint,
/// aligned scratch holds m*n*ceil(k/256) floats, bounded by 2^28.
#[kernel]
pub unsafe fn matmul_gated_split(
    x: *const f32,
    gate: *const f32,
    weights: *const f32,
    tmp: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    spatial: u32,
) {
    // SPLIT stores just the partial products. The final kernel adds
    // the bias and residual once, after all groups have been summed.
    unsafe {
        product::<16, true, GATED, 8, 64>(
            Rows::plain(x),
            weights,
            x,
            [tmp; 2],
            m,
            k,
            n,
            5,
            m * n,
            thread::blockIdx_x(),
            gate,
            x,
            spatial,
        )
    };
}

/// One block writes a 64 by 64 output tile for at most 256 terms.
/// Each partial product is stored in its own contiguous output plane.
///
/// # Safety
/// Launch batch * ceil(m/64) * ceil(n/64) * ceil(k/256) blocks of 128.
/// The inputs follow matmul_pipeline and len = batch*m*n. Scratch is
/// 16-byte aligned, disjoint, and holds len*ceil(k/256) floats. All
/// counts must fit in 2^28 floats.
#[kernel]
pub unsafe fn matmul_split(
    a: *const f32,
    b: *const f32,
    tmp: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    len: u32,
) {
    // Kind 5 keeps the bias pointer unused. Only matmul_finish applies bias.
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, true, STANDARD, 8, 64>(
            Rows::plain(a),
            b,
            a,
            [tmp; 2],
            m,
            k,
            n,
            5,
            len,
            work,
            a,
            a,
            1,
        )
    };
}

/// Three adjacent blocks read the same input tile and project it against
/// separate right operands. No concatenation, copying or output splitting.
///
/// # Safety
/// Launch 128 threads and 3 * batch * ceil(m/64) * ceil(n/64) blocks in 1D.
/// Positive dimensions, k divisible by 16, n divisible by four. All pointers
/// have 16-byte alignment. The common input has batch*m*k floats. Each
/// right operand and result has batch*k*n and batch*m*n floats respectively.
/// The three outputs are mutually disjoint and disjoint from all four
/// inputs. Each length is at most 2^28 floats.
#[kernel]
pub unsafe fn matmul_three(
    a: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    d0: *mut f32,
    d1: *mut f32,
    d2: *mut f32,
    m: u32,
    k: u32,
    n: u32,
) {
    let work = thread::blockIdx_x();
    let (b, dst) = match work % 3 {
        0 => (b0, d0),
        1 => (b1, d1),
        _ => (b2, d2),
    };
    unsafe {
        product::<16, false, STANDARD, 8, 64>(
            Rows::plain(a),
            b,
            a,
            [dst; 2],
            m,
            k,
            n,
            5,
            0,
            work / 3,
            a,
            a,
            1,
        )
    };
}

macro_rules! grouped_bias {
    ($entry:ident, $rows:literal $(, $limit:tt)?) => {
        /// Three products with a row bias on the first and last. The common
        /// attention layout adds biases to the queries and values only.
        ///
        /// # Safety
        /// Same operands and dimensions as matmul_three. Each bias must have
        /// n aligned floats and be disjoint from all three outputs. Launch
        /// 128 threads and 3 * batch * ceil(m/height) * ceil(n/64) blocks.
        /// Height is 96 for the tall variant and 64 otherwise.
        /// Bit 5 of order puts both bias terms on the left.
        #[kernel]
        $(#[cuda_device::launch_bounds(128, $limit)])?
        pub unsafe fn $entry(
            a: *const f32,
            b0: *const f32,
            b1: *const f32,
            b2: *const f32,
            bias0: *const f32,
            bias2: *const f32,
            d0: *mut f32,
            d1: *mut f32,
            d2: *mut f32,
            m: u32,
            k: u32,
            n: u32,
            order: u32,
        ) {
            // All three products omit the skip. The middle one omits bias as well.
            // Its bias pointer still addresses n values for the shared epilogue.
            let post = 128 | (order & 32);
            let work = thread::blockIdx_x();
            let (b, bias, mode, dst) = match work % 3 {
                0 => (b0, bias0, post, d0),
                1 => (b1, bias0, 128 | 5, d1),
                _ => (b2, bias2, post, d2),
            };
            unsafe {
                product::<16, false, POST, $rows, 64>(
                    Rows::plain(a),
                    b,
                    bias,
                    [dst; 2],
                    m,
                    k,
                    n,
                    mode,
                    0,
                    work / 3,
                    a,
                    a,
                    1,
                )
            };
        }
    };
}

grouped_bias!(matmul_three_bias, 8);
grouped_bias!(matmul_three_bias_tall, 12, 3);

// Keep the offset out of the ordinary kernel. Even a zero offset
// passed at runtime increases register use on full grids.
macro_rules! stripe {
    ($entry:ident $(, $start:ident)?) => {
        /// # Safety
        /// Same alignment as matmul_post. Only the tail skips whole rows for a
        /// single batch with m + start rows in x, skip and dst. Launch 128 threads
        /// in batch * ceil(m/96) * ceil(n/64) blocks. K is divisible by 16.
        #[kernel]
        #[cuda_device::launch_bounds(128, 3)]
        pub unsafe fn $entry(
            x: *const f32,
            weights: *const f32,
            bias: *const f32,
            scale: *const f32,
            skip: *const f32,
            dst: *mut f32,
            m: u32,
            k: u32,
            n: u32,
            post: u32,
            $($start: u32,)?
        ) {
            unsafe {
                $(
                    let x = x.add(($start * k) as usize);
                    let skip = skip.add(($start * n) as usize);
                    let dst = dst.add(($start * n) as usize);
                )?
                product::<16, false, POST, 12, 64>(
                    Rows::plain(x),
                    weights,
                    bias,
                    [dst; 2],
                    m,
                    k,
                    n,
                    post,
                    0,
                    thread::blockIdx_x(),
                    scale,
                    skip,
                    1,
                )
            };
        }
    };
}

stripe!(matmul_stripe_post);
stripe!(matmul_stripe_tail, start);

// The split specialization needs only one set of accumulators per block.
// GATED scales the input per sample. POST scales the output per column.
#[device]
unsafe fn product<
    const TILE: u32,
    const SPLIT: bool,
    const MODE: u32,
    const ROWS: usize,
    const WIDTH: u32,
>(
    a: Rows,
    b: *const f32,
    bias: *const f32,
    outputs: [*mut f32; 2],
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    len: u32,
    work: u32,
    scale: *const f32,
    residual: *const f32,
    spatial: u32,
) {
    // Two stages. Pad A by the number of rows a warp loads so each
    // four-float vector within a row writes to a separate set of banks.
    let vectors = TILE / 4;
    let height = if ROWS == 12 { 96 } else { 64 };
    let stride = height + 32 / vectors;
    let left = if ROWS == 12 {
        static mut TALL: SharedArray<F32x4, 832> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut TALL) }
    } else if TILE == 8 {
        static mut A8: SharedArray<F32x4, 320> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut A8) }
    } else {
        static mut A: SharedArray<F32x4, 576> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut A) }
    };
    let right = if WIDTH == 128 {
        static mut WIDE: SharedArray<F32x4, 1024> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut WIDE) }
    } else if TILE == 8 || ROWS == 4 {
        static mut HALF: SharedArray<F32x4, 256> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut HALF) }
    } else {
        static mut FULL: SharedArray<F32x4, 512> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut FULL) }
    };
    let thread = thread::threadIdx_x();

    let chunks = if SPLIT { k.div_ceil(GROUP) } else { 1 };
    let chunk = work % chunks;
    let block = work / chunks;
    let start_k = chunk * GROUP;
    let count = if SPLIT { (k - start_k).min(GROUP) } else { k };
    let width = WIDTH;
    let lanes = width / 4;
    let across = n.div_ceil(width);
    let down = m.div_ceil(height);
    let tile = block / across;
    let batch = tile / down;
    let row = tile % down * height;
    let column = block % across * width;
    let x = thread % lanes;
    let y = thread / lanes;
    let col = column + x * 4;

    // Read valid neighbors for partial edges. Only complete vectors are
    // written, and all threads participate in every barrier.
    let row_a = row + thread / vectors;
    let base = start_k + thread % vectors * 4;
    let a0 = batch * m + row_a.min(m - 1);
    let a1 = batch * m + (row_a + 32).min(m - 1);
    let a2 = batch * m + (row_a + 64).min(m - 1);
    let b0 = (batch * k + start_k + y) * n + col.min(n - 4);
    let b1 = b0 + 8 * n;
    let (u0, u1) = if MODE == RESIZED {
        (smaller(a0, spatial), smaller(a1, spatial))
    } else {
        (0, 0)
    };
    let mut top = unsafe { a.sample::<MODE>(k, a0, u0, base) };
    let mut low = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    let (mut bottom, mut high) = (top, low);
    // A wide block's 256 threads fill all 64 rows with one left vector each.
    let two_left = TILE == 16 && WIDTH != 128;
    if two_left {
        bottom = unsafe { a.sample::<MODE>(k, a1, u1, base) };
    }
    if TILE == 16 && ROWS >= 8 {
        high = unsafe { *b.add(b1 as usize).cast::<F32x4>() };
    }
    let mut extra = if ROWS == 12 {
        unsafe { a.sample::<MODE>(k, a2, 0, base) }
    } else {
        top
    };
    // A tile can straddle multiple images. Use each clamped input row to
    // locate its own gate vector, including at the last partial tile.
    let mut g0 = 0;
    let mut g1 = 0;
    let mut top_gate = F32x4([1.; 4]);
    let mut bottom_gate = top_gate;
    if MODE == GATED {
        g0 = row_a.min(m - 1) / spatial * k + base;
        g1 = (row_a + 32).min(m - 1) / spatial * k + base;
        unsafe {
            top_gate = *scale.add(g0 as usize).cast::<F32x4>();
            bottom_gate = *scale.add(g1 as usize).cast::<F32x4>();
        }
    }
    let mut acc = [[0.0f32; 4]; ROWS];
    if MODE == POINTWISE && col < n {
        let initial = unsafe { *bias.add(col as usize).cast::<F32x4>() };
        acc = [initial.0; ROWS];
    }
    let mut sum = [[0.0f32; 4]; ROWS];
    // Keep global panel loads in their original lanes. Swap only the
    // shared reads so a group of eight lanes writes a contiguous 128 B.
    let (x, y) = if MODE == TRANSPOSED {
        (thread / 8 % 8, thread % 8 + thread / 64 * 8)
    } else {
        (x, y)
    };
    let mut start = 0u32;
    while start < count {
        let stage = start / TILE % 2;
        let l = unsafe { left.add((stage * vectors * stride) as usize) };
        let r = unsafe { right.add((stage * vectors * width) as usize) };
        #[unroll]
        for i in 0..4 {
            // Group K by the element in each vector, then the vector index.
            let pos = (i as u32 * vectors + thread % vectors) * stride + thread / vectors;
            // Match the standalone scaling kernel's FP32 rounding.
            if MODE == GATED {
                top.0[i] = mul_rn_f32(top.0[i], top_gate.0[i]);
                bottom.0[i] = mul_rn_f32(bottom.0[i], bottom_gate.0[i]);
            }
            unsafe {
                *l.cast::<f32>().add(pos as usize) = top.0[i];
                if two_left {
                    *l.cast::<f32>().add((pos + 32) as usize) = bottom.0[i];
                }
                if ROWS == 12 {
                    *l.cast::<f32>().add((pos + 64) as usize) = extra.0[i];
                }
            }
        }
        unsafe {
            *r.add(thread as usize) = low;
            if TILE == 16 && ROWS >= 8 {
                *r.add((thread + 2 * width) as usize) = high;
            }
        }
        // This barrier also retires readers of the previous stage before
        // anyone can overwrite it on the next iteration.
        thread::sync_threads();
        start += TILE;
        if start < count {
            let next = start * n;
            unsafe {
                if MODE == POINTWISE && start + base >= k {
                    top = F32x4([0.; 4]);
                } else {
                    top = a.sample::<MODE>(k, a0, u0, base + start);
                }
                if ROWS == 12 {
                    extra = a.sample::<MODE>(k, a2, 0, base + start);
                }
                low = *b.add((b0 + next) as usize).cast::<F32x4>();
                if MODE == GATED {
                    top_gate = *scale.add((g0 + start) as usize).cast::<F32x4>();
                    bottom_gate = *scale.add((g1 + start) as usize).cast::<F32x4>();
                }
                if two_left {
                    bottom = if MODE == POINTWISE && start + base >= k {
                        F32x4([0.; 4])
                    } else {
                        a.sample::<MODE>(k, a1, u1, base + start)
                    };
                }
                if TILE == 16 && ROWS >= 8 {
                    high = if MODE == POINTWISE && start + y + 8 >= k {
                        F32x4([0.; 4])
                    } else {
                        *b.add((b1 + next) as usize).cast::<F32x4>()
                    };
                }
            }
        }
        if ROWS == 12 {
            #[unroll]
            for p in 0..16u32 {
                let lane_row = thread / 8;
                let at = (p % 4 * 4 + p / 4) * stride;
                let x = thread % 8;
                let lo = unsafe { *r.add((p * 16 + x) as usize) };
                let hi = unsafe { *r.add((p * 16 + x + 8) as usize) };
                let a = unsafe { *l.add((at / 4 + lane_row) as usize) };
                let b = unsafe {
                    *l.cast::<cuda_device::vector::F32x2>()
                        .add((at / 2 + 32 + lane_row) as usize)
                };
                let values = [a.0[0], a.0[1], a.0[2], a.0[3], b.0[0], b.0[1]];
                #[unroll]
                for i in 0..6 {
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = fma_rn_f32(values[i], lo.0[j], acc[i][j]);
                        acc[i + 6][j] = fma_rn_f32(values[i], hi.0[j], acc[i + 6][j]);
                    }
                }
            }
        } else {
            #[unroll]
            for p in 0..TILE {
                let weights = unsafe { *r.add((p * lanes + x) as usize) };
                let pos = (p % 4 * vectors + p / 4) * (stride / 4) + y;
                #[unroll]
                for h in 0..ROWS / 4 {
                    let values = unsafe { *l.add((pos + h as u32 * 8) as usize) };
                    #[unroll]
                    for i in 0..4 {
                        #[unroll]
                        for j in 0..4 {
                            let s = &mut acc[h * 4 + i][j];
                            *s = fma_rn_f32(values.0[i], weights.0[j], *s);
                        }
                    }
                }
            }
        }
        if !SPLIT
            && MODE != POINTWISE
            && MODE != ONE_GROUP
            && MODE != TRANSPOSED
            && (start % GROUP == 0 || start == k)
        {
            #[unroll]
            for i in 0..ROWS {
                #[unroll]
                for j in 0..4 {
                    sum[i][j] += acc[i][j];
                    acc[i][j] = 0.0;
                }
            }
        }
    }

    if MODE == TRANSPOSED {
        let row = row + y * 4;
        let col = column + x * 4;
        if row < m && col < n {
            let b = unsafe { coefficients::<MODE>(bias, scale, col, kind).0 };
            // A 64-row tile may cross images. Each four-row lane always
            // belongs to exactly one image, even at a partial edge.
            let base = (row / spatial * n + col) * spatial + row % spatial;
            #[unroll]
            for j in 0..4 {
                let mut values = [0.0f32; 4];
                #[unroll]
                for i in 0..4 {
                    let v = add_rn_f32(0., acc[i][j]);
                    values[i] = if kind == 5 {
                        v
                    } else {
                        activate(v + b.0[j], kind)
                    };
                }
                let offset = base + j as u32 * spatial;
                unsafe { *outputs[0].add(offset as usize).cast::<F32x4>() = F32x4(values) };
            }
        }
        return;
    }

    // All eight rows in a lane share the same four output columns.
    // Avoid loading their bias and scale again after every store.
    let col = if ROWS == 12 {
        column + thread % 8 * 4
    } else {
        col
    };
    let other = col + 32;
    let extra_post = if ROWS == 12 && other < n {
        unsafe { coefficients::<POST>(bias, scale, other, kind) }
    } else {
        (F32x4([0.; 4]), F32x4([0.; 4]))
    };
    let post = if MODE == POST && col < n {
        unsafe { coefficients::<POST>(bias, scale, col, kind) }
    } else {
        (F32x4([0.; 4]), F32x4([0.; 4]))
    };
    #[unroll]
    for i in 0..ROWS {
        let (row, second) = if ROWS == 12 {
            let lane_row = thread / 8;
            let offset = i as u32 % 6;
            let offset = if offset < 4 {
                lane_row * 4 + offset
            } else {
                64 + lane_row * 2 + (offset - 4)
            };
            (row + offset, i >= 6)
        } else {
            (row + y * 4 + i as u32 % 4 + i as u32 / 4 * 32, false)
        };
        let (col, post) = if second {
            (other, extra_post)
        } else {
            (col, post)
        };
        if row < m && col < n {
            let out = chunk * len + (batch * m + row) * n + col;
            if SPLIT {
                unsafe { *outputs[0].add(out as usize).cast::<F32x4>() = F32x4(acc[i]) };
            } else if MODE == POINTWISE {
                #[unroll]
                for j in 0..4 {
                    acc[i][j] = activate(acc[i][j], kind);
                }
                unsafe { *outputs[0].add(out as usize).cast::<F32x4>() = F32x4(acc[i]) };
            } else if MODE == POST {
                unsafe {
                    store_loaded::<POST>(sum[i], post.0, post.1, residual, outputs[0], out, kind)
                };
            } else {
                let (dst, pos) = if MODE == PAIR {
                    // A four-float vector is always entirely in one half.
                    // Keep the original column index for the bias load.
                    let half = n / 2;
                    let group = u32::from(col >= half);
                    let dest_row = if spatial == 0 {
                        row
                    } else {
                        row + (row / spatial + group) * spatial
                    };
                    (
                        outputs[group as usize],
                        dest_row * half + col - group * half,
                    )
                } else {
                    (outputs[0], out)
                };
                if MODE == ONE_GROUP {
                    // Match the ordinary single group's addition to positive zero.
                    #[unroll]
                    for j in 0..4 {
                        sum[i][j] = add_rn_f32(0., acc[i][j]);
                    }
                }
                unsafe { store::<MODE>(sum[i], bias, scale, residual, dst, col, pos, kind) };
            }
        }
    }
}

#[inline(always)]
unsafe fn coefficients<const MODE: u32>(
    bias: *const f32,
    scale: *const f32,
    col: u32,
    kind: u32,
) -> (F32x4, F32x4) {
    let b = if kind == 5 {
        F32x4([0.; 4])
    } else {
        unsafe { *bias.add(col as usize).cast::<F32x4>() }
    };
    let factor = if MODE == POST && kind & 31 == 2 {
        if kind & 128 != 0 {
            F32x4([unsafe { *scale }; 4])
        } else {
            unsafe { *scale.add(col as usize).cast::<F32x4>() }
        }
    } else {
        F32x4([0.; 4])
    };
    (b, factor)
}

#[inline(always)]
unsafe fn store<const MODE: u32>(
    v: [f32; 4],
    bias: *const f32,
    scale: *const f32,
    residual: *const f32,
    dst: *mut f32,
    col: u32,
    pos: u32,
    kind: u32,
) {
    let (b, factor) = unsafe { coefficients::<MODE>(bias, scale, col, kind) };
    unsafe { store_loaded::<MODE>(v, b, factor, residual, dst, pos, kind) };
}

// Both the single-block and split reductions finish with this operation.
// Match the rounding of the standalone bias and scale kernels.
#[device]
unsafe fn store_loaded<const MODE: u32>(
    mut v: [f32; 4],
    b: F32x4,
    factor: F32x4,
    residual: *const f32,
    dst: *mut f32,
    pos: u32,
    kind: u32,
) {
    let bias_first = MODE == POST && kind & 32 != 0;
    let skip_first = MODE == POST && kind & 64 != 0;
    let no_skip = MODE == POST && kind & 128 != 0;
    let kind = if MODE == POST { kind & 31 } else { kind };
    if kind != 5 {
        #[unroll]
        for j in 0..4 {
            v[j] = if bias_first {
                add_rn_f32(b.0[j], v[j])
            } else if MODE == POST {
                add_rn_f32(v[j], b.0[j])
            } else {
                activate(v[j] + b.0[j], kind)
            };
        }
    }
    if MODE == POST && (kind == 15 || kind == 17) {
        #[unroll]
        for j in 0..4 {
            v[j] = gelu(v[j], kind);
        }
    } else if MODE == GATED || MODE == POST {
        if MODE == POST && kind == 2 {
            #[unroll]
            for j in 0..4 {
                v[j] = mul_rn_f32(v[j], factor.0[j]);
            }
        }
        if !no_skip {
            let skip = unsafe { *residual.add(pos as usize).cast::<F32x4>() };
            #[unroll]
            for j in 0..4 {
                v[j] = if skip_first {
                    add_rn_f32(skip.0[j], v[j])
                } else {
                    add_rn_f32(v[j], skip.0[j])
                };
            }
        }
    }
    unsafe { *dst.add(pos as usize).cast::<F32x4>() = F32x4(v) };
}

/// Sum partial products in the same 256-term order as matmul_pipeline.
///
/// # Safety
/// Launch ceil(len/512) blocks of 128 after matmul_split completes.
/// Pass its scratch buffer and matching len, k and n. Output must hold
/// len floats, be disjoint from inputs and be 16-byte aligned. For a
/// pointwise convolution (kind != 5), bias holds n aligned floats.
#[kernel]
pub unsafe fn matmul_finish(
    tmp: *const f32,
    bias: *const f32,
    dst: *mut f32,
    len: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { finish::<STANDARD>(tmp, bias, tmp, tmp, dst, len, k, n, kind) };
}

/// # Safety
/// Same scratch, launch and dimensions as matmul_finish, with bias,
/// scale, skip, output and post as in matmul_post.
#[kernel]
pub unsafe fn matmul_finish_post(
    tmp: *const f32,
    bias: *const f32,
    scale: *const f32,
    skip: *const f32,
    dst: *mut f32,
    len: u32,
    k: u32,
    n: u32,
    post: u32,
) {
    unsafe { finish::<POST>(tmp, bias, scale, skip, dst, len, k, n, post) };
}

#[device]
unsafe fn finish<const MODE: u32>(
    tmp: *const f32,
    bias: *const f32,
    scale: *const f32,
    skip: *const f32,
    dst: *mut f32,
    len: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let pos = (thread::blockIdx_x() * 128 + thread::threadIdx_x()) * 4;
    if pos < len {
        let mut sum = [0.0f32; 4];
        #[unroll(4)]
        for chunk in 0..k.div_ceil(GROUP) {
            let off = chunk * len + pos;
            let v = unsafe { *tmp.add(off as usize).cast::<F32x4>() };
            #[unroll]
            for j in 0..4 {
                sum[j] += v.0[j];
            }
        }
        unsafe { store::<MODE>(sum, bias, scale, skip, dst, pos % n, pos, kind) };
    }
}

/// Sixteen lanes share each dot product. Eight neighboring lanes handle
/// consecutive columns so a warp can read four short stretches of weights.
///
/// # Safety
/// Launch 128 threads per block over batch * m * ceil(n / 8) blocks.
/// The three row-major buffers hold batch*m*k, batch*k*n and batch*m*n
/// floats, respectively. All sizes are positive and at most 2^28 floats.
/// The output is disjoint. Kind 5 is a plain matrix product. For all other
/// kinds bias holds n floats and the batch count is one. Kinds 0..=4
/// start the reduction with bias for convolution. Kinds 6..=10 add the
/// bias after the last partial sum, then apply activation kind - 6.
#[kernel]
pub unsafe fn linear(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { linear_rows::<false>(x, weights, bias, out, m, k, n, kind) };
}

/// Restore exact FP32 weights from adjacent BF16 rows before each FMA.
///
/// # Safety
/// Same launch and buffers as linear with one batch and kind 5. K must be
/// divisible by 128 and N by 32. Weights hold k*n/2 packed words. The low
/// half is the even row and the high half is the odd row of each pair.
#[kernel]
pub unsafe fn linear_packed(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { linear_rows::<true>(x, weights, bias, out, m, k, n, kind) };
}

#[cuda_device::device]
unsafe fn linear_rows<const PACKED: bool>(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    static mut SUMS: SharedArray<f32, 32> = SharedArray::UNINIT;
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let block = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let across = n.div_ceil(8);
    let row = block / across;
    let col = block % across * 8 + tid % 8;
    let base = if PACKED { 0 } else { row / m * k };
    let kind = if PACKED { 5 } else { kind };
    let mut sum = 0.0f32;
    if col < n {
        #[unroll(8)]
        for i in 0..k / 16 {
            let j = i * 16 + tid / 8;
            let a = unsafe { *x.add((row * k + j) as usize) };
            let b = if PACKED {
                let at = (j / 2 * n + col) as usize;
                let bits = unsafe { *weights.cast::<u32>().add(at) };
                f32::from_bits(if j & 1 == 0 {
                    bits << 16
                } else {
                    bits & 0xffff_0000
                })
            } else {
                unsafe { *weights.add(((base + j) * n + col) as usize) }
            };
            sum = fma_rn_f32(a, b, sum);
        }
        let j = k / 16 * 16 + tid / 8;
        if !PACKED && j < k {
            let a = unsafe { *x.add((row * k + j) as usize) };
            let b = unsafe { *weights.add(((base + j) * n + col) as usize) };
            sum = fma_rn_f32(a, b, sum);
        }
    }
    sum += warp::shuffle_xor_f32(sum, 16);
    sum += warp::shuffle_xor_f32(sum, 8);
    if warp::lane_id() < 8 {
        unsafe { *sums.add((tid / 32 * 8 + tid % 8) as usize) = sum };
    }
    thread::sync_threads();
    if tid < 8 && col < n {
        let mut total = if kind >= 5 {
            0.0
        } else {
            unsafe { *bias.add(col as usize) }
        };
        #[unroll]
        for j in 0..4u32 {
            total += unsafe { *sums.add((j * 8 + tid) as usize) };
        }
        let activation = if kind > 5 {
            total = add_rn_f32(total, unsafe { *bias.add(col as usize) });
            kind - 6
        } else {
            kind
        };
        unsafe { *out.add((row * n + col) as usize) = activate(total, activation) };
    }
}

/// Smaller 32 by 32 output panels for short grids and long inner products.
///
/// # Safety
/// Same dimensions and buffers as matmul_pipeline. Launch 128 threads
/// and batch * ceil(m/32) * ceil(n/32) blocks.
#[kernel]
pub unsafe fn matmul_square(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { square::<false>(Rows::plain(a), b, bias, dst, m, k, n, kind) };
}

/// # Safety
/// Same dimensions and buffers as matmul_join. Launch 128 threads
/// and ceil(m/32) * ceil(n/32) blocks.
#[kernel]
pub unsafe fn matmul_join_square(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    weights: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    first: u32,
    second: u32,
) {
    let rows = Rows::joined(a, b, c, first, second);
    unsafe { square::<true>(rows, weights, bias, dst, m, k, n, kind) };
}

// One left and one right vector per thread. Each lane accumulates two
// rows and four columns in the same 256-term groups as matmul_pipeline.
#[device]
unsafe fn square<const JOIN: bool>(
    a: Rows,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    static mut DATA: SharedArray<F32x4, 512> = SharedArray::UNINIT;
    let base = unsafe { SharedArray::as_raw_mut_ptr(&raw mut DATA) };
    let tid = thread::threadIdx_x();
    let x = tid % 8;
    let y = tid / 8;
    let block = thread::blockIdx_x();
    let across = n.div_ceil(32);
    let down = m.div_ceil(32);
    let tile = block / across;
    let batch = tile / down;
    let row = tile % down * 32;
    let col = block % across * 32 + x * 4;

    let a0 = batch * m + (row + tid / 4).min(m - 1);
    let shift = tid % 4 * 4;
    let b0 = (batch * k + y) * n + col.min(n - 4);
    let mut left = unsafe { a.read(JOIN, k, a0, shift) };
    let mut right = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    // Offset alternating pairs of rows into different shared banks.
    let lane = (tid ^ ((tid >> 3) & 1)) as usize;
    let mut acc = [[0.0f32; 4]; 2];
    let mut sum = [[0.0f32; 4]; 2];
    let mut start = 0u32;
    while start < k {
        let stage = unsafe { base.add((start / 16 % 2) as usize * 256) };
        unsafe {
            *stage.add(lane) = left;
            *stage.add(128 + tid as usize) = right;
        }
        // Every reader of the previous stage has finished before reuse.
        thread::sync_threads();
        start += 16;
        if start < k {
            left = unsafe { a.read(JOIN, k, a0, shift + start) };
            right = unsafe { *b.add((b0 + start * n) as usize).cast::<F32x4>() };
        }
        #[unroll]
        for q in 0..4u32 {
            let at = (y * 4 + (q ^ ((y / 2) & 1))) as usize;
            let top = unsafe { *stage.add(at) };
            let bottom = unsafe { *stage.add(at + 64) };
            #[unroll]
            for i in 0..4 {
                let pos = 128 + (q * 4 + i as u32) * 8 + x;
                let weights = unsafe { *stage.add(pos as usize) };
                #[unroll]
                for j in 0..4 {
                    acc[0][j] = fma_rn_f32(top.0[i], weights.0[j], acc[0][j]);
                    acc[1][j] = fma_rn_f32(bottom.0[i], weights.0[j], acc[1][j]);
                }
            }
        }
        if start % GROUP == 0 || start == k {
            #[unroll]
            for i in 0..2 {
                #[unroll]
                for j in 0..4 {
                    sum[i][j] = add_rn_f32(sum[i][j], acc[i][j]);
                    acc[i][j] = 0.0;
                }
            }
        }
    }

    #[unroll]
    for i in 0..2 {
        let row = row + y + i as u32 * 16;
        if row < m && col < n {
            let pos = (batch * m + row) * n + col;
            unsafe { store::<STANDARD>(sum[i], bias, bias, bias, dst, col, pos, kind) };
        }
    }
}
