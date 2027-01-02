//! Device boundary. Compile once per concrete input shape. All indices refer
//! to reusable storage slots, including packed weights and the input.
use crate::{Result, value::Tensor};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
pub(crate) mod attention;
mod direct;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
pub(crate) mod post;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
pub(crate) mod rotary;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
mod select;

pub(crate) const MAX_ELEMENTS: usize = 1 << 28;

/// A plan constructed and shape-checked by the ONNX importer. User-built
/// plans always go through the public, validated backend entry points.
#[doc(hidden)]
pub struct ImportedPlan(pub(crate) Plan);

impl ImportedPlan {
    // Each backend can finish fusing operations before temporary buffers alias.
    pub(crate) fn finish(mut self) -> Result<Plan> {
        self.0.reuse();
        // Only live buffers need storage. In particular, fused attention
        // does not materialize its quadratic matrix of probabilities.
        anyhow::ensure!(
            self.0.slots.iter().all(|s| s.size <= MAX_ELEMENTS),
            "tensor exceeds storage limit"
        );
        Ok(self.0)
    }
}

#[doc(hidden)]
pub enum DynamicDevice {
    Cpu(usize),
    #[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
    Gpu(crate::gpu::DynamicContext),
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    Cuda(crate::cuda::DynamicContext),
}

/// Recreate the original backend settings without retaining a device or a
/// one-shot setup worker. Only the factory has to travel with the session.
pub type BatchFactory = Box<dyn Fn() -> crate::session::SessionBuilder + Send>;

/// Model-local ownership of constants that survive a change of input shape.
/// Only the compiling backend populates its field.
#[derive(Default)]
#[doc(hidden)]
pub struct BatchState {
    pub(crate) cpu: Option<crate::cpu::BatchWeights>,
    #[cfg(feature = "wgpu")]
    pub(crate) gpu: Option<crate::gpu::BatchWeights>,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub(crate) cuda: Option<crate::cuda::BatchWeights>,
    pub(crate) reused: Vec<usize>,
}

/// One candidate compilation. Never mutate the live plan on a failed attempt.
#[doc(hidden)]
pub struct BatchWeights<'a> {
    #[cfg(feature = "wgpu")]
    pub(crate) batch: usize,
    // (initializer index in the original model, slot in the imported plan).
    pub(crate) slots: &'a [(usize, usize)],
    pub(crate) previous: &'a BatchState,
    pub(crate) next: &'a mut BatchState,
}

// Only Steelix can request mutable access to a runner's allocations.
#[doc(hidden)]
pub struct BatchAccess(pub(crate) ());

impl BatchWeights<'_> {
    pub(crate) fn reuse(&mut self, id: usize) {
        self.next.reused.push(id);
    }
}

#[derive(Debug)]
pub(crate) struct Repack;

impl std::fmt::Display for Repack {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str("batch requires a different weight layout")
    }
}

impl std::error::Error for Repack {}

pub trait Backend {
    /// Opt in to [crate::Session::set_batch_size]. Return a fresh builder
    /// configured for this backend, before any device setup.
    fn batch_factory(&self) -> Option<BatchFactory> {
        None
    }

    /// Target input bytes for fixed images with a compact result.
    #[doc(hidden)]
    fn image_input_limit(&self) -> usize {
        0
    }

    /// Target bytes per intermediate when tiling dense image batches.
    #[doc(hidden)]
    fn image_workspace(&self) -> u64 {
        0
    }

    // Compiling Steelix's own tests requires an explicit choice on every
    // backend, including the replacement returned by prepare(). Downstream
    // implementations can still support fixed shapes only.
    #[cfg(test)]
    #[doc(hidden)]
    fn dynamic_device(&self) -> Result<DynamicDevice>;

    #[cfg(not(test))]
    #[doc(hidden)]
    fn dynamic_device(&self) -> Result<DynamicDevice> {
        anyhow::bail!("backend does not support data-dependent shapes")
    }

    /// Optionally start device setup during model import. The returned
    /// backend owns this session's setup and any batch fallback attempts.
    fn prepare(&self) -> Option<Box<dyn Backend>> {
        None
    }

    #[doc(hidden)]
    fn prepare_batch(&self, _state: &BatchState) -> Option<Box<dyn Backend>> {
        self.prepare()
    }

    #[doc(hidden)]
    fn compile_batch(
        &self,
        plan: ImportedPlan,
        _weights: &mut BatchWeights<'_>,
    ) -> Result<Box<dyn Executable>> {
        self.compile_imported(plan)
    }

    #[doc(hidden)]
    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        self.compile_owned(plan.finish()?)
    }

    /// An alternative selected by a scalar feed may never run.
    #[doc(hidden)]
    fn compile_branch(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        self.compile_imported(plan)
    }

    fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>>;

    /// A backend can take ownership of constant buffers to avoid copying them.
    fn compile_owned(&self, plan: Plan) -> Result<Box<dyn Executable>> {
        self.compile(&plan)
    }
}
pub trait Executable: Send {
    /// Validate the device before another plan borrows its resources.
    #[doc(hidden)]
    fn check_batch_resize(&self) -> Result<()> {
        Ok(())
    }

    #[doc(hidden)]
    fn batch_slots(&mut self, _access: BatchAccess) -> Option<&mut [Vec<f32>]> {
        None
    }

    #[doc(hidden)]
    fn take_batch_weights(&mut self, _old: &mut dyn Executable, _state: &BatchState) {}

    fn device_name(&self) -> &str {
        std::any::type_name::<Self>()
    }
    /// Write every output in ONNX order into the supplied FP32 buffers
    /// using [Tensor::as_mut_slice].
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()>;

    /// A backend owning host-readable results can opt out of session
    /// scratch buffers. [Self::run_borrowed] must then also accept an
    /// empty output slice. [Self::run] must still support caller buffers.
    fn lends_outputs(&self) -> bool {
        false
    }

    /// Opt in to repeating one compiled tile and lending all its results
    /// together. Returning false leaves the ordinary per-tile copy in place.
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    fn prepare_repeats(&mut self, _repeats: usize) -> bool {
        false
    }

    /// Imported plans may borrow separate FP32 feeds instead of copying
    /// through a contiguous buffer. Other backends keep their original ABI.
    #[doc(hidden)]
    fn borrows_feeds(&self) -> bool {
        false
    }

    #[doc(hidden)]
    fn run_feeds<'a>(
        &'a mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        anyhow::ensure!(feeds.is_empty(), "unexpected input views");
        self.run_borrowed(input, outputs)
    }

    /// Return every tensor in ONNX order and shape, readable until the
    /// next call. The default lends the buffers filled by [Self::run].
    fn run_borrowed<'a>(
        &'a mut self,
        input: &[f32],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        self.run(input, outputs)?;
        Ok(outputs)
    }
}

#[derive(Clone)]
pub struct Plan {
    pub slots: Vec<Slot>,
    pub steps: Vec<Step>,
    pub input: usize,
    pub outputs: Vec<usize>,
    /// Logical I/O shapes in ONNX order. Reused slots can be larger.
    pub input_shape: Vec<usize>,
    pub output_shapes: Vec<Vec<usize>>,
}
#[derive(Clone)]
pub struct Slot {
    pub size: usize,
    pub initial: Option<Vec<f32>>,
}
#[derive(Clone)]
pub struct Step {
    pub op: Op,
    pub src: Vec<usize>,
    pub dst: usize,
    pub len: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum Activation {
    Identity,
    Silu,
    HardSwish,
    Sigmoid,
    Relu,
}
#[derive(Debug, Clone, Copy)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    IntDiv,
    Pow,
    IntPow,
    Max,
    PRelu,
    Equal,
    And,
    Xor,
    GreaterEqual,
    Mod,
    Fmod,
    Greater,
    Less,
}
#[derive(Debug, Clone, Copy)]
pub enum Map {
    Neg,
    Abs,
    Cos,
    Sin,
    Exp,
    Log,
    Sqrt,
    Reciprocal,
    Tanh,
    /// An exact class index or the negative padding marker for Remap.
    ClassIndex(u32),
    Floor,
    Ceil,
    Trunc,
    /// Truncate toward zero and retain the low eight bits.
    UInt8,
    Erf,
    Gelu,
    TanhGelu,
    /// Fused x * (1 + erf(x / sqrt(2))) * 0.5 with the original operation order.
    ErfGelu,
    Not,
    Bool,
    Clip(f32, f32),
    HardSigmoid(f32, f32),
    HardSwish,
    /// HardSwish between two scalar affine transforms.
    AffineHardSwish([f32; 4]),
}
pub(crate) fn reflect(x: i64, width: usize) -> usize {
    if width == 1 {
        return 0;
    }
    let period = 2 * (width as i64 - 1);
    let pos = x.rem_euclid(period);
    pos.min(period - pos) as usize
}

#[derive(Debug, Clone, Copy)]
pub enum Reduction {
    Sum,
    Mean,
    L2,
    Max,
    ArgMax,
}
#[derive(Debug, Clone, Copy)]
pub enum TableFormat {
    Byte { signed: bool },
    Half { fp16: bool },
}

/// The cache stores heads contiguously, the new projection stores tokens contiguously.
#[derive(Debug, Clone, Copy)]
pub struct KvCache {
    pub tokens: usize,
    pub total: usize,
    pub heads: usize,
    pub width: usize,
}

#[derive(Debug, Clone)]
pub enum Op {
    /// NHWC, kernel `[ky,kx,input/group,output]`, bias `[output]`.
    Conv(Conv),
    Unary(Activation),
    Map(Map),
    Reduce {
        kind: Reduction,
        width: usize,
        inner: usize,
    },
    /// Normalize the last dimension and multiply by a learned scale.
    RmsNorm {
        width: usize,
        epsilon: f32,
    },
    CumSum {
        width: usize,
        inner: usize,
    },
    /// Split-half rotary embeddings for [batch, tokens, heads, width].
    RotaryEmbedding {
        heads: usize,
        width: usize,
        positions: usize,
    },
    /// Scaled dot product attention with an additive bias and optional shared K/V heads.
    MultiHeadAttention {
        batch: usize,
        tokens: usize,
        heads: usize,
        kv_heads: usize,
        width: usize,
        scale: f32,
    },
    CacheAppend(KvCache),
    CausalAttention {
        cache: KvCache,
        heads: usize,
        scale: f32,
        window: usize,
        softcap: f32,
    },
    LayerNorm {
        width: usize,
        epsilon: f32,
    },
    /// Zero-padded bilinear sampling of NCHW planes at normalized (x, y)
    /// coordinates. Each batch shares its grid across all channels.
    GridSample {
        image: [usize; 3], // C, H, W
        points: usize,
        align_corners: bool,
    },
    Gather {
        width: usize,
        inner: usize,
        indices: usize,
    },
    /// Gather whole rows of a losslessly packed table.
    PackedGather {
        width: usize,
        inner: usize,
        format: TableFormat,
    },
    /// Multiply by the transpose of a table of exact FP16 or BF16 panels.
    HalfProjection {
        k: usize,
        n: usize,
        fp16: bool,
    },
    /// Independent row indices for each outer block of a batched table.
    GatherRows {
        width: usize,
        inner: usize,
        indices: usize,
    },
    GatherElements {
        width: usize,
        inner: usize,
        count: usize,
    },
    TopK {
        width: usize,
        k: usize,
    },
    Remap {
        inner: usize,
    },
    /// Bilinear interpolation using half-pixel coordinates.
    Upsample {
        input: [usize; 4],
        output: [usize; 4],
    },
    /// Bilinear interpolation with the first and last pixel centers aligned.
    UpsampleAligned {
        input: [usize; 4],
        output: [usize; 4],
    },
    /// Interpolate NHWC pixels and return the first winning channel per pixel.
    /// The output has shape [batch, height, width, 1].
    UpsampleArgMax {
        input: [usize; 4],
        output: [usize; 4],
        align_corners: bool,
    },
    DepthTranspose {
        input: [usize; 4],
        output: [usize; 4],
    },
    /// Contiguous windows with zero padding. One frame pads one axis.
    Frames {
        signal: usize,
        frames: usize,
        len: usize,
        hop: usize,
        left: usize,
    },
    /// Real one-sided transform. A short unwindowed signal is zero-extended.
    Fourier {
        len: usize,
        hop: usize,
        frames: usize,
        signal: usize,
        window: bool,
    },

    Binary {
        kind: Binary,
        shape: Vec<usize>,
        a: Vec<usize>,
        b: Vec<usize>,
    },
    /// Condition, true value, false value, with one broadcast stride vector per input.
    Where {
        shape: Vec<usize>,
        strides: [Vec<usize>; 3],
    },
    /// Output dimensions and corresponding input strides.
    Permute {
        shape: Vec<usize>,
        strides: Vec<usize>,
    },
    /// Copy a run of contiguous values per row from one slot to another.
    Copy {
        rows: usize,
        width: usize,
        from: usize,
        to: usize,
        src_pitch: usize,
        dst_pitch: usize,
    },
    Softmax {
        axis: usize,
        inner: usize,
    },
    GlobalAveragePool {
        spatial: usize,
    },
    /// Split-half rotary embedding. Each period of rotated elements
    /// follows a prefix of unrotated elements in the same attention head.
    #[doc(hidden)]
    #[non_exhaustive]
    Rotary {
        width: usize,
        period: usize,
        prefix: usize,
    },
    /// Internal kernel for softmax((Q @ transpose(K)) * scale) @ V.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
    #[doc(hidden)]
    #[non_exhaustive]
    Attention64 {
        tokens: usize,
        queries: usize,
        scale: f32,
    },
    /// Attention with 32 channels per head, producing transposed values.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
    #[doc(hidden)]
    #[non_exhaustive]
    Attention32 {
        tokens: usize,
    },
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
    #[doc(hidden)]
    #[non_exhaustive]
    BiasGelu {
        width: usize,
        kind: Map,
    },
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
    #[doc(hidden)]
    #[non_exhaustive]
    BiasResidual {
        width: usize,
        scaled: bool,
    },
    /// Shared matrix projection followed by a maximum over each group of rows.
    MaxProjection {
        rows: usize,
        k: usize,
        n: usize,
    },
    MatMul {
        m: usize,
        k: usize,
        n: usize,
    },
    /// Scale and zero point of the input, including zero in its range.
    QuantizationRange {
        len: usize,
    },
    /// None decodes bytes. Otherwise encode to signed or unsigned bytes.
    LinearQuantization {
        width: usize,
        inner: usize,
        signed: Option<bool>,
    },
    MatMulInteger {
        m: usize,
        k: usize,
        n: usize,
        row_zero: bool,
        column_zero: bool,
    },
    /// Unsigned rows times signed 4-byte groups with column sums appended.
    PackedMatMulInteger {
        k: usize,
        n: usize,
    },
    /// Weight-only quantization, packed along K in output-major order.
    MatMulNBits {
        k: usize,
        n: usize,
        bits: usize,
        block: usize,
        zero_points: bool,
    },
    MaxPool {
        average: bool,
        input: [usize; 4],
        output: [usize; 4],
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: [usize; 2],
    },
    Resize {
        input: [usize; 4],
        scale: [usize; 2],
    },
    /// Add two or three NHWC maps after nearest-neighbor upsampling.
    ResizeSum {
        output: [usize; 4],
        scales: Vec<[usize; 2]>,
    },
}

impl Op {
    pub(crate) fn gather_width(&self) -> Option<usize> {
        match *self {
            Self::Gather { width, .. }
            | Self::GatherRows { width, .. }
            | Self::GatherElements { width, .. }
            | Self::PackedGather { width, .. } => Some(width),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Conv {
    pub input: [usize; 4],
    pub output: [usize; 4],
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub pad: [usize; 2],
    pub groups: usize,
    pub activation: Activation,
}

impl Plan {
    /// Count consumers, including outputs retained by the caller.
    pub(crate) fn uses(&self) -> Vec<usize> {
        let mut uses = vec![0; self.slots.len()];
        for &id in self.steps.iter().flat_map(|s| &s.src).chain(&self.outputs) {
            uses[id] += 1;
        }
        uses
    }

    /// The last writer of a value, including multi-part concatenations.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
    pub(crate) fn producers(&self) -> Vec<Option<usize>> {
        let mut producer = vec![None; self.slots.len()];
        for (i, s) in self.steps.iter().enumerate() {
            producer[s.dst] = Some(i);
        }
        producer
    }
    // At load time each value first has a unique slot. Reuse an expired
    // activation with the closest capacity. Constants live across runs.
    pub(crate) fn reuse(&mut self) {
        let mut last = vec![0; self.slots.len()];
        let mut live = vec![false; self.slots.len()];
        for (i, s) in self.steps.iter().enumerate() {
            for &id in s.src.iter().chain([&s.dst]) {
                last[id] = i;
                live[id] = true;
            }
        }
        for &id in &self.outputs {
            last[id] = usize::MAX;
            live[id] = true;
        }
        let mut map = vec![usize::MAX; last.len()];
        let mut expires = Vec::new();
        let mut old = std::mem::take(&mut self.slots);
        let mut order = vec![(0, self.input)];
        for (i, s) in self.steps.iter().enumerate() {
            order.push((i, s.dst));
        }
        for (id, slot) in old.iter_mut().enumerate() {
            // Discard shape constants and original copies of packed weights.
            if slot.initial.is_some() && live[id] {
                map[id] = self.slots.len();
                self.slots.push(Slot {
                    size: slot.size,
                    initial: slot.initial.take(),
                });
                expires.push(usize::MAX);
            }
        }
        for (i, id) in order {
            if map[id] != usize::MAX {
                continue;
            }
            let size = old[id].size;
            let j = (0..expires.len())
                .filter(|&j| expires[j] < i)
                .min_by_key(|&j| self.slots[j].size.abs_diff(size))
                .unwrap_or_else(|| {
                    self.slots.push(Slot {
                        size,
                        initial: None,
                    });
                    expires.push(0);
                    expires.len() - 1
                });
            self.slots[j].size = self.slots[j].size.max(size);
            expires[j] = last[id];
            map[id] = j;
        }
        self.input = map[self.input];
        for id in &mut self.outputs {
            *id = map[*id];
        }
        for step in &mut self.steps {
            step.dst = map[step.dst];
            for id in &mut step.src {
                *id = map[*id];
            }
        }
    }
}
