# Steelix runtime guide

| Backend | Load a model |
| --- | --- |
| CPU | `Session::from_file(path)?`. For embedded weights, also `Session::from_memory(bytes)?`. Up to 8 threads, AVX-512 when available. |
| WGPU | `Session::builder().with_backend(steelix::gpu::Wgpu).commit_from_file(path)?` |
| CUDA | Enable `cuda` and use `Session::builder().with_backend(steelix::cuda::Cuda).commit_from_file(path)?` |

Check `session.device_name()` for the device and graphics API. Build CPU-only with `--no-default-features`.

Windows prefers discrete Vulkan unless you set `WGPU_BACKEND`. CPU workers prefer distinct cores sharing one L3 cache. Larger pools can span caches with equal core counts. Set `STEELIX_NO_AFFINITY=1` for Windows scheduling.

## CUDA

Use CUDA through the Rust API or the [native benchmark](#benchmark-a-model). The [`steelix check` command](cli.md#will-it-load) loads models on CPU.

In a checkout of this branch, use `cargo build --features cuda` for CPU, WGPU and CUDA together. Use `--no-default-features --features cuda` for CPU and CUDA. The default build keeps CPU and WGPU.

CUDA needs Linux or Windows, an NVIDIA GPU with compute capability 7.5 or later and a driver supporting CUDA 12 or later. Set `CUDA_VISIBLE_DEVICES` before starting the process to choose the first visible GPU. The driver compiles the bundled [Rust kernels](../tools/cuda/README.md) at load time. Inference requires no CUDA Toolkit.

```rust
use steelix::{Session, cuda::Cuda};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder()
        .with_backend(Cuda)
        .commit_from_file("tests/fixtures/linear.onnx")?;
    println!("{}", session.device_name());
    let outputs = session.infer(&[2.0, -3.0])?;
    assert_eq!(outputs["y"].as_slice(), &[-9.0, -11.0, -13.0]);
    Ok(())
}
```

Reuse a session for a fixed input shape. Steelix keeps weights and working buffers on the GPU and replays the operations as a CUDA graph. Independent operations can run together. Steelix uses a private stream and restores the calling thread’s CUDA context after loading, running or dropping a session.

For ONNX files of at least 384 MiB, Steelix can copy weights used by a single matrix product to CUDA while reading the rest of the file. The upload queue holds up to eight complete matrices of at most 16 MiB each. On compatible GPUs, Steelix packs eligible matrices before upload when every weight fits exactly in 16 bits.

Larger matrices whose dimensions rule out packing can travel in reusable 4 MiB blocks. This saves system RAM when the file lists the dimensions and type before the raw weights. The first upload can queue up to 192 MiB while the driver starts. Later uploads of this kind queue one block at a time. Steelix reads the file again if later fields change how to interpret the weights or if the importer needs them on the CPU to compute a constant.

CUDA supports cached attention, byte quantization and dequantization, integer matrix products, packed embedding tables and selected low-bit projections. For models whose output size depends on input values, see [data-dependent shapes](#data-dependent-shapes). Steelix reports missing drivers and unsupported operations when compiling a plan. An error in a conditional branch can surface when that branch is selected.

On GPUs with compute capability 8.0 or later, eligible matrix products use Tensor Cores, dedicated hardware for multiplying matrices. Steelix packs a constant matrix only when each weight fits exactly in the 16-bit BF16 format. Nonzero weights with magnitudes below 2⁻¹²⁶ or above 2⁶⁴ stay in 32-bit floats. It normally splits each 32-bit input into three parts and adds their products in 32-bit floats.

For large products, Steelix can use two parts when the weights also fit exactly in a scaled 16-bit format called FP16. On each run, the GPU checks the current input and the partial sums. If the estimated error is too large, the GPU uses all three parts for that block. Both paths accumulate in 32-bit floats. Rounding and the treatment of very small values can differ from CPU and WGPU.

Some 3×3 convolutions use a Winograd transform, which reduces multiplication by combining nearby pixels and filter weights. This changes rounding order. Steelix uploads the original weights and expands them once on the GPU. The expanded filters can use up to 140 MiB of extra video memory per plan.

For repeated rows, CUDA checks the live input bits on each run before reusing a result. Throughput on heavily padded text can differ from throughput on full passages.

CUDA assigns temporary tensors to aligned ranges in a shared GPU buffer after combining operations. Tensors used in the same kernel have disjoint ranges. Later kernels can reuse part or all of an expired tensor’s space. Weights stay separate and outputs stay live until readback.

For 32-bit float outputs totaling 256 KiB through 64 MiB, CUDA can copy directly into reusable page-locked system RAM. These pages stay at fixed locations during transfers. Other output types may require a conversion.

When output sizes depend on input values, Steelix lets callers read 32-bit floats directly from the transfer buffer. Growing this buffer can trigger a new CUDA graph capture. During growth the old and new buffers together can use up to 64 MiB of page-locked RAM. Steelix uses ordinary RAM if it cannot reserve enough pages. Both fixed and variable-size graphs keep kernel arguments on the stack during capture.

Some models accept one image at a time and return an image or a mask. Steelix CUDA can process up to four of those images together, targeting 128 MiB per intermediate tensor. That target applies to the largest individual buffer. The full session can use more GPU memory. Check `session.execution_batch_size()` for the actual group size.

For split batches, CUDA can write each group's results straight into their final positions. The 64 MiB limit includes both output buffers while Steelix sets up the larger one. If it cannot reserve enough pages, Steelix assembles the results after each group finishes.

Run `cargo test --locked --features cuda --test inference on_cuda -- --ignored --test-threads=1` to check a local GPU with the included models.

### Reuse a CUDA input buffer

Use `PinnedInput` when you can prepare one `f32` input directly in the buffer. If you already have a slice of floats, pass it to `session.infer`. An extra copy can erase the speedup.

```rust
use steelix::{
    Session,
    cuda::{Cuda, PinnedInput},
};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder()
        .with_backend(Cuda)
        .commit_from_file("tests/fixtures/linear.onnx")?;
    let len = session.inputs()[0].shape().iter().product();
    let mut input = PinnedInput::new(len)?;

    for sample in [[255_u8, 0], [64, 128]] {
        for (dst, byte) in input.as_mut_slice().iter_mut().zip(sample) {
            *dst = f32::from(byte) / 255.0;
        }
        let outputs = session.infer(input.as_slice())?;
        println!("{:?}", outputs["y"].as_slice());
    }
    Ok(())
}
```

`len` counts floats, including the batch. CUDA locks these pages in system RAM so it can upload them directly. Each buffer is limited to 64 MiB. Allocation can fail under memory pressure.

## What stays on the GPU

The CPU prepares inputs before upload, including [some embedding lookups](#multiple-inputs). With a hardware adapter, each fixed-shape CUDA or WGPU run keeps intermediate tensors on the GPU after upload. The CPU submits work and waits for outputs and any index error flag.

Steelix can split [batches](#batches) into separate runs. For [data-dependent shapes](#data-dependent-shapes), CUDA and WGPU compute shapes on the GPU. If a buffer is too small, the GPU reports the required capacity. Steelix grows the buffer, retries and reuses the space on later calls. Intermediate tensors stay on the GPU.

## Run a model

Use row-major order matching `session.inputs()[0].shape()`, including the batch.

| Input | Rust |
| --- | --- |
| Flat `f32` | `let out = session.infer(&pixels)?;` checks length only |
| Named, shaped or multiple | `let out = session.run(inputs!["images" => input])?;` with one `TensorRef` per input |
| Move a vector without copying | `let mut x = steelix::Tensor::from_array(([1, 3, 640, 640], pixels))?;` |
| Reuse | Update `x.as_mut_slice()`. Pass `inputs![&x]` alone or `x.view()?` alongside other inputs. |

Each worker needs its own session. Copy results you need to keep before the next run.

### Discover inputs and outputs at runtime

Match `session.inputs()` by `input.name()`. Use `input.shape()` for `shape`.

| `input.element_type()` | `TensorRef` |
| --- | --- |
| Float32 | `TensorRef::from_slice(shape, floats)?` |
| Int32 | `TensorRef::from_i32_slice(shape, ints)?` |
| Int64 | `TensorRef::from_i64_slice(shape, longs)?` |
| Bool | `TensorRef::from_bool_slice(shape, flags)?` |

Collect `inputs![tensor]` in model order. `session.run(feeds.as_slice())?` returns [borrowed outputs](#inspect-a-model).

## Browser

Wasm CPU and WebGPU support desktop input and output types, named inputs, external weights and fixed input shapes. Check browser memory and WebGPU buffer limits.

Run `rustup target add wasm32-unknown-unknown` then `cargo build --lib --target wasm32-unknown-unknown`.

| Backend | Embedded weights | Run |
| --- | --- | --- |
| Single-threaded Wasm CPU | `Session::from_memory(bytes)?` | `session.run(feeds)?` |
| WebGPU | `steelix::gpu::WebGpuSession::from_memory(bytes).await?` | `session.run(feeds).await?` |

For one flat FP32 input, use `infer`. Both backends return named outputs. Use `outputs.values()` to iterate tensors alone. Supply external weights by relative ONNX path with forward slashes.

```rust
let files = [("table.bin", weights.as_slice())];
let mut session = Session::builder()
    .with_input_shapes([("ids", vec![2]), ("x", vec![2, 2])])
    .commit_webgpu_from_memory_with_weights(&graph, &files).await?;
```

Use `commit_from_memory_with_weights(&graph, &files)?` on CPU. For embedded weights with custom shapes or batches, use `commit_from_memory` or `commit_webgpu_from_memory`.

For SIMD128 browsers, build with `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128"`. This processes four floats per instruction for matrix multiplication and dense or depthwise convolution. Omit for portable scalar builds.

CI runs [Chromium tests](../tests/inference.rs) on Wasm CPU and WebGPU with SwiftShader (software GPU).

## Model support

Use trusted graphs with nodes in dependency order. Steelix skips full schema validation.

| Feature | Limits |
| --- | --- |
| Opset | 11+. Opsets 7–10 support common image and matrix operations with original attributes, including single-axis Slice with unit steps. |
| Weights | FP32, INT32, INT64, INT8, UINT8 or Boolean. Resolve relative paths with `commit_from_file` or pass bytes to `commit_from_memory_with_weights`. |
| Inputs | Contiguous FP32, INT32, INT64 or Boolean. Up to 8 dimensions, fixed per session. Set named shapes with `with_input_shapes`. |
| Outputs | FP32, UINT8, INT32, INT64 and Boolean |
| Fixed-shape graphs | IDs and intermediate integers must fit exactly in FP32. Integer outputs must lie strictly between −2²⁴ and 2²⁴. |

### Data-dependent shapes

`Unique`, `NonZero`, `ScatterElements`, bounded `Loop` and time-major `LSTM` require opset 13+, embedded weights and FP32 or INT64 inputs and outputs. Skip `with_batch_size`. Read shapes after inference.

Use CPU, CUDA or WGPU on Vulkan. Vulkan requires 64-bit integer and floating-point shaders and 16 bytes of immediate data. Direct3D 12, Metal and browser WebGPU require fixed intermediate shapes.

## Inspect a model

`Session::inspect_from_file(path)?` and `Session::inspect_from_memory(bytes)?` read declarations without weights. [Load the model](cli.md#will-it-load) and use `session.inputs()` for required inputs.

| Goal | API |
| --- | --- |
| Metadata | `session.metadata()?` exposes `name()`, `producer()`, `version()`, `domain()`, descriptions and `custom("task")`. |
| Compiled output | `session.outputs()[0].element_type()` and `.shape()` |
| Model order | `outputs.keys()`, `outputs.iter()` or `for (name, tensor) in &outputs` |
| Exactly two outputs | `let [boxes, masks] = outputs.as_array()?;` |
| Name | `outputs.get("output0")` searches without allocating. `outputs["output0"]` panics if absent. |
| Unknown type | Match `tensor.data()` against `TensorData::Float32(values)`, `Int64`, `Int32`, `UInt8`, `Bool` and `_`. Values are borrowed slices. |
| Typed output | `let (shape, ids) = outputs[0].try_extract_tensor::<i64>()?;` preserves integers. `as_slice()` exposes FP32 and can round large IDs. |

## Benchmark inputs

`B` is batch size. Pass contiguous FP32 slices to `TensorRef::from_slice`.

| Model | Input | Preparation | Output |
| --- | --- | --- | --- |
| [YOLO26n-seg](performance-comparison.md#reproduce) | `[B, 3, 640, 640]` | RGB planes, 0–1 | Raw detections and mask prototypes |
| SpeciesNet v4.0.0a | `[B, 480, 480, 3]` | RGB per pixel, 0–1 | `Identity:0`, 2,498 scores per image |
| DINOv3 ViT-S/16 | `[B, 3, 224, 224]` | Scale RGB to 0–1, subtract `[0.485, 0.456, 0.406]` then divide by `[0.229, 0.224, 0.225]` | `image_embeds`, 384 values per image |
| Perch v2 | `[B, 160000]` | 5 seconds mono, 32 kHz | Labels, audio embeddings, spectrogram |
| EmbeddingGemma 300M | Two `[B, 128]` INT64 arrays | Token IDs and mask (1 text, 0 padding) | 768 values per token and per passage |

## Multiple inputs

Named inputs accept any order.

Place [EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/tree/main/onnx) weights in `model.onnx_data` beside `model.onnx`. Keep external files unchanged until you drop the session. Use the [benchmark tokenizer and prefix](../tools/text_inputs.py).

```rust
use steelix::{Session, TensorRef, inputs};

let shape = [1, 128];
let mut session = Session::builder()
    .with_input_shapes([("input_ids", shape), ("attention_mask", shape)])
    .commit_from_file("model.onnx")?;

let outputs = session.run(inputs![
    "input_ids" => TensorRef::from_i64_slice(shape, &ids)?,
    "attention_mask" => TensorRef::from_i64_slice(shape, &mask)?,
])?;
let embedding = outputs["sentence_embedding"].as_slice();
```

For EmbeddingGemma’s external table of 32-bit floats, Steelix selects the requested rows on the CPU before upload. Windows maps that table read-only. When the graph computes the row numbers, the GPU performs the lookup.

## Batches

Batch independent samples on the first axis. Check against single runs. Each size needs separate weights and buffers.

```rust
let session = steelix::Session::builder()
    .with_batch_size(4)
    .commit_from_file("yolo11n-seg.onnx")?;
```

| Goal | How |
| --- | --- |
| Short final batch | `session.into_padded_batches()?` repeats the last sample and drops padded results. One FP32 input. |
| Parallelism | `session.execution_batch_size()` counts samples processed together, sometimes fewer than requested. |
| Set dimensions | `.with_input_shape([4, 3, 512, 512])`. The first dimension must match `with_batch_size` when set. |
| Compare batching | [BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) |

## ONNX operators

These limits apply to fixed-shape graphs. See [CUDA limitations](#cuda) and [data-dependent shapes](#data-dependent-shapes).

| Operators | Limits |
| --- | --- |
| Conv, ConvTranspose | 1D/2D. Grouped and dilated Conv with explicit, VALID or SAME padding. ConvTranspose requires non-overlap or depthwise 4×4, stride 2, padding 1. |
| AveragePool, MaxPool, GlobalAveragePool, GlobalMaxPool, BatchNormalization | 1D/2D local pooling. Padded averages require `count_include_pad=1`. MaxPool supports ceiling mode and returns values only. BatchNormalization requires matrices or images and constant channel parameters. |
| MatMul, Gemm | Matching batches or shared right matrix. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| LayerNormalization, Softmax, Gelu, Erf, Relu, PRelu, Sigmoid, HardSigmoid, HardSwish | Last-axis normalization. GELU via error function or tanh approximation. |
| SimplifiedLayerNormalization, SkipSimplifiedLayerNormalization, CumSum | Last-axis RMS normalization with FP32 scale. Forward inclusive sums on a constant axis. |
| RotaryEmbedding, MultiHeadAttention, GroupQueryAttention | `com.microsoft` v1. Full split-half rotation. Dense additive masks for self-attention, key/value cache for causal grouped attention. |
| QuantizeLinear, DequantizeLinear, DynamicQuantizeLinear, MatMulInteger | INT8/UINT8 quantization and matrix products |
| MatMulNBits | `com.microsoft` v1. Packed 2-, 4- or 8-bit weights in power-of-two blocks ≥16 |
| Add, Sub, Mul, Div, Max, Mod, Pow | Two broadcastable operands |
| Abs, Ceil, Clip, Cos, Exp, Floor, Log, Neg, Reciprocal, Sin, Sqrt, Tanh | Elementwise floating-point math. Static clip limits. |
| Greater, GreaterOrEqual, Less, Equal, And, Xor, Not, Where, Cast | Broadcast comparisons and selection. Cast to FP32, small integer indices, UINT8 or Boolean. Widen UINT8 before arithmetic. |
| ReduceL2, ReduceMax, ReduceMean, ReduceSum, ArgMax | Consecutive axes. ArgMax chooses the first maximum. |
| Gather, GatherElements, TopK | Exact FP32 indices up to 2²⁴. GatherElements requires matching non-indexed dimensions. TopK selects largest values on the last axis. |
| Concat, Split, Slice, Reshape, Flatten, Transpose, Squeeze, Unsqueeze, Expand, Tile, DepthToSpace | Static sizes, axes and slice bounds |
| Pad, Resize | Zero or reflect padding in dimension order, no axes input. Nearest-neighbor upsampling by integer factors or bilinear interpolation with half-pixel or aligned-corner coordinates. Sizes or scales must yield whole dimensions. |
| GridSample | 2D bilinear, zero padding, either corner alignment |
| DFT, STFT | One-sided real forward transforms, power-of-two lengths 2–1024. STFT requires a matching window. |
| Shape, Size, Range, Constant, ConstantOfShape, Identity | Known inputs resolve at load. Constants support [weight types](#model-support). |
| If, ScatterND, SplitToSequence, SequenceAt | `If` accepts constants or one shared condition (Boolean input or `scalar input == constant`). Static ScatterND assignments. Explicit split lengths and constant sequence positions. |

## Backend development and memory reuse

Slot sizes are capacities in floats. Step lengths specify output size. Copies can target different ranges in one slot.

| Component | Behavior |
| --- | --- |
| [Importer](../src/import.rs) | Resolves shapes, packs weights, uses channels-last spatial storage and fuses Conv/Sigmoid/Mul into Conv with SiLU. |
| [Memory planner](../src/arena.rs) | CPU, Vulkan HAL and CUDA reuse ranges after the last read. Portable WGPU reuses whole slots. Outputs stay live through readback. |
| [Caller-built plans](../src/backend/direct.rs) | CPU, WGPU and CUDA check slot capacities, shapes, buffer lengths and lookup indices. |
| [CPU](../src/cpu) | Reuses Rayon workers, tensors and AVX-512 packed weights. Eligible 3×3 filters share Winograd scratch storage. |
| [WGPU](../src/gpu) | Reuses pipelines, bind groups and buffers. Portable WGPU records one pass per call. Fused attention avoids the full score matrix. |
| [CUDA](../src/cuda) | Runs a fixed sequence of Rust kernels using a private stream and a reusable graph. Large dot products with few output tiles share up to 24 MiB of temporary GPU storage. |
| [Vulkan upload](../src/gpu/replay/weights.rs) | Reuses CPU filter storage. Large uploads overlap CPU preparation and GPU copies across two pages (8 MiB total), freed before inference. |
| [Vulkan HAL](../src/gpu/replay.rs) | Compatible Windows and Linux devices replay commands, grouping independent dispatches and reusing storage. Oversized buffers trigger a smaller layout, then portable WGPU. |
| [Classifier fusion](../src/import/fold.rs) | Combines matrix multiplication and maximum selection per clip when only the highest score matters. |
| [New device](../src/backend.rs) | Implement `backend::Backend::compile` returning `backend::Executable`. Allocate once. Fill supplied outputs in `run`. |
| [Optional hooks](../src/gpu/opening.rs) | `prepare` overlaps device setup with import. `compile_owned` takes ownership of weights. |

## Verify a model

Use the standalone `yolo11n-seg.onnx` graph from [BoquilaHub](../tools/study.json). The following example checks both output shapes with a blank image.

```rust
use steelix::{Session, TensorRef, inputs};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder().commit_from_file("yolo11n-seg.onnx")?;
    let pixels = vec![0.0; 3 * 640 * 640];
    let input = TensorRef::from_slice([1, 3, 640, 640], &pixels)?;
    let outputs = session.run(inputs!["images" => input])?;

    println!("Detections {:?}", outputs["output0"].shape());
    println!("Mask prototypes {:?}", outputs["output1"].shape());
    Ok(())
}
```

For unnamed input, use `let outputs = session.infer(&pixels)?;`.

For photos, supply 640×640 red, green and blue planes scaled to 0–1. Your app filters duplicate boxes and builds masks.

## Benchmark a model

Use the native [steelix-bench executable](https://github.com/boquila/steelix/tree/steelix-bench) for new measurements. Preview a Hub model and backend from the extracted folder.

```sh
./steelix-bench --study hub --models yolo11n-seg --backend steelix-cpu --plan
```

Remove `--plan` for a missing measurement. The executable downloads the verified graph, generates repeatable inputs and checks outputs against ONNX Runtime CPU. Keep the report and cache together to resume with the same command. To use the graph in the Rust example, copy the file named by its `sha256` in the [manifest](../tools/study.json) from the benchmark cache to `yolo11n-seg.onnx`.

| Goal | Command or option |
| --- | --- |
| Multiple batch sizes | Add `--batches 1 4 8`. |
| Steelix on GPU | Replace `steelix-cpu` with `steelix-vulkan`, `steelix-metal` or `steelix-cuda` on a supported device. |
| Local ONNX file and photo | Use `--onnx yolo11n-seg.onnx --shape 1 3 640 640 --input photo.bin` in place of `--study hub --models yolo11n-seg`. Supply raw little-endian 32-bit floats in the plane order above. |
| Runtime tests | `cargo test --release` |
| WGPU tests | `cargo test --release -- --include-ignored` |
| [Redraw published plots](../tools/ultralytics/README.md#redraw-without-inference) | Run `python tools/plot_bench.py` at the repository root. Add `--check` to verify saved plots without changing them. |
