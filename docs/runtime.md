# Steelix runtime guide

**Steelix runs on CPU by default.** Choose WGPU or CUDA when you load a model. All three use the same Rust `Session` API.

| Backend | Desktop requirements | Selection in `Session::builder()` |
| --- | --- | --- |
| [CPU](#cpu) | No GPU required | Omit `with_backend` |
| [WGPU](#wgpu) | A driver for Vulkan (Linux or Windows), Direct3D 12 (Windows) or Metal (macOS) | `.with_backend(steelix::gpu::Wgpu)` |
| [CUDA](#cuda) | Linux or Windows, an NVIDIA GPU with compute capability 7.5+ and a driver supporting CUDA 12+ | `.with_backend(steelix::cuda::Cuda)` |

[Browser CPU and WebGPU](#browser) · [Supported operators](#onnx-operators) · [Benchmark a model](#benchmark-a-model)

## Build options

Use Rust 1.93 or later. The `wgpu` feature is on by default. Enable `cuda` for NVIDIA CUDA. The driver compiles the bundled instructions, so you can build and run Steelix without the CUDA Toolkit.

| Backends to include | From the repository root |
| --- | --- |
| CPU | `cargo build --no-default-features` |
| CPU and WGPU | `cargo build` |
| CPU and CUDA | `cargo build --no-default-features --features cuda` |
| CPU, WGPU and CUDA | `cargo build --features cuda` |

## Run a model

This example uses WGPU with the [linear model](../tests/fixtures/linear.onnx). Change or omit the `with_backend` line to select another backend. Check `session.device_name()` for the device and graphics API.

```rust
use steelix::Session;

fn main() -> steelix::Result<()> {
    let mut session = Session::builder()
        .with_backend(steelix::gpu::Wgpu)
        .commit_from_file("tests/fixtures/linear.onnx")?;
    println!("{}", session.device_name());
    let outputs = session.infer(&[2.0, -3.0])?;
    assert_eq!(outputs["y"].as_slice(), &[-9.0, -11.0, -13.0]);
    Ok(())
}
```

Reuse one session per worker and input shape. Copy any results you need before the next run. Arrange values in row-major order matching `session.inputs()[0].shape()`, including the batch.

| Input | Rust |
| --- | --- |
| Flat `f32` | `let out = session.infer(&pixels)?;` checks length only |
| Named, shaped or multiple | `let out = session.run(inputs!["images" => input])?;` with one `TensorRef` per input |
| Move a vector without copying | `let mut x = steelix::Tensor::from_array(([1, 3, 640, 640], pixels))?;` |
| Reuse | Update `x.as_mut_slice()`. Pass `inputs![&x]` alone or `x.view()?` alongside other inputs. |

### Discover inputs and outputs at runtime

Match `session.inputs()` by `input.name()`. Use `input.shape()` for `shape`.

| `input.element_type()` | `TensorRef` |
| --- | --- |
| Float32 | `TensorRef::from_slice(shape, floats)?` |
| Int32 | `TensorRef::from_i32_slice(shape, ints)?` |
| Int64 | `TensorRef::from_i64_slice(shape, longs)?` |
| Bool | `TensorRef::from_bool_slice(shape, flags)?` |

Collect `inputs![tensor]` in model order. `session.run(feeds.as_slice())?` returns [borrowed outputs](#inspect-a-model).

## CPU

Load a file with `Session::from_file(path)?`. For a model with embedded weights, you can also use `Session::from_memory(bytes)?`. To choose a thread count, use `.with_backend(steelix::cpu::Cpu { threads: 4 })`. Steelix defaults to at most eight worker threads and uses AVX-512 when available.

On Windows, workers prefer separate cores sharing one L3 cache. Set `STEELIX_NO_AFFINITY=1` to let Windows choose cores.

## WGPU

On Windows, Steelix tries a discrete Vulkan GPU first. Set `WGPU_BACKEND=vulkan` or `WGPU_BACKEND=dx12` before starting your app to request a specific graphics API.

For [data-dependent shapes](#data-dependent-shapes), use [browser WebGPU](#browser), Metal, Direct3D 12 with DXC or a Vulkan device with 64-bit shader support.

## CUDA

Use `.with_backend(steelix::cuda::Cuda)` in the [example](#run-a-model). Steelix uses the first visible NVIDIA GPU. Set `CUDA_VISIBLE_DEVICES` before starting your app to select it. Steelix restores the calling thread’s CUDA context after loading, running or dropping a session.

On GPUs with compute capability 8.0+, Steelix can use Tensor Cores for matrix multiplication. It packs constant weights only when they fit exactly in the chosen 16-bit format and adds the products in 32-bit floats. Rounding can differ across backends. See [how the CUDA kernels check precision](../tools/cuda/README.md).

Steelix reports missing drivers and unsupported operations when compiling a plan. A conditional branch may report an error the first time the model selects it.

### Reuse a CUDA input buffer

Use `PinnedInput` when you can prepare one `f32` input directly in the buffer. If you already have a slice of floats, pass it to `session.infer` to avoid an extra copy.

With the [linear model](#run-a-model) loaded on CUDA, reuse the same buffer for both samples.

```rust
let len = session.inputs()[0].shape().iter().product();
let mut input = steelix::cuda::PinnedInput::new(len)?;

for sample in [[255_u8, 0], [64, 128]] {
    for (dst, byte) in input.as_mut_slice().iter_mut().zip(sample) {
        *dst = f32::from(byte) / 255.0;
    }
    let outputs = session.infer(input.as_slice())?;
    println!("{:?}", outputs["y"].as_slice());
}
```

`len` counts floats, including the batch. CUDA locks these pages in system RAM so it can upload them directly. Each buffer is limited to 64 MiB. Allocation can fail under memory pressure.

## What stays on the GPU

The CPU prepares inputs, including [some embedding lookups](#multiple-inputs). With a hardware adapter, WGPU and CUDA keep weights and intermediate tensors on the GPU after upload. The CPU submits work and waits for outputs and any index error flag.

Steelix can split [batches](#batches) into separate runs. For [data-dependent shapes](#data-dependent-shapes), the GPU reports when a buffer is too small. Steelix grows it, retries and reuses the space on later calls.

## Browser

Wasm CPU and WebGPU support [data-dependent shapes](#data-dependent-shapes). Input shapes stay fixed for the session. Intermediate and output sizes can change on each call.

Both backends support named inputs and the same input and output types as on desktop. Check browser memory and WebGPU buffer limits.

Run `rustup target add wasm32-unknown-unknown` then `cargo build --lib --target wasm32-unknown-unknown`.

| Backend | Embedded weights | Run |
| --- | --- | --- |
| Single-threaded Wasm CPU | `Session::from_memory(bytes)?` | `session.run(feeds)?` |
| WebGPU | `steelix::gpu::WebGpuSession::from_memory(bytes).await?` | `session.run(feeds).await?` |

For one flat FP32 input, use `infer`. Both backends return named outputs. Use `outputs.values()` to iterate tensors alone.

For fixed-shape models with external weights, supply each file by relative ONNX path with forward slashes.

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

For example, `Unique` returns one value for `[1, 1, 1]` and three for `[1, 2, 3]`. Steelix computes the result size on the device for each call.

All backends support these models. Metal, Direct3D 12 and browser WebGPU store each 64-bit value in two 32-bit words. Vulkan requires 64-bit integer and floating-point shaders and 16 bytes of immediate data.

For Direct3D 12, use Shader Model 6.0 or later and the [DirectX Shader Compiler (DXC) 1.8.2502 or later](https://github.com/microsoft/DirectXShaderCompiler/releases). Put the matching `dxcompiler.dll` beside your executable or on `PATH`. Set `WGPU_BACKEND=dx12` and `WGPU_DX12_COMPILER=dxc` before launch to require both. Fixed-shape models can still use the older FXC compiler.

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

**Use one model file and change the batch between runs.** Each input must start with the batch dimension and each sample must be independent. Check the results against single runs.

```rust
let mut session = steelix::Session::builder()
    .with_batch_size(4)
    .commit_from_file("yolo11n-seg.onnx")?;
session.set_batch_size(8)?;
```

`set_batch_size` takes `&mut self`. Finish using borrowed outputs first and copy any results you need to keep. Repeating the current size does nothing.

Steelix builds a new execution plan and reuses compatible weights. It keeps the graph and any values it may need to repack in RAM. A GPU plan that needs expanded weights can keep both layouts in video memory. Old and new work buffers can briefly coexist. If the switch fails, the old session still works.

Later runs use the prepared plan with no extra resize checks. Graphs whose intermediate sizes depend on input values cannot change batch size.

| Goal | How |
| --- | --- |
| Load from memory | Call `Session::from_memory(&bytes)?`. You can drop the bytes immediately. |
| Resize in browser WebGPU | Call `session.set_batch_size(8).await?`. |
| Short final batch | `session.into_padded_batches()?` repeats the last sample and drops padded results. One FP32 input. |
| Parallelism | `session.execution_batch_size()` counts samples processed together, sometimes fewer than requested. |
| Set dimensions | `.with_input_shape([4, 3, 512, 512])`. The first dimension must match `with_batch_size` when set. |
| Compare batching | [BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) |

## ONNX operators

These limits apply to fixed-shape graphs. See [CUDA precision](#cuda) and [data-dependent shapes](#data-dependent-shapes).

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
| [External fixed-shape backend](../src/backend.rs) | Implement `Backend::compile` and return an `Executable`. Allocate once. Fill supplied outputs in `run`. |
| [Optional hooks](../src/gpu/opening.rs) | `prepare` overlaps device setup with import. `compile_owned` takes ownership of weights. |

### Add a built-in backend

Native backends share [session setup](../src/session.rs). For another graphics API within WGPU, start with [`ShaderPath::select`](../src/dynamic/gpu.rs) and run the WGPU tests on that API.

1. Gate the module and its dependencies by feature and platform. Implement [`Backend`](../src/backend.rs) on the device and on any replacement returned by `prepare`. Both need `dynamic_device`.
2. For caller-built plans, use [`Plan::direct_io`](../src/backend/direct.rs), check lookup indices and wrap the executable with `io.wrap`. Reuse buffers and report the device in `device_name`.
3. Give a new engine a `DynamicDevice` variant and handle it in [`dynamic::compile`](../src/dynamic/mod.rs). Keep intermediate results on the device.
4. Register [fixed](../tests/inference.rs) and [dynamic](../tests/inference/dynamic.rs) tests for the variant. Check the actual device and run both suites in [CI](../.github/workflows/ci.yml). Use `cargo check --all-targets --all-features` to catch omissions without opening a device.

<details>
<summary>CUDA memory use and precision</summary>

- **Loading weights.** For ONNX files of at least 384 MiB, Steelix can upload eligible weights while reading the file. The queue holds up to eight matrices of up to 16 MiB each. Larger unpacked matrices can travel in 4 MiB blocks, with up to 192 MiB queued while the driver starts. Steelix can reread the file if the importer needs the weights on CPU.
- **Convolutions.** Some 3×3 filters use the Winograd transform to reduce multiplication. It changes rounding order and can use up to 140 MiB of extra video memory per plan.
- **Repeated rows.** CUDA checks the current input bits before reusing a result. Heavily padded text can run faster than full passages.
- **Images and masks.** CUDA can group up to four images for some single-image models, targeting 128 MiB per intermediate tensor. The session can use more memory overall. Check [the actual group size](#batches).
- **Output transfers.** For 32-bit float outputs totaling 256 KiB to 64 MiB, CUDA can copy directly to reusable system RAM locked in place for GPU transfers. The 64 MiB cap covers both buffers during growth. If allocation fails, Steelix uses ordinary RAM.

</details>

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

The [`steelix check` command](cli.md#will-it-load) checks whether a model loads on CPU. Use the native [steelix-bench executable](https://github.com/boquila/steelix/tree/steelix-bench) for new measurements. Preview a Hub model and backend from the extracted folder.

```sh
./steelix-bench --study hub --models yolo11n-seg --backend steelix-cpu --plan
```

Remove `--plan` for a missing measurement. The executable downloads the verified graph, generates repeatable inputs and checks outputs against ONNX Runtime CPU. Keep the report and cache together to resume with the same command. To use the graph in the Rust example, copy the file named by its `sha256` in the [manifest](../tools/study.json) from the benchmark cache to `yolo11n-seg.onnx`.

| Goal | Command or option |
| --- | --- |
| Multiple batch sizes | Add `--batches 1 4 8`. |
| Steelix on GPU | Replace `steelix-cpu` with `steelix-vulkan`, `steelix-metal` or `steelix-cuda` on a supported device. |
| Local ONNX file and photo | Use `--onnx yolo11n-seg.onnx --shape 1 3 640 640 --input photo.bin` in place of `--study hub --models yolo11n-seg`. Supply raw little-endian 32-bit floats in the plane order above. |

## Development checks

Run these commands from the repository root. Only developers changing the [CUDA kernels](../tools/cuda/README.md#rebuild-after-editing-the-rust-kernels) need the separate kernel compiler.

| Goal | Command |
| --- | --- |
| Runtime tests | `cargo test --locked --release` |
| WGPU hardware tests | `cargo test --locked --release -- --ignored --test-threads=1` |
| CUDA inference tests | `cargo test --locked --release --features cuda --test inference on_cuda -- --ignored --test-threads=1` |
| [Redraw published plots](../tools/ultralytics/README.md#redraw-without-inference) | `uv run tools/plot_bench.py`. Add `--check` to verify saved plots without changing them. |
