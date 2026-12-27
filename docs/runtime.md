# Steelix runtime guide

| Backend | Load a model |
| --- | --- |
| CPU | `Session::from_file(path)?`. For embedded weights, also `Session::from_memory(bytes)?`. Up to 8 threads, AVX-512 when available. |
| WGPU | `Session::builder().with_backend(steelix::gpu::Wgpu).commit_from_file(path)?` |

Check `session.device_name()` for the device and graphics API. Build CPU-only with `--no-default-features`.

Windows prefers discrete Vulkan unless you set `WGPU_BACKEND`. CPU workers prefer distinct cores sharing one L3 cache. Larger pools can span caches with equal core counts. Set `STEELIX_NO_AFFINITY=1` for Windows scheduling.

## Run a model

Use row-major order matching `session.inputs()[0].shape()`, including the batch.

| Input | Rust |
| --- | --- |
| Flat `f32` | `let out = session.infer(&pixels)?;` checks length only |
| Named, shaped or multiple | `let out = session.run(inputs!["images" => input])?;` with one `TensorRef` per input |
| Move a vector without copying | `let mut x = steelix::Tensor::from_array(([1, 3, 640, 640], pixels))?;` |
| Reuse | Update `x.as_mut_slice()`. Pass `inputs![&x]` alone or `x.view()?` alongside other inputs. |

Each run overwrites buffers. Rust prevents another run while results are borrowed. Copy results you need later. Concurrent workers need separate sessions and memory.

### Discover inputs and outputs at runtime

Choose a slice by input type. `TensorRef` borrows the values.

```rust
use steelix::{TensorRef, inputs, value::ElementType};

let mut feeds = Vec::with_capacity(session.inputs().len());
for input in session.inputs() {
    let (name, shape) = (input.name(), input.shape());
    let data = match input.element_type() {
        ElementType::Float32 => TensorRef::from_slice(shape, floats(name)?)?,
        ElementType::Int32 => TensorRef::from_i32_slice(shape, ints(name)?)?,
        ElementType::Int64 => TensorRef::from_i64_slice(shape, longs(name)?)?,
        ElementType::Bool => TensorRef::from_bool_slice(shape, flags(name)?)?,
        _ => return Err(unsupported(name)),
    };
    feeds.push(inputs![data]);
}
for (name, tensor) in session.run(feeds.as_slice())? {
    println!("{name} {:?}", tensor.shape());
}
```

## Browser

Wasm CPU and WebGPU support desktop input and output types, named inputs, external weights and fixed input shapes. Check browser memory and WebGPU buffer limits.

Run `rustup target add wasm32-unknown-unknown` then `cargo build --lib --target wasm32-unknown-unknown`.

| Backend | Embedded weights | Run |
| --- | --- | --- |
| Single-threaded Wasm CPU | `Session::from_memory(bytes)?` | `session.run(feeds)?` |
| WebGPU | `steelix::gpu::WebGpuSession::from_memory(bytes).await?` | `session.run(feeds).await?` |

For one flat FP32 input, use `infer`. Fetch external weights under their ONNX relative paths.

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

Use trusted ONNX graphs with nodes in dependency order. Steelix skips full schema validation.

| Feature | Limits |
| --- | --- |
| Opset | 11+. Opsets 7–10 support common image and matrix operations with original attributes. Slice requires one axis and unit steps. Unsupported signatures fail on import. |
| Weights | Embedded, or external FP32, INT32, INT64, byte and Boolean files relative to the graph. Use `commit_from_file` for external files. |
| Inputs | Contiguous FP32, INT32, INT64 or Boolean tensors. Up to 8 dimensions, fixed per session. Use `with_input_shapes` for named sizes. |
| Outputs | FP32, UINT8, INT32, INT64 and Boolean |
| Fixed-shape graphs | IDs and intermediate integers must fit exactly in FP32. Integer outputs must lie strictly between −2²⁴ and 2²⁴. |

### Data-dependent shapes

`Unique`, `NonZero`, `ScatterElements`, bounded `Loop` and time-major `LSTM` use the dynamic executor. Use opset 13+, embedded weights and FP32 or INT64 tensors. Omit `with_batch_size`. Read actual shapes after inference.

Select CPU or native WGPU. WGPU keeps intermediates on the GPU and requires 64-bit integer and floating-point shaders plus immediate data. Unsupported operations return an error. Browser WebGPU requires fixed intermediate shapes.

## Inspect a model

`Session::inspect_from_file(path)?` and `Session::inspect_from_memory(bytes)?` read names, types, declared dimensions and metadata. Inspection skips operators and external weights, so it cannot confirm execution. File reads use bounded blocks.

| Goal | API |
| --- | --- |
| Exporter settings | `session.metadata()?.custom("task")` or `Session::inspect_from_file(path)?.metadata` |
| Compiled output | `session.outputs()[0].element_type()` and `.shape()` |
| Model order | `outputs.keys()`, `outputs.iter()` or `for (name, tensor) in &outputs` |
| Exactly two outputs | `let [boxes, masks] = outputs.as_array()?;` |
| Name | `outputs.get("output0")` searches without allocating. `outputs["output0"]` panics if absent. |
| Unknown type | Match `tensor.data()` against `TensorData::Float32(values)`, `Int64`, `Int32`, `UInt8`, `Bool` and `_`. Values are borrowed slices. |
| Typed output | `let (shape, scores) = outputs[0].try_extract_tensor::<f32>()?;` or `outputs["name"].try_extract_array::<i64>()?`. `try_extract_tensor::<T>()` preserves the ONNX type. `as_slice()` exposes FP32 values. |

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

Named inputs accept any order. Positional inputs follow `session.inputs()`. [Match the input type](#discover-inputs-and-outputs-at-runtime).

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

For a single direct Gather, CPU selects rows before GPU transfer. Windows maps the external table read-only.

## Batches

Use independent samples with a leading batch dimension. Verify new exports against single-sample runs. Each size needs its own session, weights and buffers.

```rust
let session = steelix::Session::builder()
    .with_batch_size(4)
    .commit_from_file("yolo11n-seg.onnx")?;
```

| Goal | How |
| --- | --- |
| Short final batch | For one FP32 input, call `session.into_padded_batches()?` once. Steelix repeats the last sample and omits padded results. |
| Check parallelism | `session.execution_batch_size()` reports how many samples run together. Large image batches can reuse buffers in smaller groups. |
| Set dimensions | HerdNet `.with_input_shape([2, 3, 512, 512])` or AudioBirds `.with_input_shape([2, 1, 224, 469])` |
| Compare batching | [BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) |

## ONNX operators

These limits apply to fixed-shape graphs. See also [data-dependent shapes](#data-dependent-shapes).

| Operators | Limits |
| --- | --- |
| Conv, ConvTranspose | 1D or 2D. Grouped and dilated Conv with explicit, VALID or SAME padding. ConvTranspose requires non-overlap or depthwise 4×4, stride 2, padding 1. |
| AveragePool, MaxPool, GlobalAveragePool, GlobalMaxPool, BatchNormalization | 1D and 2D local pooling. Averages include padding. MaxPool supports ceiling mode and returns values only. BatchNormalization requires matrices or images and constant channel parameters. |
| MatMul, Gemm | Matching batches or shared right matrix. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| LayerNormalization, Softmax, Gelu, Erf, Relu, PRelu, Sigmoid, HardSigmoid, HardSwish | Last-axis normalization. GELU via error function or tanh approximation. |
| SimplifiedLayerNormalization, SkipSimplifiedLayerNormalization, CumSum | Last-axis RMS normalization with FP32 scale. Forward inclusive sums on a constant axis. |
| RotaryEmbedding, MultiHeadAttention, GroupQueryAttention | `com.microsoft` v1. Split-half rotation, dense self-attention or causal grouped attention with cached keys and values. |
| QuantizeLinear, DequantizeLinear, DynamicQuantizeLinear, MatMulInteger | Byte quantization and integer matrix products |
| MatMulNBits | `com.microsoft` v1. Packed 2-, 4- or 8-bit weights |
| Add, Sub, Mul, Div, Max, Mod, Pow | Two broadcastable operands |
| Abs, Ceil, Clip, Cos, Exp, Floor, Log, Neg, Reciprocal, Sin, Sqrt, Tanh | Elementwise floating-point math. Static clip limits. |
| Greater, GreaterOrEqual, Less, Equal, And, Xor, Not, Where, Cast | Broadcast comparisons and selection. Cast to FP32, small integer indices, UINT8 or Boolean. Widen UINT8 before arithmetic. |
| ReduceL2, ReduceMax, ReduceMean, ReduceSum, ArgMax | Consecutive axes. ArgMax chooses the first maximum. |
| Gather, GatherElements, TopK | Exact FP32 indices up to 2²⁴. GatherElements requires matching non-indexed dimensions. TopK selects largest values on the last axis. |
| Concat, Split, Slice, Reshape, Flatten, Transpose, Squeeze, Unsqueeze, Expand, Tile, DepthToSpace | Static sizes, axes and slice bounds |
| Pad, Resize | Zero or reflect padding in dimension order, no axes input. Integer asymmetric nearest-floor upsampling or bilinear interpolation with half-pixel or aligned-corner coordinates. Sizes or scales must yield whole dimensions. |
| GridSample | 2D bilinear, zero padding, either corner alignment |
| DFT, STFT | One-sided real forward transforms, power-of-two lengths 2–1024. STFT requires a matching window. |
| Shape, Size, Range, Constant, ConstantOfShape, Identity | Resolved during loading for known inputs. FP32, INT32, INT64, byte and Boolean constants. |
| If, ScatterND, SplitToSequence, SequenceAt | `If` accepts a constant, a Boolean input or scalar input equality. Static ScatterND assignments. Explicit split lengths and constant sequence positions. |

## Backend development and memory reuse

Slot sizes are capacities in floats. Step lengths specify output size. Copies can target different ranges in one slot.

| Component | Behavior |
| --- | --- |
| [Importer](../src/import.rs) | Resolves shapes, packs weights, uses channels-last spatial storage and fuses Conv/Sigmoid/Mul into Conv with SiLU. |
| [Memory planner](../src/arena.rs) | CPU and Vulkan HAL reuse ranges after the last read. Other backends reuse whole slots. Outputs stay live through readback. |
| [Caller-built plans](../src/backend/direct.rs) | CPU and WGPU validate slot capacities, input counts and operand shapes during compilation. Supply valid runtime indices and exact buffer sizes. |
| [CPU](../src/cpu) | Reuses Rayon workers, tensors and AVX-512 packed weights. Eligible 3×3 filters share Winograd scratch storage. |
| [WGPU](../src/gpu) | Reuses pipelines, bind groups and buffers. Portable WGPU records one pass per call. Fused attention avoids the full score matrix. |
| [Vulkan upload](../src/gpu/replay/weights.rs) | Reuses CPU filter storage. Large uploads overlap CPU preparation and GPU copies across two pages (8 MiB total), freed before inference. |
| [Vulkan HAL](../src/gpu/replay.rs) | Compatible Windows and Linux devices replay commands, grouping independent dispatches and reusing storage. Oversized buffers trigger a smaller layout, then portable WGPU. |
| [Classifier fusion](../src/import/fold.rs) | Combines matrix multiplication and maximum selection per clip when only the highest score matters. |
| [New device](../src/backend.rs) | Implement `backend::Backend::compile` returning `backend::Executable`. Allocate once. Fill supplied outputs in `run`. |
| [Optional hooks](../src/gpu/opening.rs) | `prepare` overlaps device setup with import. `compile_owned` takes ownership of weights. |

## Verify a model

Run `python tools/study.py --only yolo11n-seg --no-media`. Copy `target/study/models/yolo11n-seg.onnx` into your project. Check both shapes with a blank image.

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

For unnamed input, replace the `input` and `outputs` lines with `let outputs = session.infer(&pixels)?;`.

For photos, supply 640×640 red, green and blue planes scaled to 0–1. Your app filters duplicate boxes and builds masks. Photo comparison requires NumPy, ONNX Runtime and Pillow.

```sh
cargo test --release
cargo build --release --example bench
python tools/compare.py yolo11n-seg.onnx --image photo.jpg
```

| Check | Command or option |
| --- | --- |
| WGPU tests | `cargo test --release -- --include-ignored` |
| CPU comparison | `--backend cpu` |
| Seeded pixels | Omit `--image` |
| [Quick check](../tools/ultralytics/README.md#try-one-change) | `python tools/quick.py yolo11n-seg --study hub` reuses the download, times both backends and checks against ONNX Runtime CPU. |
| One build | Add `--batches 1 4 8`, optionally `--backend cpu` or `--backend wgpu`. |
| README plot | [Prepare models](performance-comparison.md#reproduce). Run the [Windows comparison](../tools/ultralytics/README.md#match-the-graphics-api) with `--windows-control`. |
