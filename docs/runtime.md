# Steelix runtime guide

| Goal | How |
| --- | --- |
| Use the CPU | `Session::from_file(path)?` uses up to 8 threads and AVX-512 when supported. |
| Load embedded model bytes | `Session::from_memory(bytes)?` on CPU. Use a file path for models with external weights. |
| CPU placement on Windows | With multiple L3 caches, Steelix prefers separate cores sharing one cache. Larger pools can span caches with equal core counts. Set `STEELIX_NO_AFFINITY=1` to leave placement to Windows. |
| Use WGPU | `Session::builder().with_backend(steelix::gpu::Wgpu).commit_from_file(path)?` |
| Read an exporter setting | `session.metadata()?.custom("task")` returns the saved string when present. Use `Session::inspect_from_file(path)?.metadata` before loading. |
| Check the backend | `session.device_name()` reports the CPU or graphics adapter and API. On Windows, Steelix tries discrete Vulkan first unless you set `WGPU_BACKEND`. |
| Build without WGPU | `--no-default-features` |
| Supply a YOLO11n-seg photo | 640 × 640 RGB, values from 0 to 1, all red pixels then green then blue |
| Take ownership of an FP32 vector | `let x = steelix::Tensor::from_array(([1, 3, 640, 640], pixels))?;` moves the values without copying. |
| Reuse an owned input | Update `x.as_mut_slice()` on a mutable tensor and pass `inputs![&x]`. For multiple inputs, use `x.view()?` in the input list. |
| Get final detections | Your app filters duplicate boxes and builds masks from the raw outputs. |

## Run a model

| What you have | Rust |
| --- | --- |
| One contiguous `f32` input | `let out = session.infer(&pixels)?;` checks the value count |
| Names, explicit dimensions or multiple inputs | `let out = session.run(inputs!["images" => input])?;` with a `TensorRef` for each input |
| Any output count | `for (name, tensor) in out` visits results in model order. Use `&out` to keep the results available after the loop. |
| An unknown output type | Match `tensor.data()` on `TensorData::Float32(values)`, `Int64`, `Int32`, `UInt8` or `Bool`. Each holds a borrowed slice. Include `_` for future types. |
| Two outputs in a known order | `let [boxes, masks] = out.as_array()?;` checks the exact count and follows `session.outputs()` order |
| A known output name | `out.get("output0")` scans names without allocating. `out["output0"]` panics if absent. |

Lay out values in the row-major order of `session.inputs()[0].shape()`, including the batch. A flat slice cannot detect swapped axes.

**Why `mut`?** Each run overwrites the session's working memory and output buffers. Rust prevents another run while you still use those results, without a lock or a copy. Copy only the values you need to keep. For concurrent runs, use one session per worker and budget for each session’s memory.

### Discover inputs and outputs at runtime

Build a list in model order. Here `integers(name)` and `floats(name)` look up your app's input slices by name.

```rust
use steelix::{TensorRef, inputs};

let mut feeds = Vec::with_capacity(session.inputs().len());
for input in session.inputs() {
    let data = if input.is_i64() {
        TensorRef::from_i64_slice(input.shape(), integers(input.name())?)?
    } else {
        TensorRef::from_slice(input.shape(), floats(input.name())?)?
    };
    feeds.push(inputs![data]);
}
for (name, tensor) in session.run(feeds.as_slice())? {
    println!("{name} {:?}", tensor.shape());
}
```

`TensorRef` copies the dimensions and borrows your data. Positional inputs keep the list independent of the session, so you can reuse it while those slices stay valid.

## Browser

Wasm CPU and browser WebGPU accept the same ONNX input and output types as desktop Steelix. Both support named inputs, external weights and fixed shapes selected at load time. The model and its working buffers must fit in browser memory. WebGPU also requires an adapter with enough space for each GPU buffer.

Build with `rustup target add wasm32-unknown-unknown` and `cargo build --lib --target wasm32-unknown-unknown`. Add `--no-default-features` for CPU only.

| Backend | Load an ONNX graph with embedded weights | Run named or positional inputs |
| --- | --- | --- |
| Single-threaded Wasm CPU | `Session::from_memory(bytes)?` | `session.run(feeds)?` |
| Browser WebGPU | `steelix::gpu::WebGpuSession::from_memory(bytes).await?` | `session.run(feeds).await?` |

Use `infer` for one flat FP32 input. For external weights, fetch the files in the application and pass their bytes under the relative names stored in the ONNX graph. For example, the [lookup test](../tests/inference.rs) uses a table of weights and two named inputs.

```rust
let files = [("table.bin", weights.as_slice())];
let mut session = Session::builder()
    .with_input_shapes([("ids", vec![2]), ("x", vec![2, 2])])
    .commit_webgpu_from_memory_with_weights(&graph, &files).await?;
```

On Wasm CPU, use `commit_from_memory_with_weights(&graph, &files)?`. For embedded weights with custom shapes or batch size, use `commit_from_memory` or `commit_webgpu_from_memory` on the same builder.

For browsers with SIMD128, set `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128"` before building. This lets the CPU process four floats per instruction and enables specialized matrix multiplication, dense convolution and depthwise convolution kernels. Leave it unset for a portable scalar build. The browser must support the instructions in the selected build.

CI runs the [same test models](../tests/inference.rs) in Chromium on Wasm CPU and WebGPU with SwiftShader, a software GPU adapter.

## Model support

| Requirement | Supported |
| --- | --- |
| Model | Trusted ONNX, opset 11+ or a limited subset of 7–10, nodes in dependency order, embedded weights or external FP32, INT64 and Boolean files relative to the graph |
| Opsets 7–10 | Common image and matrix operations with the original attribute rules. Slice accepts one axis and unit steps. Unsupported signatures fail during import. |
| Input | Contiguous FP32 arrays or INT64 IDs and masks, up to 8 dimensions each |
| Output | FP32, UINT8, INT32, INT64 and Boolean. Use `outputs["name"].try_extract_array::<i64>()?` for class IDs. |
| Image count and size | Fixed per session. Set symbolic dimensions with `.with_input_shape([1, 3, 640, 640])` |
| Fixed-shape graphs | IDs and intermediate integers must fit exactly in FP32. Integer outputs must lie strictly between -2^24 and 2^24. |
| Limitations | Input shapes are fixed per session. Quantized models and full schema validation are unsupported. |

### When the output size depends on the input values

Two inputs of the same size can contain different numbers of distinct values. For graphs with `Unique`, `NonZero` or `ScatterElements`, Steelix evaluates the supported operators with runtime shapes and exact INT64 indices. Use the actual result's `tensor.shape()` and `tensor.data()`. In `session.outputs()`, zero marks an unresolved or empty dimension.

This path accepts embedded weights, ONNX opset 13 or later, one concrete FP32 input and FP32 or INT64 outputs. Pass the whole input with `with_input_shape` and omit `with_batch_size`. An unsupported operation can fail during inference. The [point cloud study](hub-point-clouds.md) shows why the leading dimension sometimes describes a single sample.

CPU runs the full graph. Native WGPU can offload dense projections and attention to the graphics adapter while CPU handles indexing and control flow. Browser WebGPU currently requires fixed intermediate shapes.

## Inspect a model

| Goal | API |
| --- | --- |
| Read names, types and declared dimensions before choosing a batch | `Session::inspect_from_file(path)?` or `Session::inspect_from_memory(bytes)?` |
| Check a compiled output | `session.outputs()[0].element_type()` and `.shape()` |
| Borrow a typed slice and its shape | `let (shape, scores) = outputs[0].try_extract_tensor::<f32>()?;` |
| List results in graph order | `outputs.keys()` or `outputs.iter()` |

Inspection skips operators and external weights. It cannot confirm that a model will run. The file API reads the graph in bounded blocks.

## Benchmark inputs

`B` is the batch size. Pass the shape and a contiguous slice to `TensorRef::from_slice`.

| Model | Input | Preparation | Output |
| --- | --- | --- | --- |
| YOLO26n-seg | `[B, 3, 640, 640]` | Red, green and blue planes scaled to 0–1 | Raw detections and mask prototypes for the [dense export](performance-comparison.md#reproduce) |
| SpeciesNet v4.0.0a | `[B, 480, 480, 3]` | RGB values scaled to 0–1, with the three colors together for each pixel | `Identity:0` contains 2,498 class scores per image |
| DINOv3 ViT-S/16 | `[B, 3, 224, 224]` | Scale RGB to 0–1, subtract `[0.485, 0.456, 0.406]` and divide by `[0.229, 0.224, 0.225]` per channel | `image_embeds` describes each image with 384 values |
| Perch v2 | `[B, 160000]` | Five seconds of mono audio at 32 kHz per clip | Labels, audio embeddings and spectrogram |
| EmbeddingGemma 300M | Two INT64 arrays `[B, 128]` | Token IDs and a mask with 1 for text and 0 for padding | 768 values per token and 768 per passage |

## Multiple inputs

Load [EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/tree/main/onnx) with `model.onnx_data` beside `model.onnx`. Tokenize before inference using the [same tokenizer and prefix](../tools/text_inputs.py) as the comparison.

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

| Detail | Behavior |
| --- | --- |
| Input order | Named inputs can be in any order. Positional inputs follow `session.inputs()`. |
| Weights | Use `commit_from_file` for external data. Keep those files unchanged until you drop the session. |
| Embedding lookup | With a single direct Gather, the CPU selects rows before transfer to WGPU. Windows maps the external table read-only. |

## Batches

Choose how many samples to process together when you load the model. Reuse that session for inputs of the same size.

```rust
let session = steelix::Session::builder()
    .with_batch_size(4)
    .commit_from_file("yolo11n-seg.onnx")?;
```

| Need | How |
| --- | --- |
| Finish a short batch | Call `session.into_padded_batches()?` once. The last call may have fewer samples. Steelix repeats the last sample and returns only the rows you sent. Use this for one FP32 input with independent samples. |
| Change the compiled size | Prepare a session per size. Each session owns its weights and buffers. |
| Check parallelism | `session.execution_batch_size()` reports samples per backend invocation. If a model fixes an internal shape at one sample, Steelix tries to batch the single-sample plan. Unsupported cases reuse its buffers one sample at a time. |
| Set other dimensions | Call `.with_input_shape([2, 3, 512, 512])` for HerdNet or `.with_input_shape([2, 1, 224, 469])` for AudioBirds. |
| Use a fixed batch-1 graph | Only enable batch specialization for independent samples with a leading batch dimension. Verify new exports against single-sample runs. |
| Read outputs | `try_extract_tensor::<T>()` preserves the declared ONNX type. `as_slice()` exposes the underlying FP32 values. |
| Compare batching | [BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) |

## ONNX operators

These operators cover the ONNX graphs in the [BoquilaHub](hub.md) and [Ultralytics](ultralytics.md) case studies. Other combinations of attributes and types may be unsupported.

| Operators | Limits |
| --- | --- |
| Conv, ConvTranspose | 2D with unit dilation. Grouped Conv with explicit, VALID or SAME padding. Non-overlapping ConvTranspose or depthwise 4 × 4 with stride 2 and padding 1. |
| AveragePool, MaxPool, GlobalAveragePool, GlobalMaxPool, BatchNormalization | 2D local pooling. Padded averages include padding. MaxPool returns values only and supports ceiling mode. Batch normalization accepts feature matrices or images with constant channel parameters. |
| MatMul, Gemm | Matching batch dimensions or a shared right matrix. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| LayerNormalization, Softmax, Gelu, Erf, Relu, Sigmoid, HardSigmoid, HardSwish | Last-axis layer normalization. GELU supports the error function and tanh approximation. |
| SimplifiedLayerNormalization, CumSum | Last-axis RMS normalization with FP32 scale. Forward inclusive sums with a constant axis. |
| RotaryEmbedding, MultiHeadAttention | `com.microsoft` v1. Full split-half rotation and self-attention with dense additive masks. No past or present key/value cache. |
| Add, Sub, Mul, Div, Max, Mod, Pow | Two operands with broadcasting. Integer indices must fit exactly in FP32. |
| Abs, Ceil, Clip, Cos, Exp, Floor, Log, Neg, Sin, Sqrt | Elementwise floating-point math with static clip limits. |
| Greater, GreaterOrEqual, Less, Equal, And, Xor, Not, Where, Cast | Elementwise comparisons and selection with broadcasting. Cast to FP32, small integer indices, UINT8 or Boolean. Return UINT8 labels directly or widen them with Cast before arithmetic. |
| ReduceL2, ReduceMax, ReduceMean, ReduceSum, ArgMax | Consecutive reduction axes. ArgMax chooses the first maximum. |
| Gather, GatherElements, TopK | GatherElements requires matching non-indexed dimensions. TopK selects the largest values on the last axis. Indices must fit exactly in FP32 (maximum 2²⁴). |
| Concat, Split, Slice, Reshape, Flatten, Transpose, Squeeze, Unsqueeze, Expand, Tile | Static sizes, axes and slice bounds. |
| Pad, Resize | Zero or reflect padding in dimension order. Omit the optional axes input. Integer asymmetric nearest-floor upsampling or bilinear interpolation with half-pixel or aligned-corner coordinates. Supply sizes or scales giving whole output dimensions. |
| GridSample | 2D bilinear with zero padding, either corner alignment. |
| DFT, STFT | One-sided real forward transforms with power-of-two lengths from 2 to 1024. STFT requires a matching window. |
| Shape, Size, Range, Constant, ConstantOfShape, Identity | Resolved at load time when all inputs are known. FP32, INT64 and Boolean tensor constants. |
| If, ScatterND, SplitToSequence, SequenceAt | Static conditions, indices and updates for shape calculations. ScatterND accepts assignment only. Explicit split lengths and constant sequence positions. |

## Backend development and memory reuse

| Stage | Responsibility |
| --- | --- |
| [Importer](../src/import.rs) | Resolve shapes, pack weights, fuse Conv/Sigmoid/Mul into Conv with SiLU and use channels-last storage for spatial operations |
| [Memory planner](../src/arena.rs) | CPU and WGPU (Vulkan HAL) reuse parts of a buffer after the last read. Other backends reuse whole slots. Graph outputs stay live through readback. |
| [Caller-built plans](../src/backend/direct.rs) | CPU and WGPU check slot sizes, input counts and operand shapes at compile time. Supply valid runtime indices and exact input and output buffers. |
| [CPU](../src/cpu) | Reuse the session's Rayon thread pool and tensor buffers. AVX-512 kernels reuse packed weights. Eligible 3 × 3 filters share a Winograd scratch buffer across layers. |
| [WGPU](../src/gpu) | Reuse pipelines, bind groups, tensor and transfer buffers. The portable path records a compute pass per call. Fused attention avoids storing a full table of token scores. |
| [WGPU/Vulkan weight upload](../src/gpu/replay/weights.rs) | During loading, the CPU reuses one buffer to transform filters. For large uploads it can fill one page while the GPU copies the other. The two pages use 8 MiB total and are released before inference. |
| [WGPU (Vulkan HAL)](../src/gpu/replay.rs) | Replay a pre-recorded command buffer on compatible Windows and Linux devices. Independent dispatches run together. Later groups reuse their storage. If one device buffer would exceed the limit, Steelix tries a smaller layout before falling back to portable WGPU. |
| [Classifier fusion](../src/import/fold.rs) | Combine matrix multiplication and maximum selection when only the highest score is needed. Each clip keeps its own scores. |
| [New device](../src/backend.rs) | Implement `backend::Backend::compile` and return a `backend::Executable`. Allocate buffers once and fill the provided outputs in `run`. |
| [Device startup](../src/gpu/opening.rs) | Use `prepare` to start device setup during model import. Override `compile_owned` to take ownership of the weights. Both hooks are optional. |

Slot sizes are capacities in floats. Step lengths describe the current output. Copy steps may fill different ranges of one destination.

## Verify a model

Run `python tools/study.py --only yolo11n-seg --no-media` in the repository. Copy `target/study/models/yolo11n-seg.onnx` into your project directory.

Run YOLO11n-seg on a blank 640 × 640 image and check both output shapes.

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

For the same results without naming the input, replace the `input` and `outputs` lines with `let outputs = session.infer(&pixels)?;`.

Install NumPy, ONNX Runtime and Pillow to compare a local model on a photo.

```sh
cargo test --release
cargo build --release --example bench
python tools/compare.py yolo11n-seg.onnx --image photo.jpg
```

| Check | Command or option |
| --- | --- |
| Include WGPU tests | `cargo test --release -- --include-ignored` |
| Compare CPU only | `--backend cpu` |
| Use seeded random pixels | Omit `--image` |
| Check one change | `python tools/quick.py yolo11n-seg --study hub` reuses the model downloaded above. It times both Steelix backends and checks outputs against ONNX Runtime CPU. |
| Check several sizes | Add `--batches 1 4 8` to build once and test all three sizes. |
| Focus on one backend | Add `--backend cpu` or `--backend wgpu`. [Choose another model or batch](../tools/ultralytics/README.md#try-one-change). |
| Publish the README plot | [Prepare the models](performance-comparison.md#reproduce) and run the [final Windows comparison](../tools/ultralytics/README.md#match-the-graphics-api) with `--windows-control`. |
