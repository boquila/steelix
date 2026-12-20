# Steelix runtime guide

| Goal | How |
| --- | --- |
| Use the CPU | Default, up to 8 threads. AVX-512 when supported. |
| CPU placement on Windows | When multiple L3 caches are present and a pool fits, workers use separate cores on one cache. Set `STEELIX_NO_AFFINITY=1` to leave placement to Windows. |
| Use WGPU | Insert `.with_backend(steelix::gpu::Wgpu)` after `Session::builder()` |
| Check the backend | `session.device_name()` reports the CPU or graphics adapter and API. On Windows, Steelix tries discrete Vulkan first unless you set `WGPU_BACKEND`. |
| Build without WGPU | `--no-default-features` |
| Supply a YOLO11n-seg photo | 640 × 640 RGB, values from 0 to 1, all red pixels then green then blue |
| Run again | Reuse the same mutable session. Copy outputs you want to keep. |
| Get final detections | Your app filters duplicate boxes and builds masks from the raw outputs. |

## Model support

| Requirement | Supported |
| --- | --- |
| Model | Trusted ONNX, opset 11+, nodes in dependency order, weights inside the file |
| Input | One contiguous array of 32-bit floats, up to 8 dimensions |
| Image count and size | Fixed per session. Set symbolic dimensions with `.with_input_shape([1, 3, 640, 640])` |
| Limitations | No runtime shape changes, quantized models or full schema validation |

## Benchmark inputs

`B` is the batch size. Pass the shape and a contiguous slice to `TensorRef::from_slice`.

| Model | Input | Preparation | Output |
| --- | --- | --- | --- |
| YOLO26n-seg | `[B, 3, 640, 640]` | Red, green and blue planes scaled to 0–1 | Raw detections and mask prototypes for the [dense export](performance-comparison.md#reproduce) |
| DINOv3 ViT-S/16 | `[B, 3, 224, 224]` | Scale RGB to 0–1, subtract `[0.485, 0.456, 0.406]` and divide by `[0.229, 0.224, 0.225]` per channel | `image_embeds` describes each image with 384 values |
| Perch v2 | `[B, 160000]` | Five seconds of mono audio at 32 kHz per clip | Labels, audio embeddings and spectrogram |

## Batches

Choose how many samples to process together when you load the model. Reuse that session for inputs of the same size.

```rust
let session = steelix::Session::builder()
    .with_batch_size(4)
    .commit_from_file("yolo11n-seg.onnx")?;
```

| Need | How |
| --- | --- |
| Vary the batch size | Prepare a session per size. Each session owns its weights and buffers. |
| Check parallelism | `session.execution_batch_size()` reports samples per backend invocation. If a model fixes an internal shape at one sample, Steelix tries to batch the single-sample plan. Unsupported cases reuse its buffers one sample at a time. |
| Set other dimensions | Call `.with_input_shape([2, 3, 512, 512])` for HerdNet or `.with_input_shape([2, 1, 224, 469])` for AudioBirds. |
| Use a fixed batch-1 graph | Only enable batch specialization for independent samples with a leading batch dimension. Verify new exports against single-sample runs. |
| Read outputs | All results use FP32 storage, including BatDetect's class indices and flags. |
| Compare models | [36-model ONNX case study](hub.md) |

## ONNX operators

Support covers the forms used by the [tested ONNX graphs](hub-results.json). Other combinations of attributes and types may be unsupported.

| Operators | Limits |
| --- | --- |
| Conv, ConvTranspose | 2D with explicit padding and unit dilation. Grouped Conv. Non-overlapping ConvTranspose or depthwise 4 × 4 with stride 2 and padding 1. |
| AveragePool, MaxPool, GlobalAveragePool, BatchNormalization | 2D local pooling. Padded averages include padding. MaxPool returns values only. Constant channel parameters for batch normalization. |
| MatMul, Gemm | Matching batch dimensions or a shared right matrix. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| LayerNormalization, Softmax, Gelu, Erf, Relu, Sigmoid | Last-axis layer normalization. Exact-form GELU with approximate error function. |
| Add, Sub, Mul, Div, Max, Mod, Pow | Two operands with broadcasting. Integer indices must fit exactly in FP32. |
| Abs, Ceil, Clip, Cos, Exp, Floor, Log, Neg, Sin, Sqrt | Elementwise floating-point math with static clip limits. |
| Greater, GreaterOrEqual, Less, Equal, Not, Cast | Numeric comparisons. Cast to FP32, small integer indices or boolean values. |
| ReduceL2, ReduceMax, ReduceMean, ReduceSum, ArgMax | Consecutive reduction axes. ArgMax chooses the first maximum. |
| Gather, GatherElements, TopK | GatherElements requires matching non-indexed dimensions. TopK selects the largest values on the last axis. Indices must fit exactly in FP32 (maximum 2²⁴). |
| Concat, Split, Slice, Reshape, Flatten, Transpose, Squeeze, Unsqueeze, Expand, Tile | Static sizes, axes and slice bounds. |
| Pad, Resize | Zero or reflect padding. Integer asymmetric nearest-floor upsampling or 2D half-pixel linear interpolation with explicit sizes. |
| DFT, STFT | One-sided real forward transforms with power-of-two lengths from 2 to 1024. STFT requires a matching window. |
| Shape, Size, Range, Constant, ConstantOfShape, Identity | Resolved at load time when all inputs are known. FP32 and int64 tensor constants. |
| If, Where, ScatterND, SplitToSequence, SequenceAt | Static conditions, indices and updates for shape calculations. Explicit split lengths and constant sequence positions. |

## Backend development and memory reuse

| Stage | Responsibility |
| --- | --- |
| [Importer](../src/import.rs) | Resolve shapes, pack weights, fuse Conv/Sigmoid/Mul into Conv with SiLU and use channels-last storage for spatial operations |
| [Planner](../src/backend.rs) | Reuse buffers after the last read. Keep graph outputs alive through readback. |
| [CPU](../src/cpu) | Reuse the session's Rayon thread pool and tensor buffers. AVX-512 kernels reuse packed weights. Eligible 3 × 3 filters share a Winograd scratch buffer across layers. |
| [WGPU](../src/gpu) | Reuse pipelines, bind groups, tensor and transfer buffers. The portable path records a compute pass per call. Fused attention avoids storing a full table of token scores. |
| [WGPU (Vulkan HAL)](../src/gpu/replay.rs) | Replay a pre-recorded command buffer on compatible Windows and Linux devices. Imported plans share one device allocation and reuse mapped transfer buffers. |
| [Classifier fusion](../src/import/fold.rs) | Combine matrix multiplication and maximum selection when only the highest score is needed. Each clip keeps its own scores. |
| New device | Implement `backend::Backend::compile` and return a `backend::Executable`. Allocate once per slot and fill the provided outputs in `run`. Override `compile_owned` to take ownership of the weights. |

Slot sizes are capacities in floats. Step lengths describe the current output. Copy steps may fill different ranges of one destination.

## Verify a model

For the README example, run `python tools/study.py --only yolo11n-seg --no-media` in the repository. Copy `target/study/models/yolo11n-seg.onnx` into your project directory.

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
| Refresh the full comparison | [Prepare the three models](performance-comparison.md#reproduce) and run `python tools/benchmark_performance.py` |
