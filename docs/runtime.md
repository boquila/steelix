# Steelix runtime guide

| Goal | How |
| --- | --- |
| Use the CPU | Default, up to 8 threads. AVX-512 when supported. |
| Use WGPU | Insert `.with_backend(steelix::gpu::Wgpu)` after `Session::builder()` |
| Build without GPU support | `--no-default-features` |
| Load from BoquilaHub | Extract ONNX bytes and call `.commit_from_memory(&bytes)` |
| Supply a photo | 640 × 640 RGB, values from 0 to 1, all red pixels then green then blue |
| Run again | Reuse the same mutable session. Copy outputs you want to keep. |
| Get final detections | Your app filters duplicate boxes and builds masks from the raw outputs. |

## Model support

| Requirement | Supported |
| --- | --- |
| Model | Trusted ONNX, opset 13+, nodes in dependency order, weights inside the file |
| Input | One contiguous array of 32-bit floats, up to 8 dimensions |
| Image count and size | Fixed per session. Set symbolic dimensions with `.with_input_shape([1, 3, 640, 640])` |
| Limitations | No runtime shape changes, empty tensors, quantized models or full schema validation |

## 23 supported ONNX operators

| Operators | Limits |
| --- | --- |
| Conv, ConvTranspose, MaxPool | 2D with explicit padding and unit dilation. Grouped Conv. ConvTranspose requires stride equal to kernel and no padding or groups. MaxPool returns values only. |
| BatchNormalization, GlobalAveragePool | Inference with constant channel parameters for 2D batch normalization. Spatial mean for pooling. |
| Add, Sub, Mul, Div, Relu, Sigmoid, Softmax | Binary broadcasting, single-axis softmax, constant integer arithmetic for shapes |
| MatMul, Gemm | Matching MatMul batch dimensions, rank ≥ 2. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| Concat, Split, Slice, Reshape, Flatten, Transpose | Static shapes and indices, split by output count or explicit lengths, single-axis unit-step slices |
| Resize, Constant, Identity | Asymmetric nearest floor integer upsampling. FP32 and int64 tensor constants. |

## Backend development and memory reuse

| Stage | Responsibility |
| --- | --- |
| [Importer](../src/import.rs) | Resolve shapes, pack weights, fuse Conv/Sigmoid/Mul into Conv with SiLU and use channels-last storage for spatial operations |
| [Planner](../src/backend.rs) | Reuse buffers after the last read. Keep graph outputs alive through readback. |
| [CPU](../src/cpu) | Reuse the session's Rayon thread pool and tensor buffers |
| [WGPU](../src/gpu) | Reuse pipelines, bind groups, tensor and transfer buffers. Record one compute pass per call. |
| New device | Implement `backend::Backend::compile` and return a `backend::Executable`. Allocate once per slot and fill the provided outputs in `run`. |

Slot sizes are capacities in floats. Step lengths describe the current output. Copy steps may fill different ranges of one destination.

## Verify a model

Install NumPy, ONNX Runtime and Pillow for the comparison script. Supply a local ONNX or BoquilaHub v1 `.bq` file.

```sh
cargo test --release
cargo build --release --example bench
python tools/compare.py yolo11n-seg.onnx --image photo.jpg
```

| Check | Command or option |
| --- | --- |
| Include GPU tests | `cargo test --release -- --include-ignored` |
| Compare CPU only | `--backend cpu` |
| Use seeded random pixels | Omit `--image` |
| Refresh the full comparison | `python tools/benchmark_performance.py --assets ../boquilahub/tests/assets` |
