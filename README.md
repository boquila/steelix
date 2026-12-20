# Steelix Runtime

Run ONNX models in Rust on CPU or GPU. No Python or ONNX Runtime installation needed for inference.

## YOLO11n-seg speed

<!-- speed:start -->
AMD Ryzen 9 9950X3D 16-Core Processor · NVIDIA GeForce RTX 5080 · 640 × 640

| Images at once | Steelix backend | Images/s ↑ | ONNX Runtime backend | Images/s ↑ | Steelix change |
| ---: | --- | ---: | --- | ---: | ---: |
| 1 | CPU | **94.7** | CPU | 78.7 | +20.3% |
| 4 | CPU | **88.0** | CPU | 73.6 | +19.6% |
| 1 | WGPU (Vulkan) | **264.0** | WebGPU | 170.9 | +54.4% |
| 4 | WGPU (Vulkan) | **452.9** | WebGPU | 276.9 | +63.5% |

<!-- speed:end -->

[Latency, RAM, GPU memory, allocations and accuracy](docs/performance-comparison.md) · [Reproduce](docs/performance-comparison.md#reproduce)

## Run your first model

Add `steelix` and `ndarray` 0.17. This example runs one blank image.

```rust,no_run
use steelix::{inputs, session::Session, value::TensorRef};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder()
        .with_backend(steelix::cpu::Cpu { threads: 8 })
        .commit_from_file("yolo11n-seg.onnx")?;
    let image = ndarray::Array4::<f32>::zeros((1, 3, 640, 640));
    let input = TensorRef::from_array_view(image.view())?;
    let outputs = session.run(inputs!["images" => input])?;
    let boxes = outputs["output0"].try_extract_array::<f32>()?;
    let masks = outputs["output1"].try_extract_array::<f32>()?;
    assert_eq!(boxes.shape(), &[1, 116, 8400]);
    assert_eq!(masks.shape(), &[1, 32, 160, 160]);
    Ok(())
}
```

| Goal | How |
| --- | --- |
| Use the CPU | Default, up to 8 threads. AVX-512 when supported. |
| Use the GPU | Replace the backend line with `.with_backend(steelix::gpu::Wgpu)` |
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

<details>
<summary>23 supported ONNX operators and their limits</summary>

| Operators | Limits |
| --- | --- |
| Conv, ConvTranspose, MaxPool | 2D with explicit padding and unit dilation. Grouped Conv. ConvTranspose requires stride equal to kernel and no padding or groups. MaxPool returns values only. |
| BatchNormalization, GlobalAveragePool | Inference with constant channel parameters for 2D batch normalization. Spatial mean for pooling. |
| Add, Sub, Mul, Div, Relu, Sigmoid, Softmax | Binary broadcasting, single-axis softmax, constant integer arithmetic for shapes |
| MatMul, Gemm | Matching MatMul batch dimensions, rank ≥ 2. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| Concat, Split, Slice, Reshape, Flatten, Transpose | Static shapes and indices, split by output count or explicit lengths, single-axis unit-step slices |
| Resize, Constant, Identity | Asymmetric nearest floor integer upsampling. FP32 and int64 tensor constants. |

</details>

<details>
<summary>Backend development and memory reuse</summary>

| Stage | Responsibility |
| --- | --- |
| [Importer](src/import.rs) | Resolve shapes, pack weights, fuse Conv/Sigmoid/Mul into Conv with SiLU and use channels-last storage for spatial operations |
| [Planner](src/backend.rs) | Reuse buffers after the last read. Keep graph outputs alive through readback. |
| [CPU](src/cpu) | Reuse the session's Rayon thread pool and tensor buffers |
| [WGPU](src/gpu) | Reuse pipelines, bind groups, tensor and transfer buffers. Record one compute pass per call. |
| New device | Implement `backend::Backend::compile` and return a `backend::Executable`. Allocate once per slot and fill the provided outputs in `run`. |

Slot sizes are capacities in floats. Step lengths describe the current output. Copy steps may fill different ranges of one destination.

</details>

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
