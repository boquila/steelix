# Steelix Runtime

Steelix runs a static subset of ONNX in Rust on CPU or native WGPU. It reads ONNX directly with Prost. The runtime has no ONNX Runtime, Python or Burn dependency.

## Run YOLO11n-seg

Use `ndarray` 0.17. Supply one contiguous FP32 tensor in the layout expected by the model. For the tested export this is RGB in NCHW order scaled to [0, 1].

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

For GPU change the backend to `.with_backend(steelix::gpu::Wgpu)`. CPU is the default backend. Disable default Cargo features to omit WGPU. The default CPU worker count is capped at eight. AVX-512 convolution is selected at runtime on compatible x86-64 hosts. Other hosts use portable Rust kernels.

BoquilaHub can pass the extracted ONNX bytes to `.commit_from_memory(&bytes)`. The session API follows the Rust `ort` inference path, with a parameterless builder and explicit backend selection. There is no global environment or execution-provider configuration. Use `&mut Session` for inference. Outputs borrow session storage until the next run. Use `.as_slice()` for raw values or copy any results that must outlive the borrow. Preprocessing, NMS and mask reconstruction belong to the caller.

## Supported graphs

Use a trusted, topologically sorted model with one FP32 input, concrete nonempty tensors of rank at most eight, inline weights, and opset 13 or later. For symbolic input dimensions call `.with_input_shape([1, 3, 640, 640])` before loading. Each session specializes one shape. Shape arithmetic must be resolvable at load time. Dynamic graph execution, external data, quantization and general ONNX schema validation are outside this release.

| Operators | Supported subset |
| --- | --- |
| Conv, ConvTranspose, MaxPool | 2D, explicit padding, unit dilation. Grouped convolution. Transpose requires disjoint tiles with stride equal to kernel and no padding or groups. MaxPool returns values only. |
| BatchNormalization, GlobalAveragePool | Inference with constant channel parameters for 2D batch normalization. Spatial mean for pooling. |
| Add, Sub, Mul, Div, Relu, Sigmoid, Softmax | FP32, multidirectional binary broadcasting, single-axis softmax. Integer constant arithmetic for shape inputs. |
| MatMul, Gemm | Matching MatMul batch dimensions, rank at least two. Gemm supports transpose flags, unit alpha and beta, optional row bias. |
| Concat, Split, Slice, Reshape, Flatten, Transpose | Static shapes and indices, split by output count or explicit lengths, single-axis unit-step slices. |
| Resize, Constant, Identity | Asymmetric nearest floor integer upsampling. FP32 and int64 tensor constants. |

## Execution and memory

The importer resolves shapes, packs convolution weights, fuses single-use Conv/Sigmoid/Mul patterns into Conv with SiLU and keeps spatial activations in NHWC internally. Reshapes reuse storage when layout permits. The planner assigns physical slots by last use, retaining graph outputs through readback.

A new device implements `backend::Backend::compile` and returns a `backend::Executable`. Compile the prepared steps once, initialize the constant slots and allocate scratch storage from the assigned capacities. Each call to `run` receives input and preallocated output slices. Slot sizes are capacities in floats. Step lengths describe the current output. Copy steps may fill different ranges of the same destination.

The CPU uses a session-owned Rayon pool. WGPU reuses model buffers, upload and readback staging, pipelines and bind groups. Each inference records one compute pass and waits for output readback. WGPU still allocates command metadata. The benchmark counts Rust allocator calls across all threads, including scheduling and WGPU overhead. Driver allocations are outside this measurement.

## Reproduce the comparison

Build in release mode. Install NumPy and ONNX Runtime in a Python environment, plus Pillow for image inputs. The comparison accepts a raw ONNX file or a BoquilaHub v1 `.bq` file. No model or image is bundled.

```sh
cargo test --release
cargo test --release -- --include-ignored
cargo build --release --example bench
python tools/compare.py yolo11n-seg.onnx --runs 100
python tools/compare.py yolo11n-seg.onnx --image photo.jpg --runs 100
```

The second test command requires a WGPU adapter. Pass `--backend cpu` for a CPU-only comparison. The script uses a seeded random input or a resized RGB image, verifies output names and shapes, and checks every value against ORT CPU using `abs(error) <= 1e-4 + 1e-4 * abs(reference)`. It exits nonzero on mismatch. The timings exclude loading, preprocessing and file I/O. Both GPU timings include host input and output transfers.

For the WebGPU performance baseline, run the separate Rust ORT tool after the comparison. It uses the two-output 640-square YOLO11n-seg fixture in `target/compare` and requires an ORT build with WebGPU. CPU fallback is disabled.

```sh
cargo run --release --manifest-path tools/ort-bench/Cargo.toml --target-dir target/ort -- target/compare 100
```

One local Windows run on a Ryzen 9 9950X3D and RTX 5080, batch one, eight CPU threads, five warm-ups and 100 measured iterations with BoquilaHub's test image and opset 19 export gave these medians.

| Backend | Steelix | ORT |
| --- | ---: | ---: |
| CPU | 10.44 ms | 10.80 ms (Python 1.27.0) |
| WGPU / WebGPU | 3.73 ms | 5.86 ms (Rust ort 2.0.0-rc.15) |

Across those 100 runs the CPU benchmark recorded one Rust allocation totaling 1,520 bytes. The Vulkan WGPU path recorded 274 allocations and 21 reallocations per run, averaging 76,576 bytes per run.

Timings depend on drivers, thread placement, model export and machine load. The comparison is numerical within tolerance. FP32 reductions and fused operations can round differently.
