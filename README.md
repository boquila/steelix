<div align="center">

<img src="docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU or WGPU.

**[Quick start](#quick-start) · [Performance](docs/performance-comparison.md) · [23 operators](docs/runtime.md#23-supported-onnx-operators)**

</div>

[![YOLO11n-seg speed on CPU, Steelix WGPU (Vulkan) and ONNX Runtime WebGPU](docs/assets/inference-throughput.png)](docs/performance-comparison.md)

## Quick start

With Steelix checked out next to your Rust project, run these commands from your project.

```sh
cargo add --path ../steelix
cargo add ndarray@0.17
```

Try one blank image with a local YOLO11n-seg model.

```rust,no_run
use steelix::{Session, inputs, value::TensorRef};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder().commit_from_file("yolo11n-seg.onnx")?;
    let image = ndarray::Array4::zeros((1, 3, 640, 640));
    let input = TensorRef::from_array_view(image.view())?;
    let outputs = session.run(inputs!["images" => input])?;
    println!("Detections: {:?}", outputs["output0"].shape());
    println!("Mask prototypes: {:?}", outputs["output1"].shape());
    Ok(())
}
```

CPU is the default. For WGPU, add `.with_backend(steelix::gpu::Wgpu)` before loading the model.

[Runtime guide](docs/runtime.md) · [Run the benchmarks](docs/performance-comparison.md#reproduce)
