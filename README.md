<div align="center">

<img src="docs/logo.svg" alt="Steelix" width="38%">

Run ONNX and Boquila Hub models in Rust on CPU or WGPU.

**[Quick start](#quick-start) · [Performance](docs/performance-comparison.md) · [Hub models](docs/hub.md) · [Operators](docs/runtime.md#onnx-operators)**

</div>

[![YOLO26n-seg, DINOv3 and Perch v2 on CPU, Steelix WGPU (Vulkan HAL) and ONNX Runtime WebGPU](docs/assets/performance-overview.png)](docs/performance-comparison.md)

## Quick start

```sh
cargo add steelix --git https://github.com/boquila/steelix
```

Download [YOLO11n-seg](https://huggingface.co/boquila/yolov11/resolve/main/yolo11n-seg.bq) and run it on a blank image.

```rust,no_run
use steelix::{Session, TensorRef, inputs};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder().commit_from_file("yolo11n-seg.bq")?;
    let pixels = vec![0.0; 3 * 640 * 640];
    let input = TensorRef::from_slice([1, 3, 640, 640], &pixels)?;
    let outputs = session.run(inputs!["images" => input])?;

    println!("Detections: {:?}", outputs["output0"].shape());
    println!("Mask prototypes: {:?}", outputs["output1"].shape());
    Ok(())
}
```

Load `.onnx` files the same way. CPU is the default. For WGPU, add `.with_backend(steelix::gpu::Wgpu)` before loading the model.

[Runtime guide](docs/runtime.md) · [Run the benchmarks](docs/performance-comparison.md#reproduce)
