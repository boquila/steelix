<div align="center">

<img src="docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU or WGPU.

**[Quick start](#quick-start) · [ONNX explorer](docs/cli.md) · [Performance](docs/performance-comparison.md) · [BoquilaHub](docs/hub.md) · [Ultralytics](docs/ultralytics.md) · [Operators](docs/runtime.md#onnx-operators)**

</div>

[![YOLO26n-seg, SpeciesNet v4.0.0a, DINOv3, Perch v2 and EmbeddingGemma on CPU, Steelix WGPU/Vulkan and ONNX Runtime WebGPU on Vulkan and Direct3D 12](docs/assets/performance-overview.png)](docs/performance-comparison.md)

Five models measured on [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) · [**All 110 Ultralytics models in one plot**](docs/assets/ultralytics-all.svg?raw=1) · [Test setup and individual tasks](docs/ultralytics.md)

<details>
<summary>Ultralytics · 110 models on CPU and Vulkan · batches 1, 4 and 8</summary>

[![Steelix vs ONNX Runtime by task, with all three batch sizes](docs/assets/ultralytics-overview.png)](docs/ultralytics.md)

100 timed calls per setting on [Steelix `825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8) · [Startup costs](docs/ultralytics.md#all-metrics) · [Output differences](docs/ultralytics.md#output-checks)

</details>

## Quick start

```sh
cargo add steelix --git https://github.com/boquila/steelix
```

Run [YOLO11n-seg](docs/runtime.md#verify-a-model) on a blank 640 × 640 image.

```rust,no_run
use steelix::{Session, TensorRef, inputs};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder().commit_from_file("yolo11n-seg.onnx")?;
    let pixels = vec![0.0; 3 * 640 * 640];
    let input = TensorRef::from_slice([1, 3, 640, 640], &pixels)?;
    let outputs = session.run(inputs!["images" => input])?;

    println!("Detections: {:?}", outputs["output0"].shape());
    println!("Mask prototypes: {:?}", outputs["output1"].shape());
    Ok(())
}
```

CPU is the default. For WGPU, add `.with_backend(steelix::gpu::Wgpu)` before loading the model.

[Runtime guide](docs/runtime.md) · [Run the benchmarks](docs/performance-comparison.md#reproduce)
