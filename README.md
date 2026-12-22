<div align="center">

<img src="docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU or WGPU. [Inspect ONNX files from the terminal](docs/cli.md).

**[Quick start](#quick-start) · [CLI downloads](docs/releases.md) · [Performance](docs/performance-comparison.md) · [BoquilaHub](docs/hub.md) · [Ultralytics](docs/ultralytics.md) · [Operators](docs/runtime.md#onnx-operators)**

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

Run [YOLO11n-seg](docs/runtime.md#verify-a-model) on a blank 640 × 640 image and list every output.

```rust,no_run
use steelix::Session;

fn main() -> steelix::Result<()> {
    let mut session = Session::from_file("yolo11n-seg.onnx")?;
    let pixels = vec![0.0; 3 * 640 * 640];

    for (name, tensor) in session.infer(&pixels)? {
        println!("{name} {:?}", tensor.shape());
    }
    Ok(())
}
```

`infer` takes one flat `f32` input. Use [`run` for named, integer or multiple inputs](docs/runtime.md#run-a-model). Each call reuses the session’s buffers.

[CPU and WGPU setup](docs/runtime.md) · [Run the benchmarks](docs/performance-comparison.md#reproduce) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
