<div align="center">

<img src="docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust or [C and C++](docs/c-api.md) on CPU or WGPU. [Inspect ONNX files from the terminal](docs/cli.md).

**[Quick start](#quick-start) · [Downloads](docs/releases.md) · [Performance](docs/performance-comparison.md) · [BoquilaHub](docs/hub.md) · [Ultralytics](docs/ultralytics.md) · [Operators](docs/runtime.md#onnx-operators)**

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

Save [the sample model](https://raw.githubusercontent.com/boquila/steelix/main/tests/fixtures/linear.onnx) as `tests/fixtures/linear.onnx`. Put either example in `src/main.rs` and run `cargo run` from your project root. Both print `y [-9.0, -11.0, -13.0]`.

### Steelix · one flat input

```rust
use steelix::Session;

fn main() -> steelix::Result<()> {
    let mut session = Session::from_file("tests/fixtures/linear.onnx")?;
    let values = [2.0, -3.0];
    for (name, tensor) in session.infer(&values)? {
        println!("{name} {:?}", tensor.as_slice());
    }
    Ok(())
}
```

### ONNX Runtime style · named inputs and outputs

```rust
use steelix::{Session, TensorRef, inputs};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder().commit_from_file("tests/fixtures/linear.onnx")?;
    let values = [2.0, -3.0];
    let input = TensorRef::from_slice([1, 2], &values)?;
    let outputs = session.run(inputs!["x" => input])?;
    let (_, y) = outputs["y"].try_extract_tensor::<f32>()?;
    println!("y {y:?}");
    Ok(())
}
```

`infer` takes one flat `f32` input. Use [`run` for named, integer or multiple inputs](docs/runtime.md#run-a-model). Both reuse the session’s buffers.

[CPU and WGPU setup](docs/runtime.md) · [YOLO11n-seg example](docs/runtime.md#verify-a-model) · [Run the benchmarks](docs/performance-comparison.md#reproduce) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
