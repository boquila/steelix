<div align="center">

<img src="https://raw.githubusercontent.com/boquila/steelix/main/docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU or GPU, on desktop or in the browser.

**[Quick start](#quick-start) · [CLI](https://github.com/boquila/steelix/blob/main/docs/cli.md) · [Downloads](https://github.com/boquila/steelix/blob/main/docs/releases.md) · [Performance](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md) · [Case studies](#case-studies) · [Operators](https://github.com/boquila/steelix/blob/main/docs/runtime.md#onnx-operators)**

</div>

[![YOLO26n-seg, SpeciesNet v4.0.0a, DINOv3, Perch v2 and EmbeddingGemma on CPU, Steelix WGPU/Vulkan and ONNX Runtime WebGPU on Vulkan and Direct3D 12](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/performance-overview.png)](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md)

Five models measured on [Steelix `7ba62e0`](https://github.com/boquila/steelix/commit/7ba62e02cc5a99bd493bff7ebacb86eafec7fab7) · [GPU-only results](https://github.com/boquila/steelix/blob/6334a8663c96eafd57e2adad951e0532770784ed/docs/performance-comparison.md)

## Case studies

[BoquilaHub · 54 models](https://github.com/boquila/steelix/blob/main/docs/hub.md) · [Ultralytics · 110 models](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md) ([plot](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/ultralytics-all.svg)) · [Other · 10 models](https://github.com/boquila/steelix/blob/main/docs/other.md)

<details>
<summary>Ultralytics by task · CPU and Vulkan · batches 1, 4 and 8</summary>

[![Steelix vs ONNX Runtime by task, with all three batch sizes](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/ultralytics-overview.png)](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md)

100 timed calls per setting on [Steelix `825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8) · [Startup costs](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md#all-metrics) · [Output differences](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md#output-checks)

</details>

## Quick start

Use Rust 1.93 or later. In your project, download the example model. Only load models you trust.

```sh
cargo add steelix@0.2
curl -fL --create-dirs -o tests/fixtures/linear.onnx https://raw.githubusercontent.com/boquila/steelix/main/tests/fixtures/linear.onnx
```

In Windows PowerShell, use `curl.exe`. Put either example in `src/main.rs` and run `cargo run`.

### One input

```rust
use steelix::Session;

fn main() -> steelix::Result<()> {
    let mut session = Session::from_file("tests/fixtures/linear.onnx")?;
    let values = [2.0, -3.0];
    for (name, tensor) in session.infer(&values)? {
        println!("{name} {:?}", tensor.as_slice()); // y [-9.0, -11.0, -13.0]
    }
    Ok(())
}
```

### Named inputs

```rust
use steelix::{Session, TensorRef, inputs};

fn main() -> steelix::Result<()> {
    let mut session = Session::from_file("tests/fixtures/linear.onnx")?;
    let values = [2.0, -3.0];
    let input = TensorRef::from_slice([1, 2], &values)?;
    let outputs = session.run(inputs!["x" => input])?;
    let (_, y) = outputs["y"].try_extract_tensor::<f32>()?;
    println!("y {y:?}"); // y [-9.0, -11.0, -13.0]
    Ok(())
}
```

Use `infer` for one flat `f32` input or [`run` for named, typed or multiple inputs](https://github.com/boquila/steelix/blob/main/docs/runtime.md#run-a-model). Both reuse buffers.

### NVIDIA CUDA

CUDA is available on the [CUDA branch](https://github.com/boquila/steelix/tree/feature/cuda) for Linux and Windows. To try it in your Rust project, use this dependency in place of the crates.io release.

```sh
cargo add steelix --git https://github.com/boquila/steelix.git --branch feature/cuda --features cuda
```

Select `Session::builder().with_backend(steelix::cuda::Cuda)`. CPU and WGPU remain available. [CUDA setup and example](https://github.com/boquila/steelix/blob/feature/cuda/docs/runtime.md#cuda)

[Browser CPU and WebGPU](https://github.com/boquila/steelix/blob/main/docs/runtime.md#browser) · [CPU and WGPU setup](https://github.com/boquila/steelix/blob/main/docs/runtime.md) · [YOLO11n-seg example](https://github.com/boquila/steelix/blob/main/docs/runtime.md#verify-a-model) · [Run the benchmarks](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md#reproduce) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
