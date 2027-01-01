<div align="center">

<img src="https://raw.githubusercontent.com/boquila/steelix/main/docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU, WGPU or NVIDIA CUDA. In the browser, use CPU or WebGPU.

**[Quick start](#quick-start) · [CUDA](#nvidia-cuda) · [CLI](https://github.com/boquila/steelix/blob/main/docs/cli.md) · [Downloads](https://github.com/boquila/steelix/blob/main/docs/releases.md) · [Performance](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/performance-comparison.md) · [Case studies](#case-studies) · [Operators](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/runtime.md#onnx-operators)**

</div>

[![Median inputs per second across five models and batches 1, 4 and 8. Higher is better. Steelix CPU, WGPU/Vulkan and CUDA vs ONNX Runtime CPU, CUDA and WebGPU on Vulkan and Direct3D 12.](https://raw.githubusercontent.com/boquila/steelix/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/assets/performance-overview.png)](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/performance-comparison.md)

Both CUDA backends ran separately on the same RTX 5080, driver, models and inputs. ONNX Runtime CUDA used default settings. Asterisks mark [differences from the CPU reference](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/performance-comparison.md#output-differences).

[Steelix CUDA `8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816) · [Steelix CPU and WGPU `6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a) · [CUDA results](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/cuda.md) · [Archived GPU-only study](https://github.com/boquila/steelix/blob/6334a8663c96eafd57e2adad951e0532770784ed/docs/performance-comparison.md)

## Case studies

**[Steelix CUDA vs ONNX Runtime CUDA · 520 additional cases](https://github.com/boquila/steelix/blob/98eb30358023781d16caed530eb648e2a36d115b/docs/cuda-study.md)** · [Download interactive plots](https://github.com/boquila/steelix/raw/98eb30358023781d16caed530eb648e2a36d115b/docs/cuda-study.html) · [All measurements](https://github.com/boquila/steelix/raw/98eb30358023781d16caed530eb648e2a36d115b/docs/cuda-study.csv.gz)

Steelix CUDA led on throughput in 517 cases. Only 29 passed both runtimes’ CPU reference checks. Steelix led in all 29.

<details>
<summary>CUDA throughput, latency, memory and allocation results by study</summary>

[![Steelix CUDA and ONNX Runtime CUDA on an RTX 5080. Higher throughput and lower time, memory use and allocations are better.](https://raw.githubusercontent.com/boquila/steelix/98eb30358023781d16caed530eb648e2a36d115b/docs/assets/cuda-study.svg)](https://github.com/boquila/steelix/blob/98eb30358023781d16caed530eb648e2a36d115b/docs/cuda-study.md)

</details>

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

Use `infer` for one flat `f32` input or [`run` for named, typed or multiple inputs](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/runtime.md#run-a-model). Both reuse buffers.

### NVIDIA CUDA

The [CUDA branch](https://github.com/boquila/steelix/tree/feature/cuda) runs on Linux and Windows with an NVIDIA GPU (compute capability 7.5 or later) and a driver supporting CUDA 12 or later. **Inference needs no CUDA Toolkit.** Use the Git dependency in place of the crates.io release.

```sh
cargo add steelix --git https://github.com/boquila/steelix.git --branch feature/cuda --features cuda
```

Select `Session::builder().with_backend(steelix::cuda::Cuda)`. Reuse the session to keep weights and working buffers on the GPU. CPU and WGPU remain available. [CUDA setup and example](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/runtime.md#cuda) · [Rust kernels](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/tools/cuda/README.md)

[Browser CPU and WebGPU](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/runtime.md#browser) · [CPU and WGPU setup](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/runtime.md) · [YOLO11n-seg example](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/docs/runtime.md#verify-a-model) · [Compare models](https://github.com/boquila/steelix/blob/bd12486f159d5012fdee8b5d6f579d81798546b6/tools/ultralytics/README.md#compare-selected-models) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
