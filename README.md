<div align="center">

<img src="https://raw.githubusercontent.com/boquila/steelix/main/docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU or GPU, on desktop or in the browser.

**[Quick start](#quick-start) · [CLI](https://github.com/boquila/steelix/blob/main/docs/cli.md) · [Downloads](https://github.com/boquila/steelix/blob/main/docs/releases.md) · [Performance](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md) · [Case studies](#case-studies) · [Operators](https://github.com/boquila/steelix/blob/main/docs/runtime.md#onnx-operators)**

</div>

[![Median inputs per second across five models and batches 1, 4 and 8. Higher is better. Steelix CPU, WGPU/Vulkan and CUDA vs ONNX Runtime CPU, CUDA and WebGPU on Vulkan and Direct3D 12.](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/performance-overview.png)](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md)

The [Steelix CUDA feature build `8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816) passed all 15 output checks. ONNX Runtime CUDA exceeded the CPU error limits in all 15. Both CUDA backends ran separately on the same RTX 5080.

[Steelix CPU and WGPU `7ba62e0`](https://github.com/boquila/steelix/commit/7ba62e02cc5a99bd493bff7ebacb86eafec7fab7) · [GPU-only results](https://github.com/boquila/steelix/blob/6334a8663c96eafd57e2adad951e0532770784ed/docs/performance-comparison.md)

## Case studies

[Five models](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md) · [BoquilaHub · 54 models](https://github.com/boquila/steelix/blob/main/docs/hub.md) · [Ultralytics · 110 models](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md) ([plot](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/ultralytics-all.svg)) · [Other · 10 models](https://github.com/boquila/steelix/blob/main/docs/other.md)

Of 520 additional CUDA cases, only 29 passed both output checks. Steelix CUDA led on throughput in all 29, including 14 where ONNX Runtime CUDA also used CPU operations. The [native run](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d) retained [20 earlier timings](https://github.com/boquila/steelix/commit/7160c5e165f56e2f91aeab1e0e7db473b473a935) from the same worker.

Run `python tools/plot_bench.py` to redraw the CPU, Vulkan and CUDA plots from saved measurements.

<details>
<summary>Ultralytics by task · CPU, Vulkan and CUDA · batches 1, 4 and 8</summary>

[![Steelix and ONNX Runtime throughput by task and batch size. Higher inputs per second is better.](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/ultralytics-overview.png)](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md)

[Steelix CPU and WGPU `825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8) · [Startup costs](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md#all-metrics) · [Output differences](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md#output-checks)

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

[Browser CPU and WebGPU](https://github.com/boquila/steelix/blob/main/docs/runtime.md#browser) · [CPU and WGPU setup](https://github.com/boquila/steelix/blob/main/docs/runtime.md) · [YOLO11n-seg example](https://github.com/boquila/steelix/blob/main/docs/runtime.md#verify-a-model) · [Run the benchmarks](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md#reproduce) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
