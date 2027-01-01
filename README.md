<div align="center">

<img src="https://raw.githubusercontent.com/boquila/steelix/main/docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on CPU, WGPU or CUDA.

**[Quick start](#quick-start) · [Backends](#backends) · [Performance](#performance) · [CLI](https://github.com/boquila/steelix/blob/main/docs/cli.md) · [Downloads](https://github.com/boquila/steelix/blob/main/docs/releases.md) · [Operators](https://github.com/boquila/steelix/blob/main/docs/runtime.md#onnx-operators)**

</div>

## Backends

Choose a backend when you load a model. CPU is the default.

| Backend | Requirements | Select in `Session::builder()` |
| --- | --- | --- |
| CPU | No GPU required | Omit `with_backend` |
| WGPU / Vulkan | Vulkan on Linux or Windows. WGPU also supports Direct3D 12 on Windows and Metal on macOS. | `.with_backend(steelix::gpu::Wgpu)` |
| CUDA | Linux or Windows, an NVIDIA GPU with compute capability 7.5+ and a driver supporting CUDA 12+. No CUDA Toolkit required. | `.with_backend(steelix::cuda::Cuda)` |

[Build options and examples](https://github.com/boquila/steelix/blob/main/docs/runtime.md) · [Browser CPU and WebGPU](https://github.com/boquila/steelix/blob/main/docs/runtime.md#browser)

## Quick start

Use Rust 1.93 or later. Pick one dependency for your project.

| Backends | Command |
| --- | --- |
| CPU | `cargo add steelix@0.2 --no-default-features` |
| CPU and WGPU | `cargo add steelix@0.2` |
| CPU, WGPU and CUDA | `cargo add steelix --git https://github.com/boquila/steelix.git --branch main --features cuda` |

Download the [example model](https://github.com/boquila/steelix/blob/main/tests/fixtures/linear.onnx). In Windows PowerShell, use `curl.exe`.

```sh
curl -fL --create-dirs -o tests/fixtures/linear.onnx https://raw.githubusercontent.com/boquila/steelix/main/tests/fixtures/linear.onnx
```

Save this as `src/main.rs` and run `cargo run`. For a GPU, add the selection from the table before `.commit_from_file()`.

```rust
use steelix::Session;

fn main() -> steelix::Result<()> {
    let mut session = Session::builder()
        .commit_from_file("tests/fixtures/linear.onnx")?;
    let outputs = session.infer(&[2.0, -3.0])?;
    println!("{:?}", outputs["y"].as_slice()); // [-9.0, -11.0, -13.0]
    Ok(())
}
```

Reuse the session for repeated calls. Use [`run` for named, typed or multiple inputs](https://github.com/boquila/steelix/blob/main/docs/runtime.md#run-a-model). Only load models you trust.

## Performance

[![Median inputs per second across five models at batches 1, 4 and 8. Higher is better. Steelix CPU, WGPU/Vulkan and CUDA vs ONNX Runtime CPU, WebGPU on Vulkan and Direct3D 12, and CUDA.](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/performance-overview.png)](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md)

Both runtimes used the same models and inputs on a Ryzen 9 9950X3D and RTX 5080. CUDA was measured separately. Steelix CUDA passed all 15 output checks. ONNX Runtime CUDA exceeded tolerance in all 15 and used CPU operations in nine. [Setup, tradeoffs and raw data](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md)

[BoquilaHub · 54 models](https://github.com/boquila/steelix/blob/main/docs/hub.md) · [Ultralytics · 110 models](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md) ([plot](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/ultralytics-all.svg)) · [Other · 10 models](https://github.com/boquila/steelix/blob/main/docs/other.md)

[Run steelix-bench](https://github.com/boquila/steelix/blob/steelix-bench/README.md) · [Redraw all plots](https://github.com/boquila/steelix/blob/main/tools/ultralytics/README.md#redraw-without-inference) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
