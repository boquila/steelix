<div align="center">

<img src="https://raw.githubusercontent.com/boquila/steelix/main/docs/logo.svg" alt="Steelix" width="38%">

Run ONNX models in Rust on your GPU or CPU.

**[Quick start](#quick-start) · [Backends and platforms](#backends-and-platforms) · [Performance](#performance) · [CLI](https://github.com/boquila/steelix/blob/main/docs/cli.md) · [Downloads](https://github.com/boquila/steelix/blob/main/docs/releases.md) · [Operators](https://github.com/boquila/steelix/blob/main/docs/runtime.md#onnx-operators)**

</div>

## Backends and platforms

| Backend | Platforms | Requirements |
| --- | --- | --- |
| **Vulkan** | Windows, Linux | Vulkan driver. [Data-dependent shapes](https://github.com/boquila/steelix/blob/main/docs/runtime.md#data-dependent-shapes) also need 64-bit shaders and 16 bytes of immediate data. |
| **CUDA** | Windows, Linux | NVIDIA GPU with compute capability 7.5+ and a driver supporting CUDA 12+. No CUDA Toolkit required. |
| **Metal** | macOS | Mac with a Metal-compatible GPU |
| **Direct3D 12** | Windows | Direct3D 12 driver. [Data-dependent shapes](https://github.com/boquila/steelix/blob/main/docs/runtime.md#data-dependent-shapes) also need Microsoft's DXC shader compiler. |
| **WebGPU** | [Web browsers](https://github.com/boquila/steelix/blob/main/docs/runtime.md#browser) | WebAssembly and WebGPU support |
| **CPU** (default) | Windows, Linux, macOS, web browsers | No GPU required. Browsers need WebAssembly. |

All six backends, including browser WebGPU, support [models whose output sizes depend on input values](https://github.com/boquila/steelix/blob/main/docs/runtime.md#data-dependent-shapes).

## Quick start

With Rust 1.93 or later, run one command in your desktop project.

| Build | Command |
| --- | --- |
| CPU + Vulkan, Metal or Direct3D 12 | `cargo add steelix --git https://github.com/boquila/steelix.git --branch main` |
| Same build plus CUDA | `cargo add steelix --git https://github.com/boquila/steelix.git --branch main --features cuda` |
| CPU only | `cargo add steelix@0.2 --no-default-features` |

For fixed-shape models, `cargo add steelix@0.2` also supports Vulkan, Metal and Direct3D 12.

Download the [example model](https://github.com/boquila/steelix/blob/main/tests/fixtures/linear.onnx). In Windows PowerShell, use `curl.exe`.

```sh
curl -fL --create-dirs -o tests/fixtures/linear.onnx https://raw.githubusercontent.com/boquila/steelix/main/tests/fixtures/linear.onnx
```

Save this as `src/main.rs` and run `cargo run`. For GPU support, uncomment one line that matches your build.

```rust
use steelix::Session;

fn main() -> steelix::Result<()> {
    let mut session = Session::builder()
        // .with_backend(steelix::gpu::Wgpu)   // Vulkan, Metal or Direct3D 12
        // .with_backend(steelix::cuda::Cuda)  // Requires --features cuda
        .commit_from_file("tests/fixtures/linear.onnx")?;
    let outputs = session.infer(&[2.0, -3.0])?;
    println!("{:?}", outputs["y"].as_slice()); // [-9.0, -11.0, -13.0]
    Ok(())
}
```

On Windows, the first GPU option prefers a discrete Vulkan GPU. You can [select Vulkan or Direct3D 12](https://github.com/boquila/steelix/blob/main/docs/runtime.md#wgpu) and check the result with `session.device_name()`.

Reuse the session for repeated calls. Use [`run` for named, typed or multiple inputs](https://github.com/boquila/steelix/blob/main/docs/runtime.md#run-a-model). Only load models you trust.

## Performance

[![Median inputs per second across five models at batches 1, 4 and 8. Higher is better. Steelix Vulkan, CUDA and CPU vs ONNX Runtime CPU, WebGPU on Vulkan and Direct3D 12, and CUDA.](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/performance-overview.png)](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md)

Both runtimes used the same models and inputs on a Ryzen 9 9950X3D and RTX 5080. CUDA was measured separately. Steelix CUDA passed all 15 output checks. ONNX Runtime CUDA exceeded tolerance in all 15 and used CPU operations in nine. [Setup, tradeoffs and raw data](https://github.com/boquila/steelix/blob/main/docs/performance-comparison.md)

[BoquilaHub · 54 models](https://github.com/boquila/steelix/blob/main/docs/hub.md) · [Ultralytics · 110 models](https://github.com/boquila/steelix/blob/main/docs/ultralytics.md) ([plot](https://raw.githubusercontent.com/boquila/steelix/main/docs/assets/ultralytics-all.svg)) · [Other · 10 models](https://github.com/boquila/steelix/blob/main/docs/other.md)

[Run steelix-bench](https://github.com/boquila/steelix/blob/steelix-bench/README.md) · [Redraw all plots](https://github.com/boquila/steelix/blob/main/tools/ultralytics/README.md#redraw-without-inference) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
