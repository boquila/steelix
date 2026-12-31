# steelix-bench

**Run the executable with no arguments to write `steelix-bench.json`.** It includes both runtimes, the CUDA libraries and the launcher. You do not need to install Python, a CUDA toolkit or a model manager.

**The model mirror is pending.** Until a build includes its URL or the verified files are already cached, a fresh launch writes `awaiting_models` with the missing file hashes. It performs no inference. The full catalog covers 535 cases across 174 model names. Each case uses one model and one supported batch size, the number of inputs in a request.

| Operating system | How to start after extracting the ZIP |
| --- | --- |
| Windows x64 | Double-click `steelix-bench.exe` in a writable folder |
| Linux x64 | Run `./steelix-bench` from the extracted folder |
| Apple Silicon | Run `./steelix-bench` from Terminal. The graphics paths use Metal. |

On Windows and Linux with a compatible NVIDIA GPU, the default launch selects all six paths. GPU drivers must already be installed. The CUDA pair requires a CUDA 13 capable driver and compute capability 7.5 or newer. The report identifies missing devices, unsupported graphs and unavailable counters.

| Device | Steelix runtime | ONNX Runtime |
| --- | --- | --- |
| CPU | Steelix CPU | ONNX Runtime CPU |
| NVIDIA CUDA | Steelix CUDA | ONNX Runtime CUDA |
| Vulkan | Steelix WGPU (Vulkan) | ONNX Runtime WebGPU (Dawn Vulkan) |

**Run the same file again to resume.** Each finished pass is saved before the next worker starts. Keep the report and the per-user `steelix-bench` cache together. The cache lives under `%LOCALAPPDATA%` on Windows and `$XDG_CACHE_HOME` or `~/.cache` elsewhere. If both are deleted, the program has no record of earlier work.

The launcher verifies the files, machine, drivers and settings before reusing a result. It tracks the actual worker and library hashes separately. A new launcher revision or a changed Steelix worker leaves matching ONNX Runtime measurements intact. The original times, dates and revisions stay attached to each pass. A changed build archives the old report beside the new one.

<details>
<summary>What the report contains</summary>

The five studies cover the main comparison, BoquilaHub, point clouds, other named-input graphs and Ultralytics. Both runtimes receive the same verified ONNX graph and inputs. A known-answer check runs before the first measurement. ONNX Runtime CPU supplies the reference outputs. GPU checks record the selected device and ONNX Runtime provider activity.

| JSON field | Meaning |
| --- | --- |
| `hardware`, `build`, `selected`, `settings` | Host and drivers, binary hashes, exact graphs and inputs, batch sizes and run options |
| `results[].checks` | Output errors, device placement and execution batch |
| `results[].measurements` | Raw timings in nanoseconds, load and first result including load, warm median, p95 and p99 in milliseconds, and throughput in inputs per second |
| `results[].throughput_ratios` | Steelix throughput divided by the matching ONNX Runtime throughput. Higher is better. |
| `results[].application`, `photo_check` | Separate checks of decoded predictions and photo inputs where available |
| `results[].missing`, `unsupported`, `error` | Missing counters, unsupported paths or failures |

Memory and allocation counts use separate passes. Linux and macOS sample process RAM. Dedicated GPU memory is available on Windows where the driver exposes it. Rust allocation counts and runtime memory pools overlap. Windows heap collection additionally requires a matching local MSVC AddressSanitizer library supplied with `--asan`.

Exit code 0 indicates success, 1 indicates output differences and 2 indicates missing inputs, unsupported paths or a failed run. Results stay on the machine.

</details>

<details>
<summary>Prepare a build or inspect its catalog</summary>

Run the [manual build workflow](.github/workflows/build-steelix-bench.yml) on this branch to produce a ZIP for each platform. The workflow tests the catalog and simulated workers without running inference. Local builders can use `pwsh -File tools/portable/build.ps1`. Build outputs go to `.steelix-local/portable-dist/`.

Set the public HTTPS mirror once in [`PUBLIC_MIRROR`](tools/portable/catalog.py) or in the GitHub Actions variable `STEELIX_BENCH_PUBLIC_URL` before building. The address is embedded in the binary. Keep credentials out of it. Serve each object at `<base-url>/<sha256>` with no extension. The [mirror helper](tools/portable/mirror.py) can prepare files from study caches on the build machine.

| Optional operation | Arguments |
| --- | --- |
| List required files offline, without inference | `--plan` |
| Inspect the embedded model catalog | `--list` |
| Select only one pair | `--backend cpu`, `--backend cuda` or `--backend vulkan` |
| Require all six paths | `--backend all` |
| Select models and batches | `--study ultralytics --models yolo11n --batches 1 4 8` |
| Use a local mirror | `--base-url DIRECTORY` |
| Resume a custom selection | Repeat the same options with `--resume` and the same output file |
| Check the bundled graph offline | `--check` |

</details>

<details>
<summary>Steelix runtime README</summary>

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

</details>
