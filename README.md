# steelix-bench

**[Download the compact ZIP](https://github.com/boquila/steelix/actions/workflows/build-steelix-bench.yml?query=branch%3Asteelix-bench+is%3Asuccess)** for Windows x64, Linux x64 or Apple Silicon. Sign in to GitHub, open a successful compact build and choose your platform under **Artifacts**. Extract the single executable into a writable folder. No Python, CUDA toolkit or source checkout is needed.

**Pick a study and run it.** The executable downloads the selected ONNX files and inputs from [boquila/steelix](https://huggingface.co/boquila/steelix) and checks their SHA-256 hashes. Repeat the command to resume. Verified files and completed passes are reused.

**Run it once offline on CPU.** Double-click `steelix-bench.exe` on Windows or run `./steelix-bench` in a terminal. Without a configuration file it runs the included `linear` model on both CPU backends and writes `steelix-bench.json`. This small model checks the installation. Use a real model to study speed.

## Choose models and backends

In PowerShell, use `.\steelix-bench.exe` in place of `./steelix-bench`. Choose `--boquilahub`, `--ultralytics`, `--five`, `--clouds`, `--other` or `--all`. Combine individual study flags to select several.

| Goal | Command |
| --- | --- |
| List models by study | `./steelix-bench --all --list-models` |
| Preview files, sizes and URLs offline | `./steelix-bench --ultralytics --plan` |
| Verify local files without downloading | `./steelix-bench --boquilahub --check-cache` |
| Download missing files and repair damaged ones | `./steelix-bench --boquilahub --prepare-only` |
| Time one model on Steelix CUDA | `./steelix-bench --models dinov3-vits16 --backend steelix-cuda -o cuda.json` |
| Run all studies on Steelix CUDA | `./steelix-bench --all --backend steelix-cuda -o steelix-cuda.json` |
| Add another model and Steelix CPU | `./steelix-bench --models dinov3-vits16 yolov11n --backend steelix-cuda steelix-cpu -o both.json` |
| Compare Steelix with ONNX Runtime on CUDA using the full ZIP | `./steelix-bench --models dinov3-vits16 --backend cuda -o pair.json` |
| Try a local file on both CPU backends | `./steelix-bench --onnx model.onnx --shape 1 3 224 224 --backend cpu -o local.json` |

**The full catalog takes up to 48.4 GB** across 535 model and batch combinations. Check the [catalog JSON](https://huggingface.co/boquila/steelix/resolve/main/catalog.json) and [model terms](https://huggingface.co/boquila/steelix/blob/main/NOTICES.md) before use. Some models have research or noncommercial restrictions.

The default is CPU. Only selected backends are timed. ONNX Runtime CPU checks the answers even for a Steelix-only run. Add `--timing-only` to skip memory and allocation measurements.

**Send a study to another machine** by putting this optional `steelix-bench.config.json` next to the executable and launching it without arguments.

```json
{
  "study": "hub",
  "models": ["dinov3-vits16", "yolov11n"],
  "backend": ["steelix-cuda"],
  "batches": [1],
  "output": "my-study.json"
}
```

Edit the lists or override a setting with `./steelix-bench --config steelix-bench.config.json --backend steelix-cpu -o cpu.json`. File paths in JSON are relative to that file. The executable only loads the adjacent configuration automatically when launched without arguments or with just `--resume`. To preview it, use `./steelix-bench --config steelix-bench.config.json --plan`.

### Run one study on different machines

**Explicit requests are strict by default.** Add `--skip-unavailable` or set `"skip_unavailable": true` in JSON to run the requested backends available on each machine.

| Goal | Command |
| --- | --- |
| Include Steelix CPU, Vulkan and CUDA where available | `./steelix-bench --models dinov3-vits16 --backend steelix-cpu steelix-vulkan steelix-cuda --skip-unavailable -o mixed.json` |
| Time only available Steelix GPUs | `./steelix-bench --models dinov3-vits16 --backend steelix-vulkan steelix-metal steelix-cuda --skip-unavailable -o gpu.json` |

A GPU-only request never adds CPU timing. If no requested backend remains, the command exits with code 2. `--expect-gpu` still requires a matching GPU. All GPU workers in a study must use the same device. If Vulkan and CUDA choose different GPUs, run them separately with different output files.

`--plan` shows exclusions known from the platform and package. Use `--check` with the same backend options to test the bundled model on live hardware. A successful check or study with skips returns code 0 and status `checked_with_skips` or `complete_with_skips`. Review `skipped_backends` before accepting the report.

An inconclusive device check, such as a timeout, goes in `backend_errors`. With the flag, other workers can still run, but the study returns `incomplete` and exit code 2. Wrong answers and runtime failures still return a nonzero exit code. On resume, the flag rechecks GPU startup. If only the usable workers changed, the launcher archives the old report and reuses matching measurements.

<details>
<summary>Model sources and input shapes</summary>

- A study includes all published batches. A model name alone prefers BoquilaHub and batch 1. Use `--batches 1 4 8` or `--batches all` for more sizes. `--boquilahub` is shorthand for `--study hub`. Use `--clouds` for the separate point cloud study.
- The launcher generates standard BoquilaHub inputs locally. The full ZIP also downloads files for applicable photo and application checks. Use `--skip-app` to omit those checks.
- For local files, `--onnx a.onnx b.onnx --shape 1 3 224 224` requires standalone graphs with the same single float32 input shape, batch size first, and float32 outputs. Use `--input data.bin` for raw little-endian float32 values. Otherwise the launcher generates identical repeatable inputs for both graphs. Use representative data for accuracy studies.

</details>

<details>
<summary>Backends and GPU requirements</summary>

| Device | Steelix runtime | ONNX Runtime |
| --- | --- | --- |
| CPU | `steelix-cpu` | `ort-cpu` |
| NVIDIA CUDA on Windows and Linux | `steelix-cuda` | `ort-cuda` in the full ZIP |
| Vulkan on Windows and Linux | `steelix-vulkan` (WGPU) | `ort-vulkan` (WebGPU), full ZIP required on Windows |
| Metal on Apple Silicon | `steelix-metal` (WGPU) | `ort-metal` (WebGPU) |
| Direct3D 12 on Windows | | `ort-d3d12` (WebGPU) |

Use individual names or request both runtimes with `cpu`, `cuda`, `vulkan` or `metal`. The `gpu` pair uses Vulkan on Windows and Linux and Metal on macOS. `all` requests CPU and the platform graphics pair, plus CUDA on Windows and Linux.

GPU drivers must already be installed. `--backend auto` tries detected paths. When several GPUs are present, request individual backends and use `--expect-gpu` to confirm the adapter. Windows Direct3D 12 checks also require a matching Vulkan inventory entry. Steelix CUDA needs a CUDA 12 capable driver and compute capability 7.5 or newer. ONNX Runtime CUDA needs a CUDA 13 capable driver. The full ZIP also includes separate application checks.

</details>

## Before a fleet rollout

**Pilot the exact ZIP, study and driver combination on each machine type.** The packaging tests run on Windows Server 2025 x64, Ubuntu 24.04 x64 and macOS 15 arm64. They test CPU inference and GPU selection. They do not prove GPU execution on your hardware. The ZIPs have no publisher signing or notarization step.

| Step | Check |
| --- | --- |
| Pin the build | Match the ZIP and extracted file SHA-256 values in the successful build summary. Keep that ZIP and revision in your software distribution system. |
| Isolate each machine | Use a writable local folder and per-user cache. Deploy the executable and settings only. Leave reports, caches and installation keys off the system image. The temporary directory must allow execution. |
| Plan traffic | Run `./steelix-bench --config steelix-bench.config.json --plan`. The estimate covers missing files by name. Use `--check-cache` to verify their contents. |
| Check a real GPU | Run `./steelix-bench --check --backend steelix-cuda` on a representative NVIDIA machine. This starts fresh workers on a small known graph. Then run the selected models and check the actual device, output differences and missing counters. |
| Launch a managed study | Use `./steelix-bench --config steelix-bench.config.json --resume` so a missing file fails the launch. |
| Collect results | Require exit code 0, the pinned revision, intended device, exact models, batches, workers and status `complete`. Match `results[].measurements` to your worker list. Accept `complete_with_skips` only if every omission was expected. A failed retry can leave the previous report intact. Review diagnostics for local file paths before sharing. Stop expansion on a failure, unexpected device or changed answers. |

**Resume is automatic.** Repeat the same command or double-click the executable with the same adjacent settings file. The optional `--resume` flag still works. The JSON report updates after the first case, every ten cases and at the end. More recent passes are already in `measurements/passes.sqlite` under the cache. Use `--cache DIRECTORY` to choose a location. The default is `steelix-bench` under `%LOCALAPPDATA%` on Windows and `$XDG_CACHE_HOME` or `~/.cache` elsewhere.

The launcher verifies the files, machine, drivers and settings before reusing a result. It tracks the worker and library hashes separately. A changed Steelix worker leaves matching ONNX Runtime measurements intact. Each pass keeps its original date, revision and timings. A different machine or study needs its own output. The native launcher uses `steelix-bench/v4`. Reuse a compatible cache across studies. If a previous cache is incompatible, keep it with its original executable and use it as a local `--base-url` for the new cache.

`--check-cache` reads each required file once and prints JSON to standard output. It returns 0 when ready and 2 for missing or damaged files. The `assets.incomplete_cases` list identifies affected models and batches. Without a selection, this checks every study. Use `--all --prepare-only` to repair the full catalog or select a smaller study. Normal runs fetch missing or damaged files automatically.

<details>
<summary>What the report contains</summary>

The five studies cover the main comparison, BoquilaHub, point clouds, other named-input graphs and Ultralytics. Both runtimes receive the same verified ONNX graph and inputs. A known-answer check runs before the first measurement. ONNX Runtime CPU supplies the reference outputs. GPU checks record the selected device and ONNX Runtime provider activity.

| JSON field | Meaning |
| --- | --- |
| `hardware`, `build`, `selected`, `settings` | Host and drivers, binary hashes, exact graphs and inputs, batch sizes and run options |
| `requested_backends`, `backends`, `skipped_backends` | Requested backends, selected backends and each skipped backend name mapped to its reason |
| `results[].checks` | Each backend's `outputs_valid` verdict, errors, device and execution batch. New CPU checks include `fp32_sha256` for the ordered output values. Imported checks keep their original reference identity. |
| `results[].settings` | Calls per pass, including `memory_runs` and `allocation_runs`. Both are zero for timing only. |
| `results[].measurements` | Raw timings in nanoseconds, load and first result including load, warm mean, median, p95 and p99 in milliseconds, and throughput in inputs per second. Pooled percentiles use every timed call across trials. |
| `results[].throughput_ratios` | Steelix throughput divided by the matching ONNX Runtime throughput. Higher is better. Ratios exclude GPU traces with CPU computation. |
| `results[].application`, `photo_check` | Separate checks of decoded predictions and photo inputs where available |
| `results[].missing`, `unsupported`, `error` | Missing counters, unsupported paths or failures |

A random installation key produces local identifiers for the host and CUDA device. Reports contain these identifiers and the PCI location. The key, hostname and raw GPU UUID stay private. Use separate caches and outputs per machine.

Memory and allocation counts use separate passes. Linux and macOS sample process RAM. Windows GPU memory is the process total across adapters where the driver exposes it. Rust allocation counts and runtime memory pools overlap. Windows heap collection additionally requires a matching local MSVC AddressSanitizer library supplied with `--asan`.

Exit code 0 indicates success, 1 indicates output differences and 2 indicates missing inputs, unsupported paths or a failed run. Results stay on the machine.

</details>

<details>
<summary>Prepare a build or inspect its catalog</summary>

Run the [manual build workflow](.github/workflows/build-steelix-bench.yml) on this branch. Select `compact` for smaller ZIPs. The workflow tests simulated workers, extracts the executable into an empty folder, checks a known result and runs a local CPU study from a configuration file. Linux also checks that Steelix Vulkan works with CUDA unavailable, using Mesa's software adapter for correctness. Verify real GPU drivers on representative machines before deployment.

The [download index](tools/portable/mirror.json) pins a Hugging Face revision, path and byte length for every downloadable SHA-256 digest. The executable embeds it for offline use. Run `--all --list` on a full build to see the cases and their public URLs. BoquilaHub's generated inputs have hashes but no download URL.

To override the public source, use `--base-url DIRECTORY`, `--base-url https://example.org/models`, the `STEELIX_BENCH_URL` environment variable or the `STEELIX_BENCH_PUBLIC_URL` build setting, in that order. Custom mirrors serve each file as `<base-url>/<sha256>` with no extension. Keep credentials out of the build and keep the measurements directory private.

| Optional operation | Arguments |
| --- | --- |
| Preview all catalog files without downloading | `--all --plan` |
| Inspect the embedded model catalog | `--list` |
| Select only one pair | `--backend cpu`, `--backend cuda` or `--backend vulkan` |
| Require all six paths on Windows or Linux with the full ZIP | `--backend all` |
| Select models and batches | `--ultralytics --models yolo11n --batches 1 4 8` |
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
