# steelix-bench

**[Open the latest successful build](https://github.com/boquila/steelix/actions/workflows/build-steelix-bench.yml?query=branch%3Asteelix-bench+is%3Asuccess), download your ZIP under Artifacts and run the one file inside.** Sign in to GitHub to download it. Steelix, ONNX Runtime and the Python interpreter are bundled. No Python installation is needed.

| Download | Run |
| --- | --- |
| `steelix-bench-windows-x64.zip` | Double-click `steelix-bench.exe` |
| `steelix-bench-macos-arm64.zip` | On Apple Silicon, run `./steelix-bench` in Terminal from the extracted folder |
| `steelix-bench-linux-x64.zip` | Run `./steelix-bench` in the extracted folder |

**Your report is `steelix-bench.json`.** With no arguments, the executable measures both runtimes on CPU and adds GPU measurements when available. It records the hardware and any skipped GPU in the report. GPU tests use Metal on Apple Silicon and Vulkan on Windows and Linux. Linux builds target Ubuntu 24.04 x86-64. The temporary directory must allow execution.

With no arguments, a fresh machine runs the bundled **one-model smoke test** until a mirror is configured. With a mirror or a complete verified cache, it runs **110 Ultralytics models at batch 1**. A batch is the number of inputs in one request. To try a real model without a mirror, run **YOLO11n at batch 1**. The executable downloads and verifies the graph.

```bash
./steelix-bench --study hub --models yolov11n --backend auto
```

On Windows use `.\steelix-bench.exe` in PowerShell. Progress goes to standard error. Results stay on the machine. The program caches verified downloads for reuse.

## Choose a study

| Goal | Arguments after the executable name |
| --- | --- |
| Check hardware and compare known outputs offline before renting more time | `--check` |
| Run a complete tiny benchmark offline | `--study smoke -o smoke.json` |
| Use CPU only on a host without a supported GPU | `--study smoke --backend cpu -o cpu.json` |
| Run the 110-model comparison at batch 1 | `--study ultralytics --batches 1` |
| Run one named model at two sizes | `--study ultralytics --models yolo11n --batches 4 8` |
| Run the full catalog | `--study all --batches all` |
| Select several groups | `--study five hub --batches 1 4 8` |
| Require a particular GPU name | `--expect-gpu "RTX 5080"` |
| Measure only the two Metal paths on Apple Silicon | `--backend gpu` |
| Measure only the two Vulkan paths on Windows or Linux | `--backend gpu --vulkan-only` |
| List exact model names, hashes and shapes | `--list` |
| List required downloads without network access | `--study all --batches all --plan -o plan.json` |
| Resume a partial run | Repeat the original command with `--resume` and the same output path |
| Stream JSON instead of checkpointing | `-o -` |

### Select cases

`--batches all` means every supported batch **within each selected group**. Omitting `--batches` always selects 1. Case counts include each group separately because some names occur in two studies with different inputs. The smoke test is separate.

| Group | Model selection | Supported batch sizes | Cases at every supported size |
| --- | --- | --- | --- |
| `five` | YOLO26n-seg, SpeciesNet, DINOv3, Perch and EmbeddingGemma | 1, 4, 8 | 15 |
| `hub` | 36 BoquilaHub models | 1, 2, 4, 8 | 144 |
| `ultralytics` | 110 vision models, including 92 with an application check | 1, 4, 8 | 330 |
| `all` | 146 distinct names across 151 study entries | Each group's own sizes | 489 |

### Know what ran

**Run `./steelix-bench --cpu-isa avx2` to test the AVX2 path on x86-64.** This selects CPU only by default. For a real model use `./steelix-bench --study hub --models yolov11n --cpu-isa avx2`. Add `--backend both` to include graphics. Without `--cpu-isa`, Steelix picks the fastest supported path automatically.

The cap applies to Steelix CPU kernels, including checks, timing, memory, allocations and the application adapter. It requires AVX2 and FMA, which combines multiplication and addition with one rounding. ONNX Runtime chooses its own instructions. This does not emulate the caches, clock speed or core count of another processor. The JSON stores the request in `settings.cpu_isa` and the selected path in `results[].checks["steelix-cpu"].cpu_isa`.

Every timed pair opens the same verified ONNX graph and inputs. **CPU pairs** compare Steelix CPU with ONNX Runtime CPU. **GPU pairs** compare Steelix WGPU with ONNX Runtime WebGPU (Dawn). On macOS both use [Metal](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html), reported as `steelix-metal` and `ort-metal`. Both use Vulkan on Windows and Linux. `--backend auto` skips graphics if there is no eligible adapter. Without an instruction cap, explicit study selections default to `--backend both`, which requires graphics. Windows adds ONNX Runtime WebGPU (Dawn Direct3D 12) for `five`. Choose `--d3d12` to include that control everywhere or `--vulkan-only` to omit it.

The offline check runs a known matrix multiplication through the selected paths before downloading models. GPU runs require matching adapter identities, the requested graphics API and an ONNX Runtime trace with actual WebGPU computation. On macOS the worker checks the backend and device name on the live Dawn device. Linux uses the Vulkan loader's device creation log. Ambiguous devices, CPU-only fallback and software Vulkan fail the check. `--allow-software` is for testing the pipeline on software Vulkan. It cannot predict GPU speed.

The JSON records CPU work left in a WebGPU graph under `checks.*.cpu_ops`. Check `execution_batch` before comparing larger batches. Some Hub graphs require ONNX Runtime to process one input at a time. Steelix must process the requested batch jointly. The trial order alternates within each pair and rotates across the Windows graphics paths.

| Study defaults | Fresh processes per timed path | Warm-up calls per process | Timed calls per process |
| --- | --- | --- | --- |
| Five | 3 | 10 | 100 |
| Hub | 5 | 2 | 5 |
| Ultralytics | 5 | 3 | 20 |

Use `--trials`, `--warmup`, `--runs` and `--threads` to override counts. The default is eight threads. `--timing-only` keeps accuracy checks and skips memory, allocation and empty shader cache passes. `--skip-app` skips the separate Ultralytics application checks. Model downloads finish before timing starts.

### Read the JSON

| Field | Meaning |
| --- | --- |
| `hardware` | OS and version, architecture, CPU name, physical and logical core counts, available CPUs, RAM bytes, display drivers and GPU inventory. Metal records the device name, unified memory status and recommended working set in bytes. Vulkan records the name, type, vendor and device IDs, API version, raw driver version and local memory heap size. |
| `build`, `settings`, `selected` | Git revision, worker and library hashes, run options, graph hashes, input hashes, shapes and batch sizes |
| `preflight`, `results[].adapter` | Known-answer checks and the GPU used for the comparison |
| `results[].checks` | Output errors against the bundled ONNX Runtime CPU reference, device placement and linked ONNX Runtime build. The reference row compares to itself. Five and Hub also run an unoptimized ONNX Runtime CPU control, as do Ultralytics cases with differences. |
| `results[].photo_check`, `application` | Extra four-photo detector checks on two Hub models at batch 4, and decoded Ultralytics predictions against the stock CPU application where supported |
| `results[].measurements` | Each path's raw timings in ns, summaries in ms and inputs/s, separate memory and allocation passes, and Ultralytics cold-cache samples when writes were verified |
| `results[].throughput_ratios` | Steelix inputs/s divided by the named ONNX Runtime baseline. Above 1 means Steelix was faster. Check output differences before interpreting speed. |
| `results[].missing` | Unavailable counters. Linux and macOS sample process RAM every 5 ms and have no dedicated GPU memory counter. Metal has no isolated shader cache test. Windows heap counts require an optional matching local MSVC AddressSanitizer DLL via `--asan`. Rust allocation counts and runtime pool activity overlap. |
| `stages_seconds`, `duration_seconds`, `invocation_seconds` | Preflight and download time, elapsed time per case, and time for this invocation after self-extraction |

First-result latency includes load. Warm median, p95 and p99 exclude warm-up. Percentiles use nearest rank within a trial and the median across trials. Raw differences remain visible even for low detector scores. Standard floating-point tolerance is `0.0001 + 0.0001 × abs(reference)`. For EmbeddingGemma, the intermediate activations use the [vector tolerance](tools/benchmark_performance.py). The final embedding must also pass the elementwise check. Decision checks also cover detections at scores of 0.001 and above.

Exit **0** means success, **1** means completed with differences, and **2** means execution failed or some cases are incomplete. An interrupted run leaves a checkpoint after each finished case. Resume checks the build, machine, settings and selection and repeats unfinished pairs. Keep the same cache or mirror available. Use a new output file when changing hardware.

## Prepare a mirror once

Hub models download directly from the sources in the [study manifest](tools/study.json) when no mirror is configured. The two batch 4 photo checks still need the prepared photo input. For other studies or to override the Hub sources, use `--base-url https://example.org/models`. The binary accepts a local directory, an HTTPS base URL or the `STEELIX_BENCH_URL` environment variable. To enable zero-argument downloads in future builds, set the GitHub Actions repository variable `STEELIX_BENCH_PUBLIC_URL` to a **public** base URL before building. It is embedded in the binary. Never put credentials there.

Serve each file at `<base-url>/<sha256>` with no extension. The executable's `--plan` lists the exact objects under `files`. Each case identifies its inference graph, any external weights, original application graph and input bytes. Hub inputs use a local seeded generator except for the shared photo control. Five and Ultralytics use prepared inputs to keep preprocessing identical. Text feeds concatenate little-endian 64-bit token IDs and attention masks.

On the preparation machine only, the optional helper below reads the [five-model](tools/benchmark_performance.py), [Hub](tools/study.py) and [Ultralytics](tools/ultralytics/README.md) study caches. It checks hashes and copies the selected files into a directory you can host. It never uploads files. Use the original study dependencies and prepared exports. For the five-model inputs, use Pillow, FFmpeg, ONNX 1.22.0 and tokenizers 0.23.3. Ultralytics input preparation uses OpenCV. Set `--study`, `--suite` and `--ultralytics` on the helper to override its default cache directories under `target/`.

```bash
./steelix-bench --study ultralytics --batches 1 --plan -o plan.json
python tools/portable/mirror.py mirror --plan plan.json
./steelix-bench --study ultralytics --models yolo11n --base-url mirror -o test.json
```

The program verifies SHA-256 on downloads and cached files. Interrupted transfers retry with HTTP ranges when supported. Use `--cache DIR` to choose storage. Reserve space for the selected downloads and temporary worker files. Keep restricted models on an authorized mirror.

## Build and verification

**[Open a benchmark run](https://github.com/boquila/steelix/actions/workflows/steelix-bench.yml?query=branch%3Asteelix-bench) and download the JSON under Artifacts.** Each runner downloads the latest successful build, runs YOLO11n at batch 1 and uploads a single JSON. Both runtimes run on CPU. The executable adds graphics when available and records any skipped GPU. Apple runners may expose a virtual Metal device.

**Pushes run the existing binary.** Open **Run YOLO11n at batch 1** for throughput and warm latency. The JSON field `build.revision` identifies the tested code. Changes to the source take effect after a new [manual package build](.github/workflows/build-steelix-bench.yml). Packaging uses [PowerShell and Python](tools/portable/build.ps1) and produces one ZIP per platform. These builds have no publisher signature or Apple notarization.

### Compare a runtime commit with main

Push a runtime branch. From a clean `steelix-bench` checkout with Node and GitHub CLI, choose one command. Replace `COMMIT` with that branch or SHA.

| CPU test | Command |
| --- | --- |
| Linux, cap Steelix at AVX2 and FMA | `node tools/mac/try.mjs COMMIT --cpu-isa avx2` |
| Linux, use the fastest supported instructions | `node tools/mac/try.mjs COMMIT --cpu-isa auto` |
| Apple Silicon, use NEON | `node tools/mac/try.mjs COMMIT --cpu-isa neon` |
| Recheck one noisy Mac result in both orders | `node tools/mac/try.mjs COMMIT --batches 4 --rotations 2` |
| Two models, batches 1, 4 and 8 with memory and allocation passes | `node tools/mac/try.mjs COMMIT --cpu-isa avx2 --models yolov11n,dinov3-vits16 --full` |
| Retrieve one existing report | `node tools/mac/try.mjs --result RUN_ID` |

The command pushes only the settings on this branch, watches [CPU comparison](https://github.com/boquila/steelix/actions/workflows/mac-cpu.yml), prints results and saves `target/linux-RUN_ID.json` or `target/mac-RUN_ID.json`. GitHub retains a single `cpu.json` per run. A failed accuracy check still leaves the differences in the JSON.

The default compares YOLO11n at batch 1 with two threads per runtime. Each job tests current main, your candidate and ONNX Runtime CPU on one machine using the same verified graph and input. Give a second commit after the first to include a previous candidate. Use `--repeat` to repeat unchanged settings. The command rotates the execution order. Shared runners can be noisy. With five calls, p95 and p99 both equal the maximum per trial.

Use `--startup` for two rotations at batches 1, 4 and 8, reversing the second rotation. Timing and memory use separate processes. Check `hardware` and `engines` in the JSON before interpreting results. A Linux runner may lack AVX-512.

<details>
<summary>Original Steelix runtime README</summary>

<div align="center">

<img src="docs/logo.svg" alt="Steelix" width="38%">

The evolution of ONNX Runtime

**[Quick start](#quick-start) · [Downloads](docs/releases.md) · [Performance](docs/performance-comparison.md) · [Case studies](#case-studies) · [80 Operators](docs/runtime.md#onnx-operators)**

</div>

[![YOLO26n-seg, SpeciesNet v4.0.0a, DINOv3, Perch v2 and EmbeddingGemma on CPU, Steelix WGPU/Vulkan and ONNX Runtime WebGPU on Vulkan and Direct3D 12](docs/assets/performance-overview.png)](docs/performance-comparison.md)

Five models measured on [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a)

## Case studies

[BoquilaHub · 36 models](docs/hub.md) · [Ultralytics · 110 models](docs/ultralytics.md) · [All 110 in one plot](docs/assets/ultralytics-all.svg?raw=1)

<details>
<summary>Ultralytics by task · CPU and Vulkan · batches 1, 4 and 8</summary>

[![Steelix vs ONNX Runtime by task, with all three batch sizes](docs/assets/ultralytics-overview.png)](docs/ultralytics.md)

100 timed calls per setting on [Steelix `825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8) · [Startup costs](docs/ultralytics.md#all-metrics) · [Output differences](docs/ultralytics.md#output-checks)

</details>

## Quick start

```sh
cargo add steelix --git https://github.com/boquila/steelix
```

[Example model](https://raw.githubusercontent.com/boquila/steelix/main/tests/fixtures/linear.onnx)

### Steelix API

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

### Legacy API

```rust
use steelix::{Session, TensorRef, inputs};

fn main() -> steelix::Result<()> {
    let mut session = Session::builder().commit_from_file("tests/fixtures/linear.onnx")?;
    let values = [2.0, -3.0];
    let input = TensorRef::from_slice([1, 2], &values)?;
    let outputs = session.run(inputs!["x" => input])?;
    let (_, y) = outputs["y"].try_extract_tensor::<f32>()?;
    println!("y {y:?}"); // y [-9.0, -11.0, -13.0]
    Ok(())
}
```

`infer` takes one flat `f32` input. Use [`run` for named, integer or multiple inputs](docs/runtime.md#run-a-model). Both reuse the session’s buffers.

[CPU and WGPU setup](docs/runtime.md) · [YOLO11n-seg example](docs/runtime.md#verify-a-model) · [Run the benchmarks](docs/performance-comparison.md#reproduce) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)

</details>
