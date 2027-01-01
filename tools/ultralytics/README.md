# Ultralytics ONNX study

[Results](../../docs/ultralytics.md) · [BoquilaHub](../../docs/hub.md) · [File hashes](models.sha256)

Every [app download](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/src/download.rs) plus RT-DETR L and X.

| Models | Timing | Image API |
| --- | --- | --- |
| YOLOv8, YOLO11, YOLO26 | Fixed batch exports | Released ONNX |
| RT-DETR | Fixed batch exports | Batch 1 export |
| Tracking and text | Released dynamic ONNX | Separate feature, text and orientation checks |

## Reproduce both studies

Study inputs, saved answers and results live in `.steelix-local/data/`. Before running `cargo clean` on an older checkout, move any study data from `target/` to the matching folder under `.steelix-local/data/`. Keep existing results separate if names overlap.

For charts, [read the recorded results](#redraw-without-inference). To measure a Steelix change, use Rust, [Python dependencies](#reproduce-the-exports), NumPy, OpenCV, Python ONNX Runtime, Matplotlib and [MSVC](#build-dawn).

```sh
python tools/ultralytics/prepare.py
python tools/ultralytics/dawn.py
python tools/ultralytics/verify_app.py --build
python tools/ultralytics/benchmark.py --build --passes verify timing memory allocations heap
python tools/ultralytics/benchmark.py --passes cold-load cold-memory
```

Keep the same binaries and directory. Rerun the command without `--build` to resume. ONNX Runtime WebGPU on Vulkan runs only for new models. The benchmark restores earlier checks, trials and GPU-only failures from the published or local results. An incompatible control stops the run. `DIFF` causes exit 1 after the sweep. Retain differences and continue with the empty-cache run. Fix any `ERROR` before publishing.

Run [BoquilaHub](#boquilahub) with matching binaries and hardware, then publish. To reuse archived BoquilaHub trials, skip that step and add `--hub-snapshot` to `--collect`.

```sh
python tools/ultralytics/report.py --collect .steelix-local/data/ultralytics/results
python tools/ultralytics/report.py --gate
```

For one model, add `--models yolo26n-seg --batches 1` to preparation, verification and both benchmarks. Use separate outputs.

| Command | Option |
| --- | --- |
| `verify_app.py` | `--output .steelix-local/data/ultralytics/yolo26n-seg-app.jsonl` |
| `benchmark.py` | `--output .steelix-local/data/ultralytics/yolo26n-seg-results` |

## Check one image on CUDA

Compare Steelix CUDA and Steelix WGPU (Vulkan) on the same NVIDIA GPU with two fresh ONNX Runtime CPU runs, one with optimizations disabled. This checks output accuracy at batch 1. The JSON preserves raw differences and the hashes of the graph, inputs and executables.

On a fresh checkout, use the [export dependencies](#reproduce-the-exports) and [CUDA prerequisites](../../docs/runtime.md#cuda). From the repository root, prepare only the models you need.

```sh
python tools/ultralytics/prepare.py --models yolo26n-seg --batches 1
python tools/ultralytics/check_cuda.py --build --allow-new-exports --models yolo26n-seg --output .steelix-local/data/ultralytics/cuda-check.json
```

Omit `--build` to reuse the release runners. By default, the graph and input must match the [published study](../../docs/ultralytics.md). Export timestamps can change the graph hash. `--allow-new-exports` labels new graphs separately and records both hashes. It still requires the pinned weights, task, input shape and exact input bytes.

## BoquilaHub

Install the [benchmark dependencies](../../docs/performance-comparison.md#reproduce). Place local [ONNX files and samples](../study.json) in `.steelix-local/data/study/models`, preserving `samples/`. For a standalone run, [build Dawn](#build-dawn) and the benchmark binaries first.

```sh
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark-webgpu
python tools/study.py
python tools/benchmark_models.py study --dawn-vulkan .steelix-local/data/ultralytics/dawn/build/webgpu_dawn.dll
python tools/point_clouds.py --dawn-vulkan .steelix-local/data/ultralytics/dawn/build/webgpu_dawn.dll --windows-control
python tools/study_report.py --profiles .steelix-local/data/clouds/measurements.json
python tools/performance_gate.py
```

The sweep exits nonzero for raw mismatches. Verify [low-score exceptions](../../docs/hub.md) and resolve execution errors before publishing.

## Try one change

```sh
python tools/quick.py yolo26n-seg --study ultralytics --batch 8
python tools/quick.py age --study hub
python tools/quick.py minilm --study other
python tools/quick.py yolo26n-seg --study suite --batches 1 4 8
```

One build per command. Use `--backend cpu`, `--backend wgpu` or `--backend cuda`, or `--dir PATH` for local inputs. Both quick checks and the iteration loop reuse matching ONNX Runtime CPU answers in `.steelix-local/data/quick`.

## Compare selected models

The comparison command reads the [seven README series](../../docs/performance-comparison.md) from the published results. It needs Python 3.11+ and NumPy. Install Matplotlib 3.10.8 for the full report. No benchmark executables, model files or GPU are needed.

Omit the names to redraw the full report. Supply one or more names for a terminal chart and CSV. Batches default to 1, 4 and 8.

```sh
python tools/benchmark_performance.py
python tools/benchmark_performance.py yolo26n-seg perch-v2
python tools/benchmark_performance.py embeddinggemma-300m --batches 1 4
```

Other available names include `SpeciesNetv4.0.0a` and `dinov3-vits16`. The selection goes to `.steelix-local/data/benchmark/comparison.csv` with each backend's original date and revision. `DIFF` keeps a measured speed visible when outputs exceeded the CPU reference limits.

For a new Steelix build, pass models from any prepared study. Start with `--quick` for one warm-up, ten timed calls and an output check in one process. It skips memory sampling and tail latency estimates. CUDA is the default. Use `--backend wgpu` or `--backend cpu` to change it.

```sh
python tools/iterate.py yolo26n-seg perch-v2 --quick
python tools/iterate.py yolo26n-seg perch-v2 --batches 1 4 8
```

- Pass `--runner PATH` to use an existing executable and skip Cargo. `--backend ort-cuda` reads existing [ONNX Runtime CUDA](#onnx-runtime-cuda) timings and output checks. A runner is needed only for a new measurement.
- Without `--quick`, Steelix times three trials of 100 calls after ten warm-ups. It checks outputs and peak memory in a separate pass. Add `--allocations` for a separate Rust allocation build.
- The CSV includes throughput, load time, first result, median, p95 and p99 latency, memory where measured, and changes from the previous passing Steelix build. The last two latency cutoffs show how slow the slowest 5% and 1% of calls were.
- Run the same command to resume. The loop checks the runner, inputs, reference, machine and settings before reusing trials. Install `psutil` for CPU load checks. A sustained conflict pauses the sweep after one retry. `unmonitored` means some activity could not be verified. GPU trials can only resume across runs when the driver can be identified. Outside Windows, the loop uses `nvidia-smi` for CUDA and `vulkaninfo` for Vulkan.

## Try the adapter

`verify_app.py` compares identical JPEGs in [Ultralytics Inference 0.0.71](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) ([AGPL-3.0](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/LICENSE)) and a [patched copy](steelix.patch) in `.steelix-local/data/ultralytics/adapter`. Enable `steelix` and use [`predict_batch`](verify.rs) with `Device::SteelixCpu` or `Device::SteelixWgpu`.

```rust
use ultralytics_inference::{Device, InferenceConfig, YOLOModel};

let config = InferenceConfig::default()
    .with_device(Device::SteelixWgpu)
    .with_batch(4);
let mut model = YOLOModel::load_with_config(".steelix-local/data/ultralytics/models/yolo26n-seg.onnx", config)?;
```

Omit `with_batch` for dynamic requests. Shape changes rebuild the session and buffer. Test mixed sizes with `--rect`.

## Reproduce the exports

Python 3.11 · Ultralytics 8.4.208 · PyTorch 2.11.0 · ONNX 1.24.0 · onnxslim 0.1.101

The exporter checks FP32 output shapes against [released graphs](https://github.com/ultralytics/assets/releases/tag/v8.4.0) where available. Timestamps change export hashes, so each export records its own.

## Match the graphics API

Steelix WGPU and ONNX Runtime WebGPU use Vulkan.

### README and Other models

Use `--measure` to check a new Steelix release. [Prepare inputs](../../docs/performance-comparison.md#reproduce) with the recorded versions of NumPy and Pillow. [Other](../../docs/other.md) needs FFmpeg and downloads its own inputs.

```sh
python -m pip install numpy==2.4.4 pillow==12.2.0 onnx==1.22.0 onnxruntime==1.27.0 matplotlib==3.10.8 tokenizers==0.23.3 psutil
python tools/benchmark_performance.py --measure --cuda
python tools/benchmark_performance.py --measure --study other
```

Existing models keep their ONNX Runtime CPU and WebGPU measurements. Changing Steelix leaves those controls and the CUDA provider timings intact. A different graph, input, machine, driver or incompatible setting stops the comparison. The report lists the original dates and revisions for separately recorded series.

For the final Windows report, include the recorded Direct3D 12 results.

```sh
python tools/benchmark_performance.py --measure --cuda --windows-control
```

Only **new models** need the original ONNX Runtime WebGPU executables and the [Vulkan Dawn library](#build-dawn). Add `--dawn-vulkan .steelix-local/data/ultralytics/dawn/build/webgpu_dawn.dll` to the Windows command. The pipeline checks `target/benchmark/release` and `target/benchmark-webgpu/release` for the recorded executable hashes.

For new models, the two WebGPU paths run the same executable with default operator placement. Steelix WGPU and the two WebGPU paths rotate across trials. Steelix CUDA changes position by batch and trial. The comparison uses the fastest ONNX Runtime GPU median for each batch. Independent checks score each WebGPU path.

### ONNX Runtime CUDA

The [ONNX Runtime CUDA archive](../../docs/ort-cuda.json.gz) covers 520 cases outside the README. Each case is one study, model and batch size. The [README results](../../docs/performance-comparison.json) contain the other 15 cases.

Preview missing timings without running models. Remove `--plan` to measure only those cases.

```sh
python tools/iterate.py --backend ort-cuda --all --batches 1 2 4 8 --plan
```

The command above covers all published batch sizes, including batch 2 on Hub. Omit `--batches` for batch 1 or restrict the sweep with `--study`. Each study keeps its original inputs and trial counts. The same model name can refer to different graphs or inputs across studies.

Completed cases skip preparation. Interrupted cases resume at the first missing pass. New cases check output accuracy and record which operators ran on the CPU. The timing pass checks for competing workloads. The summary goes to `.steelix-local/data/iterations/latest.csv`.

On Windows, new cases outside the README also measure peak RAM and GPU memory in a separate process. Add `--diagnostics DIR` to count allocations. Supply the two separate ONNX Runtime CUDA builds `ort-allocations.exe` and `ort-heap.exe` in that directory with the matching provider libraries. Timing still uses the original executable. The CSV gives the call count and separate totals for the Rust wrapper, ONNX Runtime memory pools and the Windows heap. These counters overlap. Blank cells mean the counter was unavailable.

The README uses the default CUDA provider. The benchmark calls the native ONNX Runtime API with host inputs and outputs, eight CPU threads, no provider options, and normal CPU fallback. [TF32 is allowed by default](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32). Separate profiles check where the operators ran. Asterisks mark differences from the CPU reference. Those timings still count when selecting the fastest ONNX Runtime GPU backend.

Only a new model needs an ONNX Runtime CUDA measurement. The final Windows command reuses all completed batches and collects missing controls on the same host. Keep the original GPU at CUDA device 0 and unset `NVIDIA_TF32_OVERRIDE` and `CUDA_LAUNCH_BLOCKING`. The ONNX Runtime executable needs the original [CUDA and cuDNN libraries](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) on the library search path. This study used CUDA 13 with cuDNN 9. Steelix CUDA only needs the NVIDIA driver.

Keep the original `ort-bench` executable in `.steelix-local/data/benchmark/ort-cuda/`. For a new model after `cargo clean`, the README and point cloud studies can also find `ort-timing`, `ort-allocations`, `ort-heap` and the packaged WebGPU libraries in `.steelix-local/data/benchmark/ort-webgpu/release/`. Keep the Vulkan library in the adjacent `vulkan/` directory and pass its path to `--dawn-vulkan`. The pipeline checks the original runner hashes before using them. Interrupted CUDA timings resume from accepted trials. The latency and batching charts also show the CUDA timings. The WebGPU comparisons retain their own baselines.

### Compare the two CUDA backends

[Open the published plots](../../docs/cuda-study.md) or download the [offline interactive report](../../docs/cuda-study.html). The [Steelix CUDA archive](../../docs/steelix-cuda.json.gz) registers all 520 cases from the standalone benchmark. It retains the original worker hashes and CPU checks. Point clouds appear separately in the charts and use Hub keys in the ONNX Runtime archive.

`--matched` times Steelix on the same inputs as the saved ONNX Runtime CUDA runs. It never launches ONNX Runtime CUDA. The README suite has its own comparison. This command covers Hub, Other and Ultralytics.

```sh
python tools/iterate.py --backend cuda --matched --all --plan
```

Remove `--plan` to fill gaps. Give model names instead of `--all` for a smaller run. Named models default to batch 1. The full sweep uses each study’s published batch sizes, warm-up and trial counts. A Steelix output difference or unsupported graph returns a nonzero exit code after the sweep. The summary counts ONNX Runtime differences separately.

New measurements need the saved CPU answers and the three Windows release runners `steelix-cuda-timing.exe`, `steelix-cuda-allocations.exe` and `steelix-cuda-heap.exe`. Use the README build or pass `--diagnostics DIR --revision COMMIT` for another build. Timing, memory, Rust allocations and Windows heap requests run in separate processes. Resume the same command after an interruption. Omit `--diagnostics` and `--revision` to read complete results without checking for local executables.

When each sweep is complete, verify and publish its compressed records without loading any models.

```sh
python tools/iterate.py --backend ort-cuda --publish
python tools/iterate.py --backend cuda --matched --publish
```

### Redraw without inference

| Study | Command |
| --- | --- |
| Five models | `python tools/benchmark_performance.py` |
| Other | `python tools/benchmark_performance.py --study other` |
| BoquilaHub | `python tools/study_report.py --render` |
| Ultralytics | `python tools/ultralytics/report.py` |
| CUDA overview across all four groups | `python tools/cuda_study.py` |
| All published CUDA charts, interactive HTML and compressed CSV | `python tools/cuda_study.py --publish` |
| Searchable CUDA measurements, including every output check | `python tools/cuda_study.py --out .steelix-local/data/cuda-study.html` |

### Build Dawn

Run `python tools/ultralytics/dawn.py` in an x64 MSVC developer shell with CMake, Ninja, Git and Jinja2. It builds a separate Vulkan DLL from [ONNX Runtime’s pinned Dawn source](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/cmake/deps.txt). Install x64 AddressSanitizer for heap counts.

## Ultralytics measurements

- Identical ONNX bytes and inputs in separate processes. Helpers use eight person crops and bus photo signs.
- ONNX Runtime 1.31.0 CPU reference. Retry mismatches without graph optimizations. WebGPU disables CPU fallback except where archived results specify it.
- `cold-load` and `cold-memory` verify writes to fresh NVIDIA shader caches. The OS file cache persists.
