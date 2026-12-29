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

From the repository root, use Rust, [Python dependencies](#reproduce-the-exports), NumPy, OpenCV, Python ONNX Runtime, Matplotlib and [MSVC](#build-dawn). Start each build in a fresh output directory.

```sh
python tools/ultralytics/prepare.py
python tools/ultralytics/dawn.py
python tools/ultralytics/verify_app.py --build
python tools/ultralytics/benchmark.py --build --passes verify timing memory allocations heap
python tools/ultralytics/benchmark.py --passes cold-load cold-memory
```

Keep the same binaries and directory. `DIFF` causes exit 1 after the sweep. Retain differences and continue with the empty-cache run. Fix any `ERROR` before publishing. Resume with `--resume` and omit `--build`. Verification reruns when selected. Incomplete passes repeat for both runtimes.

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
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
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

Read the [seven README series](../../docs/performance-comparison.md) with Python 3.11 or later and NumPy. This requires no build, model files or GPU. Use any of `yolo26n-seg`, `SpeciesNetv4.0.0a`, `dinov3-vits16`, `perch-v2` and `embeddinggemma-300m`. The default is batch 1.

```sh
python tools/iterate.py yolo26n-seg perch-v2 --saved --batches 1 4 8
```

`DIFF` means an output exceeded the ONNX Runtime CPU reference limits. These rates stay visible. The command writes the selected results, original dates and revisions to `.steelix-local/data/iterations/latest.csv`.

For a new Steelix build, pass models from any prepared study. CUDA is the default. Use `--backend wgpu` or `--backend cpu` to change it, and `--study` to resolve shared model names.

```sh
python tools/iterate.py yolo26n-seg perch-v2 --backend cuda --batches 1 4 8
```

- Pass `--runner PATH` to use an existing executable and skip Cargo. `--backend ort-cuda` uses an existing [ONNX Runtime CUDA runner](#onnx-runtime-cuda) for the five README models. It records timings, output checks and operator placement.
- Steelix times three trials of 100 calls after ten warm-ups. It checks outputs and peak memory in a separate pass. Add `--allocations` for a separate Rust allocation build. Use `--runs` and `--repeats` for shorter development runs.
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

[Build Dawn](#build-dawn). For the README, [prepare inputs](../../docs/performance-comparison.md#reproduce). [Other](../../docs/other.md) needs FFmpeg and downloads its own inputs.

```sh
# README
python tools/benchmark_performance.py --dawn-vulkan .steelix-local/data/ultralytics/dawn/build/webgpu_dawn.dll

# Add the optional Steelix CUDA measurements
python tools/benchmark_performance.py --cuda --dawn-vulkan .steelix-local/data/ultralytics/dawn/build/webgpu_dawn.dll

# Other
python -m pip install numpy==2.4.4 onnx==1.22.0 onnxruntime==1.27.0 pillow==12.2.0 matplotlib==3.10.8 tokenizers==0.23.3
python tools/benchmark_performance.py --study other --dawn-vulkan .steelix-local/data/ultralytics/dawn/build/webgpu_dawn.dll
```

ONNX Runtime WebGPU uses default operator placement. Profiling is untimed. Other rechecks differences on CPU with optimizations disabled.

Add `--windows-control` to publish. The same ONNX Runtime executable also runs packaged Dawn on [Direct3D 12](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/onnxruntime/core/providers/webgpu/webgpu_context.h#L177-L189). Steelix WGPU and the two ONNX Runtime WebGPU paths rotate across trials. With `--cuda`, Steelix CUDA runs on the same GPU in a position that varies by trial and batch. Gains use the faster ONNX Runtime median throughput per model and batch. The audit scores each API (`windows_webgpu`, `webgpu_api` in JSON).

### ONNX Runtime CUDA

The README uses the default CUDA provider. The benchmark calls the native ONNX Runtime API with host inputs and outputs, eight CPU threads, no provider options, and normal CPU fallback. [TF32 is allowed by default](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32). Separate profiles check where the operators ran. Asterisks mark differences from the CPU reference. Those timings still count when selecting the fastest ONNX Runtime GPU backend.

To add this series, start with a six-backend study from the same host, graphs, driver and inputs. On Windows the original run needs both `--cuda` and `--windows-control`. Keep that GPU at CUDA device 0 and unset `NVIDIA_TF32_OVERRIDE` and `CUDA_LAUNCH_BLOCKING`. The **ONNX Runtime** runner needs its matching [CUDA and cuDNN libraries](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) on the library search path. The Windows study used the CUDA 13 build with cuDNN 9. Steelix CUDA only needs the NVIDIA driver.

```sh
python -m pip install psutil
cargo build --release --locked --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark --no-default-features --features ort-cuda --bin ort-bench
python tools/benchmark_ort_cuda.py --base .steelix-local/data/benchmark/measurements.json
python tools/benchmark_performance.py --render .steelix-local/data/benchmark/with-ort-cuda.json
```

By default the base is the checked-in study. Pass model names and `--batches 1 4 8` to fill selected gaps. The runner reuses matching batches from the local output or a complete published comparison. If a partial file contains different measurements, use a separate `--output` to preserve both. Render only after all five models are complete. The CUDA supplement changes the throughput overview only. The original paired comparisons and gates retain their own baselines.

### Redraw without inference

| Study | Command |
| --- | --- |
| Five models | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| Other | `python tools/benchmark_performance.py --study other --render docs/other.json.gz` |
| BoquilaHub | `python tools/study_report.py --render` |
| Ultralytics | `python tools/ultralytics/report.py` |

### Build Dawn

Run `python tools/ultralytics/dawn.py` in an x64 MSVC developer shell with CMake, Ninja, Git and Jinja2. It builds a separate Vulkan DLL from [ONNX Runtime’s pinned Dawn source](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/cmake/deps.txt). Install x64 AddressSanitizer for heap counts.

## Ultralytics measurements

- Identical ONNX bytes and inputs in separate processes. Helpers use eight person crops and bus photo signs.
- ONNX Runtime 1.31.0 CPU reference. Retry mismatches without graph optimizations. WebGPU disables CPU fallback except where archived results specify it.
- `cold-load` and `cold-memory` verify writes to fresh NVIDIA shader caches. The OS file cache persists.
