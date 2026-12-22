# Ultralytics ONNX study

[Plots and measurements](../../docs/ultralytics.md) · [BoquilaHub study](../../docs/hub.md) · [Pinned files](models.sha256)

The study covers every ONNX model the [pinned application downloads](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/src/download.rs) and both RT-DETR exports.

| Model family | Timing graph | Image API check |
| --- | --- | --- |
| YOLOv8, YOLO11 and YOLO26 | Exported at each batch size | Released ONNX |
| RT-DETR L and X | Exported at each batch size | Batch 1 export |
| Tracking and text helpers | Released ONNX with a variable input shape | Separate feature, text and orientation checks |

## Reproduce both studies

| Step | Run from the Steelix root |
| --- | --- |
| Download and export | `python tools/ultralytics/prepare.py` |
| Build Dawn for Vulkan | `python tools/ultralytics/dawn.py` |
| Compare the image API | `python tools/ultralytics/verify_app.py --build` |
| Measure with a shared shader cache | `python tools/ultralytics/benchmark.py --build --passes verify timing memory allocations heap` |
| Measure first use on Vulkan | `python tools/ultralytics/benchmark.py --passes cold-load cold-memory` |
| Measure BoquilaHub with those binaries | `python tools/study.py`, then `python tools/benchmark_models.py study --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll` |
| Plot BoquilaHub | `python tools/study_report.py` |
| Plot the complete studies | `python tools/ultralytics/report.py --collect target/ultralytics/results` |
| List losses and output differences | `python tools/ultralytics/report.py --gate` |

Run the two measurements separately with the same binaries and output directory. Output differences (`DIFF`) make the first command exit with status 1. Keep them and run the second command too. Resolve any `ERROR` entries before reporting.

To resume, repeat the interrupted command with `--resume` and omit `--build`. Keep the same binaries and output directory. Both runtimes repeat the affected pass if a trial or memory sample is missing. The combined report checks that both studies used the same host and executables by default.

To keep the published BoquilaHub results, skip the two BoquilaHub steps and add `--hub-snapshot` to `--collect`. This requires matching BoquilaHub and five-model executable hashes, plus the same PC, drivers, ONNX Runtime release and Vulkan library as the new study. The archive pins the exact Hub trials. The combined plot labels both revisions and keeps each speedup within its original pair of runs.

For one model, add `--models yolo26n-seg --batches 1` to the download, image API and both measurement steps. Use separate outputs to preserve the full study.

| Step | Additional option |
| --- | --- |
| Compare the image API | `--output target/ultralytics/yolo26n-seg-app.jsonl` |
| Both measurements | `--output target/ultralytics/yolo26n-seg-results` |

## Try one change

After preparing the assets, pick a graph. Add `--backend cpu` or `--backend wgpu` to check just one backend.

| Model source | Run from the Steelix root |
| --- | --- |
| Ultralytics export | `python tools/quick.py yolo26n-seg --study ultralytics --batch 8` |
| BoquilaHub graph | `python tools/quick.py dinov3-vitl16 --study hub` |
| Five-model README | `python tools/quick.py yolo26n-seg --batches 1 4 8` |

`--dir PATH` also selects Ultralytics and uses that asset directory.

Cargo builds the incremental Steelix runner once for all requested batch sizes. The checks run in sequence. For shared model names, choose `--study suite` for the README samples or `--study hub` for seeded random inputs.

Python runs ONNX Runtime CPU only for missing answers. The cache in `target/quick` checks the graph, inputs, thread count and ONNX Runtime build. Published runs bypass it.

## Try the adapter

The image API check [patches](steelix.patch) a local copy of [Ultralytics Inference 0.0.71](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) ([AGPL-3.0](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/LICENSE)) in `target/ultralytics/adapter`. Enable its `steelix` feature, pick `Device::SteelixCpu` or `Device::SteelixWgpu` and keep using [`predict_batch`](verify.rs).

```rust
use ultralytics_inference::{Device, InferenceConfig, YOLOModel};

let config = InferenceConfig::default()
    .with_device(Device::SteelixWgpu)
    .with_batch(4);
let mut model = YOLOModel::load_with_config("target/ultralytics/models/yolo26n-seg.onnx", config)?;
```

For a dynamic batch, omit `with_batch` to run the whole request together. If requests usually have the same size, set it up front to reuse the compiled session and input buffer. Changing the input shape rebuilds them.

## Reproduce the exports

Use Python 3.11 with Ultralytics 8.4.208, PyTorch 2.11.0, ONNX 1.24.0 and onnxslim 0.1.101. Each batch size gets its own static FP32 ONNX file. The exporter checks the output shapes against the [released graphs](https://github.com/ultralytics/assets/releases/tag/v8.4.0). RT-DETR ships as weights only. [File hashes](models.sha256) pin the inputs. Each export also records its own hash because the ONNX metadata includes a timestamp.

## Match the graphics API

Ultralytics and BoquilaHub compare Steelix WGPU with ONNX Runtime WebGPU on Vulkan.

### Five-model README comparison

The [five-model study](../../docs/performance-comparison.md) also tests the packaged Direct3D 12 backend.

| Goal | Command from the repository root |
| --- | --- |
| Compare on Vulkan locally in `target/benchmark/report/` | `python tools/benchmark_performance.py --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll` |
| Publish the final README comparison on Windows | Repeat the Vulkan command with `--windows-control` |

Prepare the [five-model inputs](../../docs/performance-comparison.md#reproduce) first. Use [Dawn](https://dawn.googlesource.com/dawn/+/refs/heads/main/README.md) to run ONNX Runtime WebGPU on either graphics API.

| Plot label | What runs |
| --- | --- |
| Steelix WGPU/Vulkan | Steelix with WGPU on Vulkan |
| ORT WebGPU/Vulkan | ONNX Runtime with the Vulkan build of Dawn |
| ORT WebGPU/D3D12 | The same executable with packaged Dawn on [Direct3D 12](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/onnxruntime/core/providers/webgpu/webgpu_context.h#L177-L189), the default in this Windows package |

**Gain** compares Steelix with the faster ONNX Runtime median throughput for each model and batch. The three graphics paths take turns going first. CPU runs once per runtime in each trial. The audit scores both graphics comparisons separately, including startup, memory, allocations and batching. In the raw JSON, `windows_webgpu` holds the extra trials and output checks. The CSV and JSON identify WebGPU trials and the JSON identifies output checks by `webgpu_api`. A local comparison leaves `docs/` untouched. The final Windows audit requires both paths.

### Redraw without inference

| Saved measurements | Command from the repository root |
| --- | --- |
| Five-model README | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| BoquilaHub | `python tools/study_report.py --render` |
| Ultralytics preview | `python tools/ultralytics/preview.py` |

### Build Dawn

Use an x64 MSVC developer shell with CMake, Ninja, Git and Jinja2. The Windows ONNX Runtime package uses Dawn with Direct3D 12. The script builds a separate Vulkan DLL from [ONNX Runtime’s pinned Dawn source](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/cmake/deps.txt). It leaves the packaged DLL intact.

Use the same library for the [detailed benchmarks](../../docs/performance-comparison.md) and the [BoquilaHub study](../../docs/hub.md) by adding `--dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll` to both benchmark commands.

## What runs

| Check | Scope |
| --- | --- |
| App | Two isolated copies of [Ultralytics Inference](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83). The [adapter](steelix.patch) adds `steelix-cpu` and `steelix-wgpu` to the second copy. Both use `YOLOModel::predict_batch` and the same JPEGs. Add `--rect` to test mixed image sizes without setting a batch size. |
| Runtime | The same ONNX file and preprocessed inputs in separate processes. Each result is readable on the host. Timings exclude image decoding, resizing, drawing and file export. |
| Helpers | Re-identification uses eight person crops. Text recognition and orientation use signs from the bus image. |
| Accuracy | All outputs against ONNX Runtime CPU. WebGPU traces separate compute, copies and fallback. Raw differences trigger a CPU control using the same binary and threads with graph optimizations disabled. The driver reports strict mismatches with a nonzero exit after finishing the sweep. |
| Measurement | Start each build with a fresh output directory. `--resume` reuses complete passes in the original order. Validation always reruns when selected. Omitting `--passes` interleaves all seven passes per model and batch. |
| First use | The Vulkan passes `cold-load` and `cold-memory` give each process an empty NVIDIA shader cache. The test verifies driver writes. The OS file cache stays intact. |

The runtime harness needs NumPy, OpenCV, Python ONNX Runtime and Rust. Plotting also needs Matplotlib. The Windows heap pass needs the x64 MSVC AddressSanitizer component. The Rust benchmark uses ONNX Runtime 1.31.0 for every baseline and control. The Ultralytics runner records the Python package version. BoquilaHub also uses it for CPU references and detector checks.
