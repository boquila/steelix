# Ultralytics ONNX study

[Results](../../docs/ultralytics.md) · [BoquilaHub](../../docs/hub.md) · [File hashes](models.sha256)

Every [app download](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/src/download.rs) plus RT-DETR L and X.

| Models | Timing | Image API |
| --- | --- | --- |
| YOLOv8, YOLO11, YOLO26 | Fixed batch exports | Released ONNX |
| RT-DETR | Fixed batch exports | Batch 1 export |
| Tracking and text | Released dynamic ONNX | Separate feature, text and orientation checks |

## Reproduce both studies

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
python tools/ultralytics/report.py --collect target/ultralytics/results
python tools/ultralytics/report.py --gate
```

For one model, add `--models yolo26n-seg --batches 1` to preparation, verification and both benchmarks. Use separate outputs.

| Command | Option |
| --- | --- |
| `verify_app.py` | `--output target/ultralytics/yolo26n-seg-app.jsonl` |
| `benchmark.py` | `--output target/ultralytics/yolo26n-seg-results` |

## BoquilaHub

Install the [benchmark dependencies](../../docs/performance-comparison.md#reproduce). Place local [ONNX files and samples](../study.json) in `target/study/models`, preserving `samples/`. For a standalone run, [build Dawn](#build-dawn) and the benchmark binaries first.

```sh
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
python tools/study.py
python tools/benchmark_models.py study --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll
python tools/point_clouds.py --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll --windows-control
python tools/study_report.py --profiles target/clouds/measurements.json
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

One build per command. Use `--backend cpu` or `--backend wgpu`, or `--dir PATH` for local inputs. Only quick checks reuse ONNX Runtime CPU answers in `target/quick`.

## Try the adapter

`verify_app.py` compares identical JPEGs in [Ultralytics Inference 0.0.71](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) ([AGPL-3.0](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/LICENSE)) and a [patched copy](steelix.patch) in `target/ultralytics/adapter`. Enable `steelix` and use [`predict_batch`](verify.rs) with `Device::SteelixCpu` or `Device::SteelixWgpu`.

```rust
use ultralytics_inference::{Device, InferenceConfig, YOLOModel};

let config = InferenceConfig::default()
    .with_device(Device::SteelixWgpu)
    .with_batch(4);
let mut model = YOLOModel::load_with_config("target/ultralytics/models/yolo26n-seg.onnx", config)?;
```

Omit `with_batch` for dynamic requests. Shape changes rebuild the session and buffer. Test mixed sizes with `--rect`.

## Reproduce the exports

Python 3.11 · Ultralytics 8.4.208 · PyTorch 2.11.0 · ONNX 1.24.0 · onnxslim 0.1.101

The exporter checks FP32 output shapes against [released graphs](https://github.com/ultralytics/assets/releases/tag/v8.4.0) where available. Timestamps change export hashes, so each export records its own.

## Match the graphics API

Steelix WGPU and ONNX Runtime WebGPU use Vulkan.

### README and Other models

[Build Dawn](#build-dawn) and [prepare README inputs](../../docs/performance-comparison.md#reproduce). The [Other study](../../docs/other.md) downloads its inputs and needs FFmpeg plus these Python packages.

```sh
python -m pip install numpy==2.4.4 onnx==1.22.0 onnxruntime==1.27.0 pillow==12.2.0 matplotlib==3.10.8 tokenizers==0.23.3
python tools/benchmark_performance.py --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll
python tools/benchmark_performance.py --study other --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll
```

Both use WebGPU’s default operator placement. Profiling runs outside timing. For differences in Other, the CPU check also runs with graph optimizations disabled.

Add `--windows-control` for final publication. The same ONNX Runtime executable also uses packaged Dawn on [Direct3D 12](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/onnxruntime/core/providers/webgpu/webgpu_context.h#L177-L189). All three GPU paths rotate. Gains use the faster ONNX Runtime median throughput per model and batch. The audit scores both APIs separately. See `windows_webgpu` and `webgpu_api` in the raw JSON.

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
- ONNX Runtime 1.31.0 CPU reference. Repeat mismatches with graph optimizations disabled. Ultralytics WebGPU runs disable CPU fallback. Archived comparisons include it where used.
- `cold-load` and `cold-memory` verify writes to fresh NVIDIA shader caches. The OS file cache persists.
