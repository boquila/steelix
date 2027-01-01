# Ultralytics ONNX study

[Results](../../docs/ultralytics.md) · [BoquilaHub](../../docs/hub.md) · [File hashes](models.sha256)

## Redraw without inference

**Redraw all published plots from saved measurements.** Run this command from the repository root.

```sh
uv run tools/plot_bench.py
```

[uv](https://docs.astral.sh/uv/) sets up the plotting packages on the first run. Add `--check` to verify the saved plots without changing them. Once cached, `uv run --offline tools/plot_bench.py` works without a network connection, GPU, model files or benchmark executables.

If you already have NumPy, Matplotlib and Pillow, `python tools/plot_bench.py` works too. With just Pillow installed, use `python tools/plot_bench.py --check` for verification.

The plots use three CUDA archives. A case is one model and batch size in a study.

| Study | Saved measurements |
| --- | --- |
| BoquilaHub, point clouds, Other and Ultralytics | [Steelix CUDA](../../docs/steelix-cuda.json.gz) and [ONNX Runtime CUDA](../../docs/ort-cuda.json.gz) for 520 cases |
| Five README models | [Both CUDA backends](../../docs/cuda-five.json.gz) for 15 cases |

Keep the original dates, revisions, file hashes and output differences. A chart change never requires new measurements.

## Reproduce both studies

**Use the native [steelix-bench executable](https://github.com/boquila/steelix/tree/steelix-bench) for new measurements.** It saves each verified pass automatically. Keep the report and cache together and repeat the same command after an interruption. Only the unfinished pass may need to run again.

Preview the required files with `--plan` before timing a model.

```sh
./steelix-bench --study ultralytics --models yolo26n-seg --batches 1 4 8 --backend steelix-cuda --plan
```

Use a verified cache or supply a model mirror with `--base-url`. For a missing measurement, remove `--plan` and choose a new report with `-o FILE`. Keep local study files in `.steelix-local/data/`, outside Cargo's `target/` directory.

### BoquilaHub

Use `--study hub` for direct downloads or `--study clouds` for prepared point clouds. See the [model and input manifest](../study.json) and [output checks](../../docs/hub.md).

### Match the graphics API

Compare Steelix WGPU and ONNX Runtime WebGPU on Vulkan. Keep Windows Direct3D 12 results separate. Before reusing a comparison, check the exact ONNX model, inputs, host, driver and timing settings. Preserve and report any mismatch.

### ONNX Runtime CUDA

Reuse the saved ONNX Runtime CUDA and ONNX Runtime WebGPU (Vulkan) results. Collect those measurements only for new models. If Steelix CUDA is missing, select `--backend steelix-cuda`. The executable checks answers against ONNX Runtime CPU and times only Steelix CUDA.

ONNX Runtime CUDA used default settings, which allow lower-precision TF32 arithmetic and can assign some operations to the CPU. Review output differences and CPU work alongside speed.

## Ultralytics coverage

Every [app download](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/src/download.rs) plus RT-DETR L and X.

| Models | Timing | Image API |
| --- | --- | --- |
| YOLOv8, YOLO11, YOLO26 | Fixed batch exports | Released ONNX |
| RT-DETR | Fixed batch exports | Batch 1 export |
| Tracking and text | Released dynamic ONNX | Separate feature, text and orientation checks |

## Ultralytics measurements

- Identical ONNX bytes and inputs in separate processes. Helpers use eight person crops and bus photo signs.
- ONNX Runtime 1.31.0 CPU reference. Retry mismatches without graph optimizations. WebGPU disables CPU fallback except where archived results specify it.
- `cold-load` and `cold-memory` verify writes to fresh NVIDIA shader caches. The OS file cache persists.

<details>
<summary>Developer checks, exports and adapter setup</summary>

These local checks are separate from collecting the published study.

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

### Build Dawn

Run `python tools/ultralytics/dawn.py` in an x64 MSVC developer shell with CMake, Ninja, Git and Jinja2. It builds a separate Vulkan DLL from [ONNX Runtime’s pinned Dawn source](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/cmake/deps.txt). Install x64 AddressSanitizer for heap counts.

</details>
