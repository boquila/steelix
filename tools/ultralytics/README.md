# Ultralytics ONNX study

**Use the standalone [steelix-bench executable](https://github.com/boquila/steelix/blob/steelix-bench/README.md) to collect new measurements.** Redrawing the plots uses saved results and needs no GPU or model files.

[Ultralytics results](../../docs/ultralytics.md) · [BoquilaHub](../../docs/hub.md) · [Other models](../../docs/other.md) · [Five-model comparison](../../docs/performance-comparison.md)

## Redraw without inference

From the repository root, regenerate the four reports, their plots and the [CUDA CSV](../../docs/cuda-measurements.csv.gz).

```sh
uv run tools/plot_bench.py
```

[uv](https://docs.astral.sh/uv/) installs the plotting dependencies on first use. Add `--check` to verify the saved reports and plots without writing files.

### Raw measurements

Each case is one model and batch size in a study. The CUDA runs used the same models and inputs on separate dates. The archives preserve revisions, file hashes and output checks.

| Study | CUDA trials | CPU and graphics trials |
| --- | --- | --- |
| Ultralytics, BoquilaHub, point clouds and Other | [Steelix CUDA](../../docs/steelix-cuda.json.gz) and [ONNX Runtime CUDA](../../docs/ort-cuda.json.gz) for 520 cases | [Ultralytics](../../docs/ultralytics.json.gz) · [Hub](../../docs/hub-results.json) · [Point clouds](../../docs/hub-profiles.json) · [Other](../../docs/other.json.gz) |
| Five README models | [Both CUDA backends](../../docs/cuda-five.json.gz) for 15 cases | [Five-model trials](../../docs/performance-comparison.json) |

## Reproduce both studies

From the extracted benchmark folder, preview the files needed for a Steelix CUDA run.

```sh
./steelix-bench --study ultralytics --models yolo26n-seg --batches 1 4 8 --backend steelix-cuda --plan
```

The executable downloads missing files from [boquila/steelix](https://huggingface.co/boquila/steelix). Replace `--plan` with `--check-cache` to verify local files or `--prepare-only` to fetch them without inference. To collect a missing measurement, use `-o steelix-cuda.json` instead. The executable checks answers against ONNX Runtime CPU and times only the selected backend.

**To resume, repeat the same command.** Keep the report and cache together. The executable saves each verified pass, so only an unfinished pass may need to run again.

### BoquilaHub

Use `--boquilahub` for the Hub models or `--clouds` for point clouds. See the [models and inputs](../study.json) and [output checks](../../docs/hub.md).

### Match the graphics API

Compare Steelix WGPU and ONNX Runtime WebGPU on Vulkan. Keep Windows Direct3D 12 measurements separate. Before reusing results, verify the ONNX file, inputs, host, driver and timing settings. Preserve the originals and report any mismatch.

### ONNX Runtime CUDA

Reuse existing ONNX Runtime CUDA and ONNX Runtime WebGPU (Vulkan) trials. Collect these measurements only for new models. ONNX Runtime CUDA allows lower-precision TF32 arithmetic by default and can run some operations on the CPU. Review output differences and CPU work alongside speed.

### Compare selected models

Download the [interactive CUDA report](../../docs/cuda-study.html) and open it locally to filter the [520 cases](../../docs/cuda-study.md) by model, batch size or output checks. The [five-model comparison](../../docs/performance-comparison.md) covers the other 15 cases.

## Ultralytics coverage

The study covers all [app downloads](https://github.com/ultralytics/inference/blob/8dae36952d506a974f9b4def561de247bb23df83/src/download.rs) plus RT-DETR L and X. See the [file hashes](models.sha256) and [photo inputs](cases.py).

| Models | Timing | Image API |
| --- | --- | --- |
| YOLOv8, YOLO11, YOLO26 | Fixed batch exports | Released ONNX |
| RT-DETR | Fixed batch exports | Batch 1 export |
| Tracking and text | Released dynamic ONNX | Separate feature, text and orientation checks |

<details>
<summary>Developer references</summary>

### Check one image on CUDA

For a single image, select `--batches 1` and `--backend steelix-cuda steelix-vulkan` on the same NVIDIA GPU. Compare the [saved detector checks](../../docs/cuda-detectors.json) with the [accuracy rules](accuracy.py).

### Try one change

Choose the affected model and batch sizes from the [coverage guide](../../docs/model-coverage.md). Keep local inputs and results in `.steelix-local/data/`, outside Cargo’s `target/` directory.

### Try the adapter

The [adapter patch](steelix.patch) adds `Device::SteelixCpu` and `Device::SteelixWgpu` to [Ultralytics Inference 0.0.71](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83). See the [Rust batch example](verify.rs).

### Reproduce the exports

The [exporter](prepare.py) used Ultralytics 8.4.208, PyTorch 2.11.0, ONNX 1.24.0 and onnxslim 0.1.101. It checks shapes against [released graphs](https://github.com/ultralytics/assets/releases/tag/v8.4.0). Export timestamps can change file hashes.

### Build Dawn

For a custom Vulkan build, see the [Dawn build script](dawn.py) and [ONNX Runtime’s pinned source](https://github.com/microsoft/onnxruntime/blob/402979ac1bef89dcd55add41eaa7277c407599eb/cmake/deps.txt).

</details>
