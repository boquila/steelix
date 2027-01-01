# Ultralytics · Switching ONNX runtimes

**Steelix processed more inputs per second than ONNX Runtime in 989 of 990 comparisons** across CPU, Vulkan and CUDA. Some predictions changed. Only **14 of 330** CUDA cases passed both [output checks](#output-checks).

ONNX Runtime CUDA was faster on `yolov8m-pose` batch 1. Trial ranges overlapped. Both outputs were flagged.

[All 110 models](assets/ultralytics-all.svg?raw=1) · [By task](#find-a-model) · [All metrics](#all-metrics) · [Raw data](#raw-data)

[![Inputs per second, warm latency and gain by batch](assets/ultralytics-overview.png)](assets/ultralytics-overview.png)

## Test setup

Both runtimes used the same 32-bit ONNX files and photos. Each case tests one model at batch 1, 4 or 8.

Windows · AMD Ryzen 9 9950X3D 16-Core Processor · 8 CPU threads · NVIDIA GeForce RTX 5080 · driver 610.88 · ONNX Runtime 1.31.0.

On Vulkan, Steelix used WGPU and ONNX Runtime used WebGPU. WebGPU used CPU operations in 150 cases. ONNX Runtime CUDA used CPU operations in 54 cases. Both CUDA runtimes ran whole batches. Plots include flagged timings.

## Output checks

Steelix CUDA flagged 112 cases against ONNX Runtime CPU 1.31.0. ONNX Runtime CUDA flagged 316 against archived CPU 1.27.0 answers. The CPU references differed beyond tolerance for RT-DETR-X at batches 4 and 8.

Flags mark a value outside tolerance or a changed prediction, even one pixel. **Low scores** means all detections scoring ≥0.001 matched and a CPU control confirmed variation below that threshold.

[![Outputs compared with ONNX Runtime CPU](assets/ultralytics-accuracy.png)](assets/ultralytics-accuracy.png)

Steelix CPU and WGPU passed all 552 [application checks](../tools/ultralytics/compare.py) against [Ultralytics](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) on 92 models. These checks excluded CUDA.

## Startup and slower calls

**First** includes loading. **Warm** is the median after warm-up. Only Vulkan tested reusable (**Shared**) and fresh (**Empty**) shader caches. With an empty cache, Steelix WGPU loaded more slowly but returned its first prediction sooner. It usually used more RAM.

[![Load, first and warm times in milliseconds](assets/ultralytics-load.png)](assets/ultralytics-load.png)

**p95** and **p99** are calls 95 and 99 of 100 pooled across five trials, fastest first.

[![Mean, median, p95 and p99 milliseconds per batch](assets/ultralytics-latency.png)](assets/ultralytics-latency.png)

## All metrics

[![Wins, ties and missing results by metric](assets/ultralytics-metrics.png)](assets/ultralytics-metrics.png)

[Batching gains](assets/ultralytics-batching.png) compare each runtime with its own batch 1. [Peak RAM](assets/ultralytics-memory.png) includes startup. Sampling GPU memory every 5 ms can miss brief peaks.

[Rust and Windows heap counts](assets/ultralytics-allocations.png) overlap. For ONNX Runtime, Rust counts only the benchmark wrapper. The Windows counter can miss driver allocations.

[Compare with BoquilaHub](assets/ultralytics-studies.png) · **Joint** means one call per batch. **ORT serial** means ONNX Runtime processed one input at a time. Timings cover the whole request. The BoquilaHub CPU and Vulkan tests used [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a).

## Find a model

| Task | Inputs/s | ms/batch |
| --- | --- | --- |
| Detection | [Rate](assets/ultralytics-detect.png) | [Latency](assets/ultralytics-detect-tails.png) |
| Instance masks | [Rate](assets/ultralytics-segment.png) | [Latency](assets/ultralytics-segment-tails.png) |
| Pose | [Rate](assets/ultralytics-pose.png) | [Latency](assets/ultralytics-pose-tails.png) |
| Classification | [Rate](assets/ultralytics-classify.png) | [Latency](assets/ultralytics-classify-tails.png) |
| Rotated boxes & text | [Rate](assets/ultralytics-obb.png) | [Latency](assets/ultralytics-obb-tails.png) |
| Semantic masks | [Rate](assets/ultralytics-semantic.png) | [Latency](assets/ultralytics-semantic-tails.png) |
| Depth | [Rate](assets/ultralytics-depth.png) | [Latency](assets/ultralytics-depth-tails.png) |
| Re-identification | [Rate](assets/ultralytics-reid.png) | [Latency](assets/ultralytics-reid-tails.png) |
| Read text | [Rate](assets/ultralytics-recognition.png) | [Latency](assets/ultralytics-recognition-tails.png) |
| Text orientation | [Rate](assets/ultralytics-orientation.png) | [Latency](assets/ultralytics-orientation-tails.png) |

## Raw data

- [CPU and Vulkan CSV](ultralytics.csv) · [Trials](ultralytics.json.gz) · [Steelix `825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8).
- [CUDA CSV](cuda-measurements.csv.gz) · Filter to `ultralytics`. [ONNX Runtime CUDA](ort-cuda.json.gz) ran on 30 December 2026 with defaults allowing lower-precision TF32. [Steelix CUDA](steelix-cuda.json.gz) ran separately on 1 January 2027 with [build `ee897c7`](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d).

<details>
<summary>Timing and averages</summary>

Each trial used a fresh process, three warm-ups and 20 timed calls. Paired trials alternated order. Throughput includes output transfers and excludes loading and photo preparation. Memory, Rust and Windows AddressSanitizer heap counts used separate ten-call passes.

Timings use trial medians except for pooled p95 and p99. Task averages use geometric means for speed and time, arithmetic means for memory and allocations.

</details>

Redraw from saved measurements with `uv run tools/plot_bench.py`.
