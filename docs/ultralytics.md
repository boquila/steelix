# Ultralytics · Switching ONNX runtimes

**Steelix CUDA processed more inputs per second in 329/330 cases. Only 14 passed both [output checks](#output-checks).** Each case pairs one model and batch size. The plots include flagged timings from separate CUDA runs.

ONNX Runtime CUDA was faster on `yolov8m-pose` batch 1. The trial ranges overlapped. Both runtimes flagged that case. ONNX Runtime CUDA used CPU operations in 54 cases. Both CUDA paths processed each batch in one call.

**Steelix led 660/660 CPU and Vulkan throughput comparisons.** Some [predictions differed](#output-checks).

Steelix WGPU vs ONNX Runtime WebGPU on Vulkan. WebGPU ran some operations on CPU.

[Vulkan with an empty shader cache](#all-metrics) · Steelix loaded slower and returned the first prediction sooner. Peak RAM was usually higher.

[All 110 models](assets/ultralytics-all.svg?raw=1) · [By task](#find-a-model) · [CUDA CSV](cuda-measurements.csv.gz) · [CPU and Vulkan CSV](ultralytics.csv) · [CPU and Vulkan trials](ultralytics.json.gz) · [Redraw](../tools/ultralytics/README.md#redraw-without-inference)

[![Inputs per second, warm latency and gain by batch](assets/ultralytics-overview.png)](assets/ultralytics-overview.png)

## Startup and slower calls

**First** includes loading. **Warm** is the median after warm-up.

[![Load, first and warm times in milliseconds](assets/ultralytics-load.png)](assets/ultralytics-load.png)

**p95** and **p99** are calls 95 and 99 of 100, fastest first. All backends pool the 20 timed calls from each of five trials.

[![Mean, median, p95 and p99 milliseconds per batch](assets/ultralytics-latency.png)](assets/ultralytics-latency.png)

## All metrics

On Vulkan, **Shared** can reuse GPU programs from validation. **Empty** starts with a fresh NVIDIA shader cache. CUDA had no empty-cache trials.

[![Wins, ties and missing results by metric](assets/ultralytics-metrics.png)](assets/ultralytics-metrics.png)

## Two case studies

The same models form each group on CPU, Vulkan and CUDA. In the **ORT serial** group, ONNX Runtime processed one input at a time. Steelix CUDA split some larger batches into groups of two or four. All timings cover the full request.

[![Throughput by batch strategy](assets/ultralytics-studies.png)](assets/ultralytics-studies.png)

CPU and Vulkan revisions · Ultralytics · Steelix [`825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8) · [BoquilaHub batch sweep](hub.md#batching) · [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a). Same PC, ONNX Runtime and Vulkan library. Gains compare runtimes within each study.

**Joint** runs one batch per call. **ORT serial** runs one input per call in some ONNX Runtime tests.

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

## Batching and memory

Scaling compares each runtime with its own batch 1.

[![Throughput gains at batches 4 and 8](assets/ultralytics-batching.png)](assets/ultralytics-batching.png)

[![Peak RAM and sampled VRAM in MiB](assets/ultralytics-memory.png)](assets/ultralytics-memory.png)

[![Rust and Windows heap requests and bytes per call](assets/ultralytics-allocations.png)](assets/ultralytics-allocations.png)

Rust and Windows AddressSanitizer heap counts overlap. Drivers may bypass the heap counter. For ONNX Runtime, Rust counts cover only the benchmark wrapper. The CSV files list ONNX Runtime memory pool activity separately.

## Output checks

[![Raw outputs vs ONNX Runtime CPU](assets/ultralytics-accuracy.png)](assets/ultralytics-accuracy.png)

**CUDA output flags** · Steelix CUDA flagged 112 cases and ONNX Runtime CUDA flagged 316. A flag (DIFF) means a value exceeded tolerance or a checked decision changed. Steelix used ONNX Runtime CPU 1.31.0 for reference answers. ONNX Runtime CUDA used the archived 1.27.0 CPU answers. The references themselves differed beyond tolerance for RT-DETR-X at batches 4 and 8.

**Application checks** · Steelix CPU and Steelix WGPU (Vulkan) passed all 552 untimed [prediction checks](../tools/ultralytics/compare.py). The [adapter](../tools/ultralytics/steelix.patch) and the [original app](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) used the same photos across 92 models.

<details>
<summary>Raw differences</summary>

| Label | Meaning |
| --- | --- |
| Within tolerance | Decisions match. Absolute and relative tolerances are 0.0001. |
| Low scores | Detections scoring ≥0.001 match. Disabling CPU optimizations also changed lower scores. |
| Reordered | Same detections, different order. |
| Raw difference | Values outside tolerance, possibly reordered. |
| Prediction Δ | Changed decision, even one pixel, or mismatched detection field at ≥0.001. |

</details>

<details>
<summary>Method</summary>

**Separate CUDA runs** · [ONNX Runtime CUDA](ort-cuda.json.gz) 1.31.0 ran on 30 December 2026 with defaults that allow lower-precision TF32 arithmetic. [Steelix CUDA](steelix-cuda.json.gz) ran on 1 January 2027 using the standalone benchmark’s CUDA feature build [`ee897c7`](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d). Both used the same model files, inputs, RTX 5080 and driver 610.88.

- CPU and Vulkan runs · Windows · AMD Ryzen 9 9950X3D 16-Core Processor · NVIDIA GeForce RTX 5080 (Vulkan HAL) · 8 CPU threads · ONNX Runtime `rel-1.31.0`
- Identical FP32 graphs and inputs. Timing includes transfers to host memory. Loading, preprocessing, drawing and profiling excluded.
- CPU and Vulkan · Five alternating trials in fresh processes. Each CUDA runtime also used five fresh processes. Each Ultralytics trial uses 3 warm-ups and 20 [photo batches](../tools/ultralytics/cases.py). The BoquilaHub sweep uses 2 warm-ups and 5 [seeded batches](../tools/benchmark_models.py), with separate detector photos.
- Median across trials except pooled p95 and p99. Task means are geometric for rates and times, arithmetic for memory and allocations. Averages require complete groups.
- Vulkan ran Shared first. Empty used three launches for median startup and a fourth for memory. Windows may cache model files throughout.
- Separate 10-call memory, Rust and heap passes. Peak RAM includes startup. DXGI samples process VRAM every ~5 ms and at exit. Brief peaks can be missed.
- Count CPU and Vulkan outcomes on one runtime’s CSV rows. Filter the CUDA CSV to the Ultralytics study for this report.

Redraw the saved plots with `python tools/plot_bench.py`. For new measurements, use [steelix-bench](../tools/ultralytics/README.md#reproduce-both-studies) with `--study ultralytics`.

</details>
