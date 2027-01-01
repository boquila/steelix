# BoquilaHub · 54 ONNX models

- **Steelix CPU** led ONNX Runtime CPU in 162/162 paired cases.
- **Steelix WGPU (Vulkan)** led ONNX Runtime WebGPU (Vulkan) in 144/144 paired cases. 18 unavailable.
- **Steelix CUDA** had lower median latency than ONNX Runtime CUDA in 160/162 cases, timed separately. **Both runtimes passed output checks in 10/162.**

Each case is one model and batch size. Both runtimes used identical graphs and inputs on the same PC. A paired lead requires passing checks, a faster result every trial and at least 1.10× median speedup. [Setup and raw data](#setup-and-data)

Both runtimes exceeded tolerance on CAI UK YOLO10x, CAI UK YOLO26x. On four photos, CPU and Vulkan agreed on detections scoring ≥0.001. ONNX Runtime CPU optimizations also shifted lower scores.

Steelix CUDA flagged 8 cases and ONNX Runtime CUDA flagged 152. ONNX Runtime CUDA used CPU operations in 58 cases. ONNX Runtime CUDA was faster on dinov3-vitl16 (batches 4, 8).

**Warm time per input** · [Batch 2](assets/hub-batch-2.png) · [Batch 4](assets/hub-batch-4.png) · [Batch 8](assets/hub-batch-8.png)

**CUDA speed, memory and checks** · [Batch 1](assets/hub-cuda-details-1.svg) · [Batch 2](assets/hub-cuda-details-2.svg) · [Batch 4](assets/hub-cuda-details-4.svg) · [Batch 8](assets/hub-cuda-details-8.svg)

![Median time per input on CPU, Vulkan and CUDA at batch 1. Lower is better.](assets/hub-batch-1.png)

## Batching

Throughput gains compare each runtime with its own batch 1. Timings include every input, even when the runtime splits a batch (†).

Steelix ran whole batches on CPU and Vulkan. ONNX Runtime processed 23 fixed-size models one input at a time. ONNX Runtime retried OWL one input at a time after a batch error. Steelix gained more from batching in 39/78 CPU and Vulkan comparisons.

Steelix CUDA split 16 batches and ONNX Runtime CUDA split 72. Of 10 pairs passing both checks, 4 ran whole batches without CPU operations.

![Throughput relative to batch 1. Higher is better.](assets/hub-batching.png)

## Point clouds · 18 models at batch 1

- **ONNX Runtime WebGPU/Vulkan and ONNX Runtime WebGPU/D3D12 unavailable in GPU-only runs** on 18 models.

Steelix CUDA flagged 0 models. ONNX Runtime CUDA flagged 16 and used CPU operations on 18.

![Throughput, load, first result and warm time](assets/hub-profiles-speed.png)

Both p95 and p99 measure the slowest call in each trial.

![Warm latency per scan. Lower is better.](assets/hub-profiles-latency.png)

[Peak RAM and video memory](assets/hub-profiles-memory.png) · [Rust allocations](assets/hub-profiles-allocations.png) · [Windows heap](assets/hub-profiles-heap.png) · [Output checks](assets/hub-profiles-errors.png)

Memory and allocation counts use separate 5-call passes. Rust and Windows heap counts overlap.

[Earlier mixed CPU and GPU comparison](https://github.com/boquila/steelix/blob/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/hub.md) · [Earlier timings](https://raw.githubusercontent.com/boquila/steelix/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/assets/hub-profiles-speed.png)

## Setup and data

AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads · NVIDIA GeForce RTX 5080 · NVIDIA driver 610.88 · Windows-11-10.0.26300-SP0

- [CPU and Vulkan trials](hub-results.json) · ONNX Runtime rel-1.31.0 · [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) · 5 trials of 5 calls after 2 warm-ups.
- [Point cloud trials](hub-profiles.json) · Steelix CPU and WGPU `6beae006f9a6` · 3 trials of 10 calls after 2 warm-ups · [CSV](hub-profiles.csv) · [Losses, ties and gaps](hub-profiles-audit.csv)
- [Steelix CUDA](steelix-cuda.json.gz) · 1 Jan 2027 · [ONNX Runtime CUDA](ort-cuda.json.gz) · 30 Dec 2026 · [CUDA CSV](cuda-measurements.csv.gz) · [Run history](cuda-study.md)

[Models and inputs](../tools/study.json) · [Standalone benchmark](https://github.com/boquila/steelix/tree/steelix-bench) · Redraw with `uv run tools/plot_bench.py`.

<details>
<summary>Timing and output checks</summary>

Warm time is the median of trial medians, from prepared inputs to readable outputs. Ratios above 1× favor Steelix. GPU timings include any CPU work.

An asterisk marks a difference from ONNX Runtime CPU. Names, shapes, integers and masks must match exactly. Float tolerance is `0.0001 × (1 + abs(reference))`. The paired batch reference was 1.27.0. Separate CUDA builds used the same timing settings. Their CPU references from 1.27.0 and 1.31.0 agreed within tolerance. The species sample also appeared in training.

</details>
