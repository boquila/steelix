# Switching from ONNX Runtime to Steelix

**Steelix processed more inputs per second than ONNX Runtime in 15/15 CPU cases, 15/15 WGPU cases and 15/15 CUDA cases.** Each Steelix GPU result is compared with the fastest ONNX Runtime GPU backend for that model and batch. ONNX Runtime CUDA was its fastest option in 11/15 cases.

Steelix CUDA passed 15/15 [output checks](#output-differences). ONNX Runtime CUDA exceeded the CPU reference limits in 15/15 cases. It used CPU operations in 9/15 cases. Its defaults allow lower-precision TF32 arithmetic.

Five models · Batch sizes 1, 4, 8 · AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads each · NVIDIA GeForce RTX 5080

[Setup and fairness](#setup) · [Raw data](#reproduce) · [All metrics](#all-metrics)

![Inputs per second and gain](assets/performance-overview.png)

## Time per batch

![Load, first result including load, warm median](assets/performance-load-times.png)

![Mean, median, p95 and p99 per batch](assets/performance-latency.png)

## Larger batches

ONNX Runtime gained more from batching in 17/30 CPU and WGPU comparisons.

![Throughput relative to batch 1](assets/performance-batching.png)

## Memory and allocations

ONNX Runtime CUDA has no memory or allocation measurements for 15/15 cases. Dashes mark unavailable values.

![Peak RAM and sampled VRAM](assets/performance-memory.png)

<details>
<summary>Allocation counts and coverage</summary>

Rust and AddressSanitizer counts overlap. Drivers and custom allocators can bypass AddressSanitizer.

- Steelix WGPU (Vulkan HAL) · Perch v2, batch 4 · 49 heap requests in 100 calls. Rust recorded 0.
- Steelix WGPU (Vulkan HAL) · Perch v2, batch 8 · 500 heap requests in 100 calls. Rust recorded 40.

![Windows heap](assets/performance-heap.png)

![Rust allocations](assets/performance-allocations.png)

![ONNX Runtime CPU pool](assets/performance-arena.png)

</details>

## Output differences

**CPU, WGPU and WebGPU** · 60/75 runs passed every per-value check. Some EmbeddingGemma token values exceeded tolerance in both runtimes. All other outputs passed. Every token vector passed the error and similarity checks.

**Steelix CUDA** · 795 individual token values exceeded tolerance. Every token passed when checked as a vector.

<details>
<summary>Error limits and all measured differences</summary>

**ONNX Runtime CUDA vs the CPU reference** · Each batch counts separately.

- **YOLO26n-seg** · 3 boxes crossed the 0.001 score cutoff and 2 changed top class. These counts can overlap. At least one raw value exceeded tolerance for all 1,631 boxes that reached the cutoff on either backend.
- **Classification** · Top labels matched for all 13 SpeciesNet and all 13 Perch predictions.
- **Embeddings** · The lowest cosine similarity for DINOv3 images, Perch audio and EmbeddingGemma sentences was 0.9999970 (1 means identical direction). For individual tokens, all 1,664 vectors exceeded the error limit, including padding.

The reference was ONNX Runtime 1.27.0 CPU per image or audio clip and per batch of text. The absolute error limit was `0.0001 × (1 + abs(reference))`. Each 768-value token vector, including padding, also had to meet the corresponding root mean square error limit and cosine similarity ≥ 0.9999999.

![Output errors](assets/performance-accuracy.png)

</details>

## All metrics

![Wins, ties and missing data](assets/performance-by-metric.png)

## Setup

Both runtimes used the same ONNX graphs, inputs, GPU and driver. Timings include transfers to and from the GPU. The CUDA runs were separate from the CPU and WebGPU runs. GPU utilization readings were incomplete. Other programs could affect timings.

**CPU work in GPU timings** · WebGPU used CPU operations for DINOv3 ViT-S/16 and EmbeddingGemma 300M. Steelix looked up EmbeddingGemma tokens on CPU before upload. ONNX Runtime CUDA used CPU operations for DINOv3 ViT-S/16, Perch v2, EmbeddingGemma 300M.

<details>
<summary>Measurements reused from separate runs</summary>

| Backend | Configuration | Date (UTC) and revision |
| --- | --- | --- |
| Steelix CPU and WGPU | NVIDIA GeForce RTX 5080 (Vulkan HAL) with command replay. Shapes fixed at load. | 2026-12-29 [6100b83](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a) |
| Steelix CUDA | NVIDIA GeForce RTX 5080 (CUDA) | 2026-12-30 [8f552a0](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816) |
| ONNX Runtime 1.31.0 CPU and WebGPU | WebGPU on Vulkan and Direct3D 12. Dynamic shapes except YOLO. | 2026-12-29 [6100b83](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a) |
| ONNX Runtime 1.31.0 CUDA | NVIDIA GeForce RTX 5080 · Default settings | 2026-12-29 [1d40f19](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451) |

- **System** · Windows-11-10.0.26300-SP0. Steelix prefers separate cores sharing a cache. ONNX Runtime uses default thread placement.
- **Timing** · Median of 3 processes, each with 10 warm-ups and 100 calls. Startup includes device setup. Output checks can warm the shader cache.
- **Memory** · Separate passes for memory and allocations. Video memory samples every 5 ms can miss short peaks.
- **Text** · The [passages](../tools/passages.json) averaged 55% padding. Longer text may scale differently.

</details>

## Reproduce

[Trials](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [CUDA trials](cuda-five.json.gz) · [CUDA measurements](cuda-measurements.csv.gz) · [CUDA details](cuda.md) · [Losses, ties and gaps](gate-findings.json) · [Models and inputs](../tools/study.json)

[Previous study · 2026-12-28 · Includes raw JSON and CSV](https://github.com/boquila/steelix/blob/47c3d6e4fe4c8d1d8ddd3dfd98ff3264285dde95/docs/performance-comparison.md)

Redraw the plots from saved measurements with `uv run tools/plot_bench.py`.

[BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) · [Linux and Apple CPU](cpu-simd.md)
