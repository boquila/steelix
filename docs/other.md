# Other ONNX models

**Steelix processed more inputs per second in 84/84 comparisons.** ONNX Runtime CUDA was faster than Steelix WGPU (Vulkan) on Whisper encoder (batches 1, 4, 8), Kokoro (batch 1).

Both runtimes used the same model file, inputs and batch size. Timings include cases with [output differences](#accuracy). [Setup and raw data](#measurements)

| Steelix | ONNX Runtime | Both passed output checks ↑ |
| --- | --- | --- |
| CPU | CPU | ██████████████████████ 22/28 |
| WGPU (Vulkan) | Faster WebGPU path (Vulkan or Direct3D 12) | ███████████████████ 19/28 |
| CUDA | CUDA | █████ 5/28 |

AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads · NVIDIA GeForce RTX 5080 · ONNX Runtime 1.31.0. WebGPU timings include CPU operations. ONNX Runtime CUDA used CPU operations in 19/28 cases.

![Inputs per second](assets/other-overview.png)

![Load time, first result including load and warm median](assets/other-load-times.png)

![Median, p95 and p99 time per batch](assets/other-latency.png)

## Batching and memory

At batch 8, Steelix WGPU (Vulkan) and CUDA processed U²-Netp images in pairs and Real-ESRGAN images in groups of four. Steelix CPU and ONNX Runtime processed them individually.

![Throughput gains from batch 1 to batches 4 and 8](assets/other-batching.png)

![Peak RAM and sampled video memory](assets/other-memory.png)

## Accuracy

ONNX Runtime WebGPU/Vulkan and ONNX Runtime WebGPU/D3D12 changed 4 of 13 Silero VAD decisions each.

The reference was ONNX Runtime CPU 1.27.0. Steelix CUDA used ONNX Runtime CPU 1.31.0 as its reference. The reference versions differed beyond tolerance on MiniLM INT8 (batches 1, 4, 8), Whisper encoder (batch 8), Kokoro (batch 1). The error limit was `0.0001 × (1 + abs(reference))`.

![Output differences](assets/other-accuracy.png)

![Wins, losses, ties and missing data](assets/other-by-metric.png)

<details>
<summary>Allocation counts</summary>

The counters overlap. Rust counts only the wrapper for ONNX Runtime.

![Windows heap](assets/other-heap.png)

![Rust allocations](assets/other-allocations.png)

![ONNX Runtime CPU pool](assets/other-arena.png)

</details>

## Measurements

The [models and inputs](../tools/study.json) ran on the same machine and driver. Each of 3 trials used 10 warm-ups and 100 timed calls. Kokoro generated one phrase. Decoders generated one token from cache.

- [CPU, WGPU and WebGPU](other.json.gz) · [CSV](other.csv) · 2026-12-27, 2026-12-28 · [7ba62e02](https://github.com/boquila/steelix/commit/7ba62e02cc5a99bd493bff7ebacb86eafec7fab7)
- [Steelix CUDA](steelix-cuda.json.gz) · 2027-01-01 [ee897c78](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d) · steelix-bench
- [ONNX Runtime CUDA](ort-cuda.json.gz) · 2026-12-30 [880747f4](https://github.com/boquila/steelix/commit/880747f46fa80145a6b809291066813fb3d4fe9c) · defaults allow lower-precision TF32
- [CUDA CSV](cuda-measurements.csv.gz)

Redraw the plots with `uv run tools/plot_bench.py`.
