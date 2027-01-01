# Other ONNX models

**Steelix CUDA processed more inputs per second than ONNX Runtime CUDA in 28/28 cases.** Both CUDA paths passed the [output checks](#accuracy) in 5 cases. ONNX Runtime CUDA used CPU operations in 19 cases, including 5 of those that passed.

ONNX Runtime CUDA was faster than Steelix WGPU (Vulkan) for Whisper encoder (batches 1, 4, 8), Kokoro (batch 1).

**CPU and graphics only.** **Steelix led 56/56 median throughput comparisons.** ONNX Runtime gained more from batching in 35/54. The WGPU score uses the faster WebGPU median. Batching scores both APIs.

Each case covers one model and batch size. AMD Ryzen 9 9950X3D 16-Core Processor (8 threads each) · NVIDIA GeForce RTX 5080 · ONNX Runtime 1.31.0. ONNX Runtime WebGPU ran some operations on CPU by default. Kokoro generated one phrase at batch 1. Each decoder generated one token from cache.

![Inputs per second](assets/other-overview.png)

![Load, first and warm calls](assets/other-load-times.png)

![Warm median and slower calls](assets/other-latency.png)

## Memory and batching

At batch 8, Steelix WGPU (Vulkan) grouped images (2 for U²-Netp, 4 for Real-ESRGAN). At batch 8, Steelix CUDA grouped images (2 for U²-Netp, 4 for Real-ESRGAN). Steelix CPU and ONNX Runtime processed these images one at a time. Steelix looked up MiniLM INT8 tokens on CPU before upload.

![Peak RAM and VRAM](assets/other-memory.png)

![Batch throughput gains](assets/other-batching.png)

## Accuracy

4/13 Silero VAD decisions differed on ONNX Runtime WebGPU (Vulkan) and ONNX Runtime WebGPU (Direct3D 12). All other checked decisions matched.

| Backend | ONNX Runtime CPU reference | Cases with output differences ↓ |
| --- | --- | --- |
| Steelix CPU | 1.27.0 | ██████ 6/28 |
| ONNX Runtime CPU | 1.27.0 | █████ 5/28 |
| Steelix WGPU (Vulkan) | 1.27.0 | ██████ 6/28 |
| ONNX Runtime WebGPU (Vulkan) | 1.27.0 | ████████ 8/28 |
| ONNX Runtime WebGPU (Direct3D 12) | 1.27.0 | ████████ 8/28 |
| Steelix CUDA | 1.31.0 | █████ 5/28 |
| ONNX Runtime CUDA | 1.27.0 | ███████████████████████ 23/28 |

The two ONNX Runtime CPU reference versions themselves differed beyond tolerance for MiniLM INT8 (batches 1, 4, 8), Whisper encoder (batch 8), Kokoro (batch 1). Each series retains its original checks.

Allowed error · `0.0001 × (1 + abs(reference))`, including caches. Decisions · file type, speech (≥0.5), next token. With graph optimizations off, ONNX Runtime CPU differed on MiniLM INT8, Whisper encoder, Kokoro.

Lowest similarity (−1 to 1) · sentence cosine 0.99374237 (MiniLM INT8, Steelix CPU, batch 8) · audio correlation 0.99686721 (Kokoro, ONNX Runtime CUDA, batch 1).

![Output differences](assets/other-accuracy.png)

## All metrics

![Wins, losses, ties and missing data](assets/other-by-metric.png)

<details>
<summary>Allocations</summary>

Counters overlap. For ONNX Runtime, Rust counts only the wrapper.

![Windows heap](assets/other-heap.png)

![Rust allocations](assets/other-allocations.png)

![ONNX Runtime CPU pool](assets/other-arena.png)

</details>

## Separate runs

CPU and graphics measurements date from 2026-12-27, 2026-12-28 UTC. The CUDA charts use the same verified models and inputs on the same machine and driver.

- Steelix CUDA used a standalone build of the CUDA feature (2027-01-01 [ee897c78](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d)), separate from the CPU and WGPU build.
- ONNX Runtime CUDA used its default settings (2026-12-30 [880747f4](https://github.com/boquila/steelix/commit/880747f46fa80145a6b809291066813fb3d4fe9c)), which allow lower-precision TF32 arithmetic.

[Steelix CUDA](steelix-cuda.json.gz) · [ONNX Runtime CUDA](ort-cuda.json.gz) · [CUDA CSV](cuda-measurements.csv.gz)


[Verified models and inputs](../tools/study.json) · [CPU, WGPU and WebGPU trials](other.csv) · [Raw data](other.json.gz) · [Steelix 7ba62e02](https://github.com/boquila/steelix/commit/7ba62e02cc5a99bd493bff7ebacb86eafec7fab7)

Redraw the saved plots with `uv run tools/plot_bench.py`. For new measurements, use [steelix-bench](../tools/ultralytics/README.md#reproduce-both-studies) with `--study other`.
