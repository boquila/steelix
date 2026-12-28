# Other ONNX models

**Steelix led 56/56 median throughput comparisons.** ONNX Runtime gained more from batching in 35/54. GPU speed uses the faster WebGPU median. Batching scores both APIs.

4/13 Silero VAD decisions differed on ONNX Runtime WebGPU/Vulkan and ONNX Runtime WebGPU/D3D12. All other decisions matched.

| Compared with ONNX Runtime 1.27.0 CPU | [Outside tolerance](#accuracy) on at least one backend |
| --- | --- |
| Steelix CPU, WGPU (Vulkan HAL) | MiniLM INT8, Whisper encoder, Kokoro |
| ONNX Runtime 1.31.0 CPU, WebGPU (Vulkan) and WebGPU (D3D12) | MiniLM INT8, Silero VAD, Whisper encoder, Kokoro |

AMD Ryzen 9 9950X3D 16-Core Processor (8 threads each) · NVIDIA GeForce RTX 5080. Steelix looked up MiniLM INT8 tokens on CPU before upload. ONNX Runtime WebGPU ran some operations on CPU by default. Kokoro generated one phrase. Each decoder generated one token from cache.

![Inputs per second](assets/other-overview.png)

![Load, first and warm calls](assets/other-load-times.png)

![Warm median and slower calls](assets/other-latency.png)

## Memory and batching

At batch 8, Steelix WGPU grouped images (2 for U²-Netp, 4 for Real-ESRGAN). Steelix CPU and ONNX Runtime processed one image at a time.

![Peak RAM and VRAM](assets/other-memory.png)

![Batch throughput gains](assets/other-batching.png)

## Accuracy

Allowed error · `0.0001 × (1 + abs(reference))`, including caches. Decisions · file type, speech (≥0.5), next token. With graph optimizations off, ONNX Runtime CPU differed on MiniLM INT8, Whisper encoder, Kokoro.

Lowest similarity (−1 to 1) · sentence cosine 0.99374237 (MiniLM INT8, Steelix CPU, batch 8) · audio correlation 0.99728378 (Kokoro, ONNX Runtime WebGPU/D3D12, batch 1).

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

[Reproduce](../tools/ultralytics/README.md#match-the-graphics-api) · [Verified models and inputs](../tools/study.json) · [Trials](other.csv) · [Raw data](other.json.gz) · [Steelix 7ba62e02](https://github.com/boquila/steelix/commit/7ba62e02cc5a99bd493bff7ebacb86eafec7fab7)
