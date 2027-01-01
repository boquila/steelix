# Switching from ONNX Runtime to Steelix

**Steelix CUDA processed more inputs per second than ONNX Runtime CUDA in 15/15 cases.** Steelix CUDA passed 15/15 output checks. ONNX Runtime CUDA exceeded the CPU reference limits in 15/15 cases and ran some operations on CPU in 9/15.

CPU and WGPU · **Steelix led 30/30 median throughput comparisons.** ONNX Runtime gained more from batching in 18/30. The WGPU score uses the faster WebGPU median. Batching scores both APIs.

- CPU · 8 threads each.
- GPU · Steelix WGPU/Vulkan vs ONNX Runtime WebGPU on Vulkan and Direct3D 12. WebGPU used CPU for parts of DINOv3 ViT-S/16 and EmbeddingGemma 300M. Steelix looked up EmbeddingGemma tokens on CPU before upload. The charts include both runtimes on CUDA.
- CPU and WGPU · All image, audio and sentence values passed. Some EmbeddingGemma token values exceeded tolerance in both runtimes. Every token vector passed the error and similarity checks. [Passages](../tools/passages.json) averaged 55% padding. Longer text may scale differently.

![Inputs per second and gain](assets/performance-overview.png)

[BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) · [Linux and Apple CPU](cpu-simd.md) · [Reproduce](#reproduce)

**Separate CUDA runs** · Steelix used the CUDA feature build from 2026-12-30 [`8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816). ONNX Runtime CUDA ran on 2026-12-29 [`1d40f19`](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451) with default settings that allow lower-precision TF32 arithmetic. Both used the same graphs, inputs, GPU and driver. Dashes mark missing memory and allocation measurements for ONNX Runtime CUDA in 15/15 cases.

![Load, first result including load, warm median](assets/performance-load-times.png)

![Mean, median, p95 and p99 per batch](assets/performance-latency.png)

![Throughput relative to batch 1](assets/performance-batching.png)

![Peak RAM and sampled VRAM](assets/performance-memory.png)

## All metrics

Rust and AddressSanitizer (ASan) counts overlap. Drivers and custom allocators can bypass ASan.

![Wins, ties and missing data](assets/performance-by-metric.png)

[Trials](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [CUDA trials](cuda-five.json.gz) · [CUDA measurements](cuda-measurements.csv.gz) · [Inputs](../tools/study.json)

<details>
<summary>Allocations</summary>

![Windows heap](assets/performance-heap.png)

![Rust allocations](assets/performance-allocations.png)

![ONNX Runtime CPU pool](assets/performance-arena.png)

</details>

<details>
<summary>Accuracy · CPU and WGPU · 60/75 runs within tolerance</summary>

![Output errors](assets/performance-accuracy.png)

</details>

<details>
<summary>Method · 2026-12-28</summary>

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · Windows-11-10.0.26300-SP0. Steelix prefers separate cores sharing a cache. ONNX Runtime uses default thread placement. |
| Steelix [`7ba62e0`](https://github.com/boquila/steelix/commit/7ba62e02cc5a99bd493bff7ebacb86eafec7fab7) | NVIDIA GeForce RTX 5080 (Vulkan HAL) · command replay. Shapes fixed at load. |
| ONNX Runtime `rel-1.31.0` | NVIDIA GeForce RTX 5080. Dynamic shapes except YOLO. |
| Same graphs and inputs | FP32 images and audio. INT64 `input_ids` and `attention_mask`. |
| YOLO26n-seg | Unranked detections, mask prototypes. Reshape and resize constants adjusted at batches 4 and 8. All file hashes matched. |
| SpeciesNet | 2,498 scores and top class. |
| DINOv3 | ImageNet normalization, 384 values. |
| EmbeddingGemma | 128 tokens. Steelix reuses repeated rows. |
| Reference | ONNX Runtime 1.27.0 CPU per image or clip. Shared padding counts require batched text checks. |
| Checks | Absolute error ≤ `0.0001 × (1 + abs(reference))`. Tokens including padding · same limit on root mean square error across 768 values, cosine similarity ≥ 0.9999999. |
| Timing | Median of 3 processes, rotating order. 10 warm-ups, 100 calls. Nearest-rank percentiles. Other apps active. |
| Scope | Preloaded inputs to host outputs. Startup includes reads and device setup. Checks may warm the shader cache. |
| Memory | Startup plus 40 calls. DXGI samples every 5 ms may miss VRAM peaks. |
| Allocations | Separate Rust and [ASan](https://learn.microsoft.com/en-us/cpp/sanitizers/asan-runtime) builds, all threads. ASan resize = free + request. Controls · Rust, C, process and private heaps. |
| ONNX Runtime | CPU requests may reuse memory. [Backing allocations](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/framework/bfc_arena.cc) include reserves, extensions and shrinkages. [WebGPU counts live buffers](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/providers/webgpu/allocator.cc#L47-L72). |

</details>

## Reproduce

**Redraw the [saved plots](../tools/ultralytics/README.md#redraw-without-inference)** with `python tools/plot_bench.py`. Add `--check` to verify them without changing files. Run `python tools/performance_gate.py` to review exceptions.

For new measurements, use the native [steelix-bench executable](../tools/ultralytics/README.md#reproduce-both-studies) with `--study five --batches 1 4 8`. Select only the missing backend. Preview the required files with `--plan` and supply a verified cache or model mirror.

<details>
<summary>Original inputs and export settings</summary>

The [study manifest](../tools/study.json) records the [YOLO weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) and [EmbeddingGemma](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX), including `onnx/model.onnx_data`.

The original preparation used Python 3.11+, FFmpeg, NumPy 2.4.4, Pillow 12.2.0, ONNX 1.22.0, ONNX Runtime 1.27.0 and tokenizers 0.23.3. The YOLO26n-seg export used PyTorch 2.12.1, Ultralytics 8.4.90 and onnxslim 0.1.94 with `format=onnx opset=19 imgsz=640 device=cpu batch=1 simplify=True end2end=False`.

</details>
