# Switching from ONNX Runtime to Steelix

**Steelix led 30/30 median throughput comparisons.** ONNX Runtime gained more from batching in 18/30 comparisons.

- CPU · 8 inference threads each.
- GPU · Steelix WGPU/Vulkan vs the faster ONNX Runtime WebGPU median (Vulkan or Direct3D 12) per case. ONNX Runtime allows WebGPU (Vulkan and D3D12) + CPU for DINOv3 ViT-S/16, EmbeddingGemma 300M. Steelix reads token embeddings on CPU.
- All image, audio and sentence values passed. Some EmbeddingGemma token values exceeded tolerance in both runtimes. Every token vector passed the error and similarity checks. Short [passages](../tools/passages.json) used about 50% padding. Longer text may scale differently.

![Inputs per second and gain](assets/performance-overview.png)

[BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Linux and Apple CPU](cpu-simd.md) · [Reproduce](#reproduce)

## Model load times

![Load, first result including load, warm median](assets/performance-load-times.png)

## Warm latency

![Mean, median, p95 and p99 per batch](assets/performance-latency.png)

## Batching

![Throughput relative to batch 1](assets/performance-batching.png)

## Memory

![Peak RAM and sampled VRAM](assets/performance-memory.png)

## All metrics

AddressSanitizer (ASan) and Rust allocation counts overlap. Zero means none observed. Drivers and custom allocators may bypass ASan.

![Wins, ties and missing data](assets/performance-by-metric.png)

[Trials](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [Inputs](../tools/study.json)

<details>
<summary>Allocations</summary>

![Windows heap](assets/performance-heap.png)

![Rust allocations](assets/performance-allocations.png)

![ONNX Runtime CPU pool](assets/performance-arena.png)

</details>

<details>
<summary>Accuracy · 60/75 checks matched every value</summary>

![Output errors](assets/performance-accuracy.png)

</details>

<details>
<summary>Method · 2026-12-22</summary>

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · Windows-11-10.0.26300-SP0. Steelix prefers separate cores sharing a cache. ONNX Runtime uses defaults. |
| Steelix [`5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) | NVIDIA GeForce RTX 5080 (Vulkan HAL) · command replay. Shapes fixed at load. |
| ONNX Runtime `rel-1.31.0` | NVIDIA GeForce RTX 5080. Original dynamic shapes except YOLO. |
| Same graphs and inputs | FP32 images and audio. INT64 `input_ids` and `attention_mask`. |
| YOLO26n-seg | Unranked detections and mask prototypes. Adjusted reshape and resize constants at batches 4 and 8. All file hashes matched. |
| SpeciesNet | All 2,498 scores and top class. |
| DINOv3 | ImageNet normalization, 384 values. Both WebGPU paths use CPU for `SplitToSequence`. Steelix [splits at import](../src/import/ops.rs). |
| EmbeddingGemma | 128 tokens per passage. Steelix reuses repeated rows. |
| Reference | ONNX Runtime 1.27.0 CPU per image or clip. Text checked jointly because padding counts span passages. |
| Checks | Absolute error ≤ `0.0001 × (1 + abs(reference))`. Tokens (including padding) use this limit on root mean square over 768 values and require cosine similarity ≥ 0.9999999. |
| Timing | Median across 3 processes, rotating order. 10 warm-ups then 100 calls. Nearest-rank percentiles. Other apps active. |
| Scope | Preloaded inputs to host outputs. Startup includes model reads and device setup. Accuracy checks may warm the shared shader cache. |
| Memory | 40-call pass including startup. DXGI sampling every 5 ms can miss VRAM peaks. |
| Allocations | Separate Rust and [ASan](https://learn.microsoft.com/en-us/cpp/sanitizers/asan-runtime) builds, all threads. ASan counts resizes as free + request. Controls cover Rust, C, process and private heaps. |
| ONNX Runtime | CPU requests can reuse pooled storage. [Backing allocations](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/framework/bfc_arena.cc) include reserves, extensions and shrinkages. [WebGPU counts live buffers](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/providers/webgpu/allocator.cc#L47-L72). |

</details>

## Reproduce

Rust, Python 3.11+, FFmpeg and ONNX Runtime WebGPU. Windows heap counts require x64 MSVC ASan.

```sh
python -m pip install numpy onnx==1.22.0 onnxruntime==1.27.0 pillow matplotlib tokenizers==0.23.3 torch==2.12.1 ultralytics==8.4.90 onnxslim==0.1.94
python tools/study.py --suite
yolo export model=target/suite/yolo26n-seg.pt format=onnx opset=19 imgsz=640 device=cpu batch=1 simplify=True end2end=False
```

The suite verifies [YOLO weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) and [EmbeddingGemma](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX), including `onnx/model.onnx_data`.

[Run the benchmark](../tools/ultralytics/README.md#match-the-graphics-api) · [Redraw](../tools/ultralytics/README.md#redraw-without-inference) · Audit with `python tools/performance_gate.py`.
