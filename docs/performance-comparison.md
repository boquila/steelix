# Switching from ONNX Runtime to Steelix

**Steelix had higher median throughput than ONNX Runtime in 15/15 CPU cases, 15/15 WGPU cases and 15/15 CUDA cases.** ONNX Runtime gained more from batching in 17/30 CPU and WGPU comparisons. CUDA was ONNX Runtime’s fastest GPU option in 11/15 cases. GPU gains use the highest ONNX Runtime median across CUDA and both WebGPU paths.

- CPU · 8 threads each.
- GPU · Steelix WGPU/Vulkan and CUDA vs ONNX Runtime CUDA and WebGPU on Vulkan and Direct3D 12. WebGPU used CPU for parts of DINOv3 ViT-S/16 and EmbeddingGemma 300M. Steelix looked up EmbeddingGemma tokens on CPU before upload.
- CPU and WGPU · All image, audio and sentence values passed. Some EmbeddingGemma token values exceeded tolerance in both runtimes. Every token vector passed the error and similarity checks. [Passages](../tools/passages.json) averaged 55% padding. Longer text may scale differently.

**Steelix CUDA processed more inputs per second than ONNX Runtime CUDA in 15/15 cases.** Steelix CUDA passed 15/15 output checks. ONNX Runtime CUDA exceeded the CPU reference limits in 15/15 cases and ran some operations on CPU in 9/15. [See the output differences](#output-differences).

**Measurements reused from separate runs**

- 2026-12-29 ([6100b83](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a)) · ONNX Runtime CPU and WebGPU, Steelix CPU and WGPU

![Inputs per second and gain](assets/performance-overview.png)

[BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) · [Linux and Apple CPU](cpu-simd.md) · [Reproduce](#reproduce)

**Separate CUDA runs** · Steelix used the CUDA feature build from 2026-12-30 [`8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816). ONNX Runtime CUDA ran on 2026-12-29 [`1d40f19`](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451) with default settings that allow lower-precision TF32 arithmetic. Both used the same graphs, inputs, GPU and driver. Dashes mark missing memory and allocation measurements for ONNX Runtime CUDA in 15/15 cases.

![Load, first result including load, warm median](assets/performance-load-times.png)

![Mean, median, p95 and p99 per batch](assets/performance-latency.png)

![Throughput relative to batch 1](assets/performance-batching.png)

![Peak RAM and sampled VRAM](assets/performance-memory.png)

## All metrics

Rust and AddressSanitizer (ASan) counts overlap. Drivers and custom allocators can bypass ASan.

Steelix WGPU (Vulkan HAL) on Perch v2 at batch 4 made 49 heap requests in 100 calls. The Rust allocator recorded 0 requests in the same pass. Steelix WGPU (Vulkan HAL) on Perch v2 at batch 8 made 500 heap requests in 100 calls. The Rust allocator recorded 40 requests in the same pass.

![Wins, ties and missing data](assets/performance-by-metric.png)

[Trials](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [CUDA trials](cuda-five.json.gz) · [CUDA measurements](cuda-measurements.csv.gz) · [Inputs](../tools/study.json)

<details>
<summary>Allocations</summary>

![Windows heap](assets/performance-heap.png)

![Rust allocations](assets/performance-allocations.png)

![ONNX Runtime CPU pool](assets/performance-arena.png)

</details>

### Output differences

Default ONNX Runtime CUDA vs ONNX Runtime CPU. Each batch counts separately, so some inputs appear more than once.

- For **YOLO26n-seg**, 3 candidates crossed the 0.001 score cutoff and 2 changed top class. These counts can overlap. At least one raw value fell outside tolerance for all 1,631 candidates that reached the cutoff on either backend.
- **Top labels** matched for all 13 SpeciesNet predictions and all 13 Perch predictions.
- Across DINOv3 images, Perch audio and EmbeddingGemma sentences, the lowest **cosine similarity** was 0.9999970. A value of 1 means the vectors point the same way. Counting padding, all 1,664 EmbeddingGemma token vectors exceeded the error limit.

<details>
<summary>Accuracy · CPU and WGPU · 60/75 runs within per-value tolerance</summary>

![Output errors](assets/performance-accuracy.png)

</details>

<details>
<summary>Method · 2026-12-30</summary>

**Timings and output checks.** ONNX Runtime CUDA ran separately on 2026-12-29 ([1d40f19](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451)) on the same GPU, driver, graphs and inputs. ONNX Runtime ships separate CUDA and WebGPU builds. Both use the same release and source revision. Timings include transfers to and from host memory. Separate profiles verified GPU execution. ONNX Runtime CUDA ran some operations on CPU for DINOv3 ViT-S/16, Perch v2, EmbeddingGemma 300M. GPU utilization stayed at zero during confirmed CUDA work. CPU load was sampled throughout and GPU power was available for some trials. Other software may affect timings. [Reusing ONNX Runtime CUDA results](../tools/ultralytics/README.md#onnx-runtime-cuda)

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · Windows-11-10.0.26300-SP0. Steelix prefers separate cores sharing a cache. ONNX Runtime uses default thread placement. |
| Steelix CPU and WGPU [`6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a) | NVIDIA GeForce RTX 5080 (Vulkan HAL) · command replay. Shapes fixed at load. |
| Steelix CUDA [`8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816) | NVIDIA GeForce RTX 5080 (CUDA) |
| ONNX Runtime `rel-1.31.0` | NVIDIA GeForce RTX 5080. Dynamic shapes except YOLO. |
| Same graphs and inputs | FP32 images and audio. INT64 `input_ids` and `attention_mask`. |
| YOLO26n-seg | Unranked detections, mask prototypes. Reshape and resize constants adjusted at batches 4 and 8. All file hashes matched. |
| SpeciesNet | 2,498 scores and top class. |
| DINOv3 | ImageNet normalization, 384 values. |
| EmbeddingGemma | 128 tokens. Steelix reuses repeated rows. |
| Reference | ONNX Runtime 1.27.0 CPU per image or clip. Shared padding counts require batched text checks. |
| Checks | Absolute error ≤ `0.0001 × (1 + abs(reference))`. Tokens including padding · same limit on root mean square error across 768 values, cosine similarity ≥ 0.9999999. |
| Timing | Median of 3 processes, with separate runs as noted above. 10 warm-ups, 100 calls. Nearest-rank percentiles. Other apps active. |
| Scope | Preloaded inputs to host outputs. Startup includes reads and device setup. Checks may warm the shader cache. |
| Memory | Loading, 10 warm-ups and 40 calls. Windows totals local video memory for the process across adapters. The sampler waits 5 ms between queries and may miss short peaks. |
| Allocations | Separate Rust and [ASan](https://learn.microsoft.com/en-us/cpp/sanitizers/asan-runtime) builds, all threads. ASan resize = free + request. Controls · Rust, C, process and private heaps. |
| ONNX Runtime | CPU requests may reuse memory. [Backing allocations](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/framework/bfc_arena.cc) include reserves, extensions and shrinkages. [WebGPU counts live buffers](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/providers/webgpu/allocator.cc#L47-L72). The benchmark does not record cumulative WebGPU allocation counts. |

</details>

## Reproduce

**Redraw the [saved plots](../tools/ultralytics/README.md#redraw-without-inference)** with `python tools/plot_bench.py`. Add `--check` to verify them without changing files. Run `python tools/performance_gate.py` to review exceptions.

For new measurements, use the native [steelix-bench executable](../tools/ultralytics/README.md#reproduce-both-studies) with `--study five --batches 1 4 8`. Select only the missing backend. Preview the required files with `--plan` and supply a verified cache or model mirror.

<details>
<summary>Original inputs and export settings</summary>

The [study manifest](../tools/study.json) records the [YOLO weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) and [EmbeddingGemma](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX), including `onnx/model.onnx_data`.

The original preparation used Python 3.11+, FFmpeg, NumPy 2.4.4, Pillow 12.2.0, ONNX 1.22.0, ONNX Runtime 1.27.0 and tokenizers 0.23.3. The YOLO26n-seg export used PyTorch 2.12.1, Ultralytics 8.4.90 and onnxslim 0.1.94 with `format=onnx opset=19 imgsz=640 device=cpu batch=1 simplify=True end2end=False`.

</details>
