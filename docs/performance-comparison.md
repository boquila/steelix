# Switching from ONNX Runtime to Steelix

**Steelix had higher median throughput in 30/30 comparisons.** All image, audio and sentence outputs passed the per-value check. Some EmbeddingGemma token values exceeded tolerance in both runtimes. Every token vector passed the error and similarity checks.

Both runtimes used the same files, inputs and PC. Throughput counts each image, clip or passage once. A batch of four returns four results per call. ONNX Runtime gained more from [batching](#batching) in 18/30 comparisons.

**CPU** compares eight threads on each runtime. **Graphics** compares Steelix WGPU/Vulkan with ONNX Runtime WebGPU on Direct3D 12 (Windows package) and Vulkan. **Gain** uses the faster ONNX Runtime bar for each model and batch. Batch scaling scores each WebGPU path separately.

Both WebGPU paths use [Dawn](../tools/ultralytics/README.md#match-the-graphics-api). ONNX Runtime allows WebGPU (Vulkan and D3D12) + CPU for DINOv3 ViT-S/16, EmbeddingGemma 300M. Steelix reads token embeddings on CPU.

**EmbeddingGemma** uses short passages. Padding fills about half the space across all eight passages at 128 tokens each. Longer text can scale differently.

![Inputs per second, trial ranges and percentage change from ONNX Runtime](assets/performance-overview.png)

[Startup](#model-load-times) · [Latency](#warm-latency) · [Batching](#batching) · [Memory](#memory) · [All metrics](#all-metrics) · [ONNX case study](hub.md) · [Ultralytics](ultralytics.md) · [Apple Silicon CPU](apple-cpu.md) · [AVX2 and NEON](cpu-simd.md)

## Model load times

![Load, first result including loading and median warm result in milliseconds](assets/performance-load-times.png)

## Warm latency

![Mean, median, p95 and p99 milliseconds per batch after warm-up](assets/performance-latency.png)

## Batching

![Throughput at batches 4 and 8 relative to each runtime’s own batch 1](assets/performance-batching.png)

## Memory

![Peak system RAM and highest sampled VRAM in MiB](assets/performance-memory.png)

## All metrics

AddressSanitizer (ASan) observes Rust and native Windows heap requests. Zero means no events observed in 100 calls. Custom allocators, driver activity and device memory may be outside its scope. Rust and ASan counts overlap.

![Which runtime leads in each case, including ties and missing data](assets/performance-by-metric.png)

[Trials (CSV)](performance-comparison.csv) · [Raw timings, counters and output errors (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

<details>
<summary>Heap allocations and memory reuse</summary>

![Windows heap requests, including resizes, frees and requested bytes per call](assets/performance-heap.png)

![Rust heap requests, resizes, frees and bytes per call](assets/performance-allocations.png)

![ONNX Runtime native CPU pool requests and new backing allocations per call](assets/performance-arena.png)

</details>

<details>
<summary>Output accuracy · 60/75 checks passed every value within tolerance</summary>

![Maximum and mean absolute errors and values outside tolerance, with separate token and sentence results](assets/performance-accuracy.png)

</details>

<details>
<summary>Hardware, inputs and measurement method · 2026-12-22</summary>

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · 8 CPU inference threads · Windows-11-10.0.26300-SP0 |
| CPU setup | The thread count applies to inference. Setup can use additional workers. Steelix prefers separate cores sharing one cache. ONNX Runtime uses its default placement. |
| Steelix [`5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) | WGPU · NVIDIA GeForce RTX 5080 (Vulkan HAL) |
| ONNX Runtime `rel-1.31.0` | WebGPU/Vulkan and WebGPU/Direct3D 12 · NVIDIA GeForce RTX 5080 · [Vulkan build](../tools/ultralytics/README.md#match-the-graphics-api) |
| Batch setup | Steelix fixes input dimensions at load time. ONNX Runtime uses the original dynamic dimensions for SpeciesNet, DINOv3, Perch and EmbeddingGemma. |
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batches 4 and 8 use temporary copies with updated batch dimensions, reshape and resize constants. All three ONNX files matched their pinned SHA-256 hashes. |
| SpeciesNet v4.0.0a | 480 × 480 RGB, channels last. We check all 2,498 scores and the top class per image. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Produces 384 numbers describing each image. Both ONNX Runtime WebGPU paths move data to the CPU for `SplitToSequence`. Steelix [resolves these splits at import](../src/import/ops.rs). |
| Perch v2 | Five-second mono clips at 32 kHz. Three from `bird.mp3`, four from `audio.mp3` and one from `combined.mp3`. |
| EmbeddingGemma 300M | Eight [passages](../tools/passages.json) for text search. The tokenizer pads each passage to 128 tokens before timing. Steelix can reuse work for identical rows, including padding. Steelix reads selected embedding rows on the CPU, including for WGPU. We check all 768 numbers per token (`last_hidden_state`) and per passage (`sentence_embedding`). |
| Images | `img.jpg`, then `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg` for batch 4. Batch 8 adds horizontal flips of those four. |
| Accuracy | Python ONNX Runtime 1.27.0 CPU on the original graph. Check each image and clip separately. Text uses the same batch because the graph sums the padding mask across passages. |
| Tolerance | The chart counts every value outside `0.0001 + 0.0001 × abs(reference)`. All task outputs, including sentence embeddings, must meet that limit. |
| Token vectors | Each token, including padding, must pass the same formula on the root mean square of its 768 values. Every vector must also have cosine similarity ≥ 0.9999999. The [raw data](performance-comparison.json) includes the worst token and sentence errors. |
| Timing | 3 fresh processes per case, rotating the three graphics paths and alternating CPU order. 10 warm-ups then 100 calls each. Other apps were running. |
| Scope | Preloaded inputs through raw outputs in system memory, including transfers. Images and audio use FP32. Text uses INT64 `input_ids` and `attention_mask`. Excludes decoding, preprocessing and mask reconstruction. |
| Statistics | Median across trials. Throughput divides inputs by loop time. p95 and p99 use nearest rank within each trial. |
| Startup | Fresh sessions include model reads and device setup. Process launch and input preparation are excluded. Accuracy runs come first, so caches may be warm. Warm result is the median after 10 warm-up calls. |
| Shader cache | All processes receive the same NVIDIA cache path. Cache hits were not measured. |
| RAM | Windows peak working set including startup. Separate pass with 40 calls after warm-up. |
| VRAM | Process-local video memory across adapters via DXGI. Sampling every 5 ms can miss short peaks. |
| Windows heap | Separate [MSVC AddressSanitizer](https://learn.microsoft.com/en-us/cpp/sanitizers/asan-runtime) build, all threads. Each resize counts as a request and a free. Controls check Rust, C, process and private heaps before each run. |
| Rust allocations | Separate build, all threads. 0.01 means one request in 100 calls. Steelix WGPU replays recorded Vulkan commands. |
| ONNX Runtime pool | `AllocatorGetStats` counts CPU pool requests. [New backing allocations](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/framework/bfc_arena.cc) sum changes in reserves, extensions and shrinkages. [WebGPU counts live buffers](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/providers/webgpu/allocator.cc#L47-L72). Pool requests can reuse storage. Growing the pool may allocate more memory. |

</details>

## Reproduce

| Required | Source |
| --- | --- |
| Tools | Rust, Python 3.11+, FFmpeg and ONNX Runtime with WebGPU |
| Windows heap counts | Install the MSVC AddressSanitizer component for x64. Without it the report shows missing values. |
| Suite assets | `tools/study.py --suite` verifies SpeciesNet v4.0.0a, DINOv3, Perch v2 and media in `target/study/`, plus EmbeddingGemma and YOLO26n-seg weights in `target/suite/`. |
| [EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX) | Pinned FP32 graph `onnx/model.onnx`, external weights `onnx/model.onnx_data` and tokenizer. |
| YOLO26n-seg | [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) for the dense ONNX export. Use PyTorch 2.12.1, Ultralytics 8.4.90 and ONNX Slim 0.1.94. |

```sh
python -m pip install numpy onnx==1.22.0 onnxruntime==1.27.0 pillow matplotlib tokenizers==0.23.3 torch==2.12.1 ultralytics==8.4.90 onnxslim==0.1.94
python tools/study.py --suite
yolo export model=target/suite/yolo26n-seg.pt format=onnx opset=19 imgsz=640 device=cpu batch=1 simplify=True end2end=False
python tools/ultralytics/dawn.py
python tools/benchmark_performance.py --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll --windows-control
```

| Check | Command |
| --- | --- |
| Compare on Vulkan while developing | Omit `--windows-control`. The local plots go to `target/benchmark/report/`. Only the final run needs both WebGPU paths. |
| Try one change locally | `python tools/quick.py SpeciesNetv4.0.0a --batch 1` uses an isolated incremental build. It checks outputs against ONNX Runtime CPU and leaves this report untouched. |
| Check outputs only | `python tools/benchmark_performance.py --probe --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll` |
| Redraw with Matplotlib | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| Audit comparisons | `python tools/performance_gate.py` flags losses, nonzero ties and missing measurements. It reports zero allocation ties and verified low-score detector differences separately. |
