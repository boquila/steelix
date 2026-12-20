# Steelix vs ONNX Runtime

![Throughput by model, execution backend and batch size](assets/performance-overview.png)

**24/24 output checks passed.** DINOv3 uses ONNX Runtime (ORT) WebGPU + CPU like BoquilaHub. Steelix runs it on WGPU alone.

[Hub models](hub.md) · [Trials (CSV)](performance-comparison.csv) · [Raw samples (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

## Model load times

![Median time in milliseconds to load each model and get its first prediction. Lower is better.](assets/performance-load-times.png)

## Batching

![Throughput gain from processing four inputs together on each backend](assets/performance-batching.png)

## All metrics

![Which runtime leads in each case, including ties and missing data](assets/performance-by-metric.png)

**Rust allocations cover different scopes.** ONNX Runtime’s native allocations and driver activity are outside these counters. Total allocations remain unverified.

## YOLO26n-seg · Image segmentation

![Batch 1 Steelix CPU 106.7 vs ONNX Runtime CPU 82.4 images/s · Batch 4 Steelix CPU 99.7 vs ONNX Runtime CPU 82.9 images/s · Batch 1 Steelix WGPU (Vulkan) 277.8 vs ONNX Runtime WebGPU 174.8 images/s · Batch 4 Steelix WGPU (Vulkan) 497.8 vs ONNX Runtime WebGPU 272.6 images/s](assets/inference-throughput.png)

<details>
<summary>Latency · p95 · p99 · RAM · VRAM · startup</summary>

![Time per batch in milliseconds](assets/inference-latency.png)

![Peak system RAM and video memory in MiB](assets/inference-memory.png)

![Model load, time to first result and mean time per call](assets/inference-startup.png)

</details>

<details>
<summary>Allocations · memory pool · accuracy</summary>

**Rust heap only.** ONNX Runtime's native code and graphics drivers use separate allocators. Total allocations cannot be ranked from these counts.

![Rust heap requests, resizes, frees and bytes per call](assets/inference-allocations.png)

![ONNX Runtime native CPU pool requests and expansions](assets/inference-arena.png)

![Maximum and mean absolute errors and values outside tolerance](assets/inference-accuracy.png)

</details>

## DINOv3 ViT-S/16 · Image embeddings

![Batch 1 Steelix CPU 98.1 vs ONNX Runtime CPU 98.2 images/s · Batch 4 Steelix CPU 127.5 vs ONNX Runtime CPU 122.6 images/s · Batch 1 Steelix WGPU (Vulkan) 240.2 vs ONNX Runtime WebGPU + CPU 79.1 images/s · Batch 4 Steelix WGPU (Vulkan) 720.5 vs ONNX Runtime WebGPU + CPU 232.7 images/s](assets/dinov3-vits16-throughput.png)

<details>
<summary>Latency · p95 · p99 · RAM · VRAM · startup</summary>

![Time per batch in milliseconds](assets/dinov3-vits16-latency.png)

![Peak system RAM and video memory in MiB](assets/dinov3-vits16-memory.png)

![Model load, time to first result and mean time per call](assets/dinov3-vits16-startup.png)

</details>

<details>
<summary>Allocations · memory pool · accuracy</summary>

**Rust heap only.** ONNX Runtime's native code and graphics drivers use separate allocators. Total allocations cannot be ranked from these counts.

![Rust heap requests, resizes, frees and bytes per call](assets/dinov3-vits16-allocations.png)

![ONNX Runtime native CPU pool requests and expansions](assets/dinov3-vits16-arena.png)

![Maximum and mean absolute errors and values outside tolerance](assets/dinov3-vits16-accuracy.png)

</details>

## Perch v2 · Bird audio

![Batch 1 Steelix CPU 46.8 vs ONNX Runtime CPU 46.3 clips/s · Batch 4 Steelix CPU 56.0 vs ONNX Runtime CPU 53.0 clips/s · Batch 1 Steelix WGPU (Vulkan) 126.7 vs ONNX Runtime WebGPU 130.5 clips/s · Batch 4 Steelix WGPU (Vulkan) 338.7 vs ONNX Runtime WebGPU 292.3 clips/s](assets/perch-v2-throughput.png)

<details>
<summary>Latency · p95 · p99 · RAM · VRAM · startup</summary>

![Time per batch in milliseconds](assets/perch-v2-latency.png)

![Peak system RAM and video memory in MiB](assets/perch-v2-memory.png)

![Model load, time to first result and mean time per call](assets/perch-v2-startup.png)

</details>

<details>
<summary>Allocations · memory pool · accuracy</summary>

**Rust heap only.** ONNX Runtime's native code and graphics drivers use separate allocators. Total allocations cannot be ranked from these counts.

![Rust heap requests, resizes, frees and bytes per call](assets/perch-v2-allocations.png)

![ONNX Runtime native CPU pool requests and expansions](assets/perch-v2-arena.png)

![Maximum and mean absolute errors and values outside tolerance](assets/perch-v2-accuracy.png)

</details>

<details>
<summary>Hardware, inputs and measurement method · 2026-12-20</summary>

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads · Windows-11-10.0.26300-SP0 |
| Steelix [`6547938`](https://github.com/boquila/steelix/commit/65479387a0f6358a0198778afde62562ceb97924) | WGPU · NVIDIA GeForce RTX 5080 (Vulkan) |
| ONNX Runtime `rel-1.31.0` | WebGPU · NVIDIA GeForce RTX 5080 · graphics API unreported. CPU fallback allowed only for DINOv3. |
| Batch setup | Steelix fixes input dimensions at load time. ONNX Runtime uses the original dynamic dimensions for DINOv3 and Perch. |
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batch 4 changes batch dimensions and reshape and resize constants in a temporary copy. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Original Hub model produces 384 numbers describing each image. |
| Perch v2 | Original Hub model. Five-second mono clips at 32 kHz. Three clips from `bird.mp3` and one from `audio.mp3`. |
| Images | `img.jpg`, then `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg` for batch 4. |
| Accuracy | Each input separately on the original ONNX graph with Python ONNX Runtime 1.27.0 CPU. Check names, shapes and every value. |
| Tolerance | Absolute error ≤ `0.0001 + 0.0001 × abs(reference)`. Mean error shows the largest mean absolute error across outputs. |
| Timing | 3 fresh processes per case, alternating runtime order. 10 warm-ups then 100 calls each. Other apps were running. |
| Scope | Preloaded 32-bit input through raw outputs in system memory, including transfers. Excludes media decoding, preprocessing and mask reconstruction. |
| Statistics | Median across trials. Throughput divides inputs by loop time. p95 and p99 use nearest rank within each trial. |
| Startup | Model read, session and device setup. Accuracy runs prime driver caches. |
| RAM | Windows peak working set including startup. Separate pass with 40 calls after warm-up. |
| VRAM | Process-local video memory across adapters via DXGI. Sampling every 5 ms can miss short peaks. |
| Rust allocations | Separate build, all threads. 0.01 means one request in 100 calls. Steelix WGPU includes command recording. |
| ONNX Runtime pool | Requests can reuse memory. Native CPU counters via `AllocatorGetStats`. WebGPU device counters unavailable. |

</details>

## Reproduce

| Required | Source |
| --- | --- |
| Tools | Rust, Python 3.11+, FFmpeg and ONNX Runtime with WebGPU |
| Photos and audio | [BoquilaHub test assets](https://github.com/boquila/boquilahub/tree/main/tests/assets) in `../boquilahub/tests/assets` |
| Hub models | [DINOv3](https://huggingface.co/boquila/dino/resolve/main/dinov3-vits16.bq) and [Perch v2](https://huggingface.co/boquila/perch/resolve/main/perch-v2.bq) in `../boquilahub/models` |
| YOLO26n-seg | [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) in `target/suite/`. Export with Ultralytics 8.4.90 and ONNX Slim 0.1.94. |

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib ultralytics==8.4.90 onnxslim==0.1.94
python -c "from ultralytics import YOLO; YOLO('target/suite/yolo26n-seg.pt').export(format='onnx',opset=19,imgsz=640,device='cpu',batch=1,simplify=True,end2end=False)"
python tools/benchmark_performance.py
```

| Check | Command |
| --- | --- |
| Check outputs only | `python tools/benchmark_performance.py --probe` |
| Redraw with Matplotlib | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| Check the live Hub model list, then list losses, ties and unresolved comparisons | `python tools/performance_gate.py` exits nonzero until every applicable metric is better and the Hub checks pass. |
