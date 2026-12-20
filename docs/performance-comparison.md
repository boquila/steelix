# Switching from ONNX Runtime to Steelix

**Steelix processed more inputs per second in 18 of 18 comparisons.** 36/36 output checks passed.

Each pair used the same ONNX file and inputs on the same PC. A batch groups 1, 4 or 8 inputs into one call. DINOv3 compares Steelix WGPU (Vulkan HAL) with ONNX Runtime WebGPU + CPU.

![Inputs per second, trial ranges and percentage change from ONNX Runtime](assets/performance-overview.png)

[Startup](#model-load-times) · [Latency](#warm-latency) · [Batching](#batching) · [Memory](#memory) · [All metrics](#all-metrics) · [ONNX case study](hub.md)

## Model load times

![Load, first result including loading and median warm result in milliseconds](assets/performance-load-times.png)

## Warm latency

![Mean, median, p95 and p99 milliseconds per batch after warm-up](assets/performance-latency.png)

## Batching

![Throughput at batches 4 and 8 relative to each runtime’s own batch 1](assets/performance-batching.png)

## Memory

![Peak system RAM and video memory in MiB](assets/performance-memory.png)

## All metrics

**Allocation counts cover different scopes.** The Rust counters miss ONNX Runtime’s native code and both runtimes’ driver activity. Total allocation counts remain unknown.

![Which runtime leads in each case, including ties and missing data](assets/performance-by-metric.png)

[Trials (CSV)](performance-comparison.csv) · [Raw timings, counters and output errors (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

<details>
<summary>Allocations and memory reuse</summary>

![Rust heap requests, resizes, frees and bytes per call](assets/performance-allocations.png)

![ONNX Runtime native CPU pool requests and expansions per call](assets/performance-arena.png)

</details>

<details>
<summary>Output accuracy</summary>

![Maximum and mean absolute errors and values outside tolerance](assets/performance-accuracy.png)

</details>

<details>
<summary>Hardware, inputs and measurement method · 2026-12-20</summary>

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads · Windows-11-10.0.26300-SP0 |
| Steelix [`37ea3cc`](https://github.com/boquila/steelix/commit/37ea3cc45e3abe17161b84aeb5526eb02c413c9f) | WGPU · NVIDIA GeForce RTX 5080 (Vulkan HAL) |
| ONNX Runtime `rel-1.31.0` | WebGPU · NVIDIA GeForce RTX 5080 · graphics API unreported. CPU fallback allowed only for DINOv3. |
| Batch setup | Steelix fixes input dimensions at load time. ONNX Runtime uses the original dynamic dimensions for DINOv3 and Perch. |
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batches 4 and 8 use temporary copies with updated batch dimensions, reshape and resize constants. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Produces 384 numbers describing each image. |
| Perch v2 | Five-second mono clips at 32 kHz. Three from `bird.mp3`, four from `audio.mp3` and one from `combined.mp3`. |
| Images | `img.jpg`, then `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg` for batch 4. Batch 8 adds horizontal flips of those four. |
| Accuracy | Each input separately on the original ONNX graph with Python ONNX Runtime 1.27.0 CPU. Check names, shapes and every value. |
| Tolerance | Absolute error ≤ `0.0001 + 0.0001 × abs(reference)`. Mean error shows the largest mean absolute error across outputs. |
| Timing | 3 fresh processes per case, alternating runtime order. 10 warm-ups then 100 calls each. Other apps were running. |
| Scope | Preloaded 32-bit input through raw outputs in system memory, including transfers. Excludes media decoding, preprocessing and mask reconstruction. |
| Statistics | Median across trials. Throughput divides inputs by loop time. p95 and p99 use nearest rank within each trial. |
| Startup | Model read, session and device setup. Both runtimes use the same isolated NVIDIA shader cache, primed by accuracy runs. Warm result is the median after 10 warm-up calls. |
| RAM | Windows peak working set including startup. Separate pass with 40 calls after warm-up. |
| VRAM | Process-local video memory across adapters via DXGI. Sampling every 5 ms can miss short peaks. |
| Rust allocations | Separate build, all threads. 0.01 means one request in 100 calls. Steelix WGPU replays recorded Vulkan commands. |
| ONNX Runtime pool | Requests can reuse memory. Native CPU counters via `AllocatorGetStats`. WebGPU device counters unavailable. |

</details>

## Reproduce

| Required | Source |
| --- | --- |
| Tools | Rust, Python 3.11+, FFmpeg and ONNX Runtime with WebGPU |
| ONNX files, photos and audio | `tools/study.py` prepares DINOv3 and Perch v2 in `target/study/models` and inputs in `target/study/assets`. |
| YOLO26n-seg | [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) in `target/suite/`. Export with Ultralytics 8.4.90 and ONNX Slim 0.1.94. |

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib ultralytics==8.4.90 onnxslim==0.1.94
python tools/study.py --only dinov3-vits16 perch-v2
python -c "from ultralytics import YOLO; YOLO('target/suite/yolo26n-seg.pt').export(format='onnx',opset=19,imgsz=640,device='cpu',batch=1,simplify=True,end2end=False)"
python tools/benchmark_performance.py
```

| Check | Command |
| --- | --- |
| Check outputs only | `python tools/benchmark_performance.py --probe` |
| Redraw with Matplotlib | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| Audit comparisons | `python tools/performance_gate.py` flags losses, nonzero ties and missing measurements. It reports zero allocation ties and verified low-score detector differences separately. |
