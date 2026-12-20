# Steelix vs ONNX Runtime

**YOLO11n-seg · 640 × 640 · 2026-12-20**

![Batch 1: Steelix CPU 94.7 vs ONNX Runtime CPU 78.7 images/s. Batch 4: Steelix CPU 88.0 vs ONNX Runtime CPU 73.6 images/s. Batch 1: Steelix WGPU (Vulkan) 264.0 vs ONNX Runtime WebGPU 170.9 images/s. Batch 4: Steelix WGPU (Vulkan) 452.9 vs ONNX Runtime WebGPU 276.9 images/s](assets/inference-throughput.png)

![Median, p95 and p99 per batch in milliseconds.](assets/inference-latency.png)

![Peak system RAM and GPU memory in MiB.](assets/inference-memory.png)

![Load time, time to first result and average prediction time.](assets/inference-startup.png)

## Allocations

**Rust counts only.** ONNX Runtime's native code and GPU drivers use separate allocators. These counts cannot rank total allocations.

![Rust heap allocations, resizes, frees and bytes per call.](assets/inference-allocations.png)

<details>
<summary>How to read allocations · ONNX Runtime native counters</summary>

| Counter | What it counts |
| --- | --- |
| New allocations | Heap requests averaged over 100 calls. 0.01 means one request in 100 calls. |
| Steelix WGPU | Includes command recording. Image and model buffers are reused. |
| ONNX Runtime Rust | Covers the Rust binding only. |
| ONNX Runtime arena | Requests to the native memory pool. It can reuse existing space. |

![Native CPU pool requests and expansions for ONNX Runtime CPU and WebGPU.](assets/inference-arena.png)

</details>

## Accuracy

![Maximum absolute errors and number of output values outside tolerance.](assets/inference-accuracy.png)

<details>
<summary>Hardware and methodology</summary>

| Setting | Details |
| --- | --- |
| System | AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads · Windows-11-10.0.26300-SP0 |
| Steelix [`5d2573e`](https://github.com/boquila/steelix/commit/5d2573edc5b46166d00ff7400a420aae5c9b34da) | WGPU · NVIDIA GeForce RTX 5080 (Vulkan) |
| ONNX Runtime `rel-1.31.0` | WebGPU execution provider · NVIDIA GeForce RTX 5080 · CPU fallback disabled · underlying graphics API unreported |
| Model | BoquilaHub YOLO11n-seg · opset 19 · 32-bit floats |
| 1 image | Original model and `img.jpg` |
| 4 images | Adds `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg`. A temporary copy changes only batch dimensions and reshape constants. |
| Reference | Each photo separately on the original model with Python ORT 1.27.0 CPU. Check names, shapes and every output value. |
| Tolerance | Absolute error ≤ `0.0001 + 0.0001 × abs(reference)` |
| Timing | 3 fresh processes per runtime and workload, alternating order. 10 warm-ups then 200 calls per process. Other apps were running. |
| Scope | Preloaded RGB images through raw outputs in system memory, including GPU transfers. Excludes image processing and mask reconstruction. |
| Statistics | Median across trials. Typical time is the median within each trial. p95 and p99 use nearest rank. Throughput divides images by total loop time. |
| Startup | Model file read, session creation and device setup. Output checks prime driver caches before timing. |
| RAM | Windows peak process working set, including startup. Separate pass with 40 calls after warm-up. |
| GPU memory | DXGI local usage for the process across adapters, sampled every 5 ms at best. Short peaks may be missed. |
| Allocations | Separate build with Rust heap counters across all threads. Native ORT pool counters use `AllocatorGetStats`. |

</details>

## Reproduce

[Trial data (CSV)](performance-comparison.csv) · [Raw samples (JSON)](performance-comparison.json) · [Benchmark code](../tools/benchmark)

Use Python 3.11+, Rust, a WebGPU-capable ORT build and the BoquilaHub test assets.

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib
python tools/benchmark_performance.py --assets ../boquilahub/tests/assets
```

Rebuild the report from saved samples with `python tools/benchmark_performance.py --render docs/performance-comparison.json`.
