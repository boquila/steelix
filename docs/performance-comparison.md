# Steelix vs ONNX Runtime

**YOLO11n-seg · 640 × 640 · 2026-12-20**

Bold wins within each device. ORT means ONNX Runtime.

| Images at once | Steelix backend | Images/s ↑ | ONNX Runtime backend | Images/s ↑ | Steelix change |
| ---: | --- | ---: | --- | ---: | ---: |
| 1 | CPU | **94.7** | CPU | 78.7 | +20.3% |
| 4 | CPU | **88.0** | CPU | 73.6 | +19.6% |
| 1 | WGPU (Vulkan) | **264.0** | WebGPU | 170.9 | +54.4% |
| 4 | WGPU (Vulkan) | **452.9** | WebGPU | 276.9 | +63.5% |

## 1 image per call

| Lower is better ↓ | Steelix CPU | ORT CPU | Steelix WGPU (Vulkan) | ORT WebGPU |
| --- | ---: | ---: | ---: | ---: |
| Typical time | **10.48 ms** | 12.56 ms | **3.76 ms** | 5.82 ms |
| 95% finish within (p95) | **11.20 ms** | 14.67 ms | **3.99 ms** | 6.20 ms |
| 99% finish within (p99) | **11.78 ms** | 15.61 ms | **4.05 ms** | 6.36 ms |
| Startup to first result | **29.53 ms** | 76.54 ms | **259.00 ms** | 486.61 ms |
| Peak RAM | **72.0 MiB** | 158.8 MiB | 166.0 MiB | **147.9 MiB** |
| Peak GPU memory | — | — | 216.0 MiB | **164.3 MiB** |

## 4 images per call

| Lower is better ↓ | Steelix CPU | ORT CPU | Steelix WGPU (Vulkan) | ORT WebGPU |
| --- | ---: | ---: | ---: | ---: |
| Typical time | **45.31 ms** | 53.80 ms | **8.82 ms** | 14.40 ms |
| 95% finish within (p95) | **46.56 ms** | 57.81 ms | **8.98 ms** | 15.28 ms |
| 99% finish within (p99) | **46.99 ms** | 60.17 ms | **9.06 ms** | 15.78 ms |
| Startup to first result | **66.87 ms** | 115.63 ms | **273.66 ms** | 515.00 ms |
| Peak RAM | **231.4 MiB** | 505.0 MiB | **188.1 MiB** | 208.2 MiB |
| Peak GPU memory | — | — | 466.1 MiB | **435.4 MiB** |

## Memory allocations per call

**Rust counts only.** ORT's native code and GPU drivers use separate allocators, so these counts cannot rank total allocations.

| Backend | Images | Runtime | New allocations | Resizes | Frees | Bytes allocated |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| CPU | 1 | Steelix | 0.01 | 0 | 0.01 | 15.2 |
| CPU | 1 | ONNX Runtime | 5 | 0 | 5 | 720 |
| CPU | 4 | Steelix | 0.01 | 0 | 0.01 | 15.2 |
| CPU | 4 | ONNX Runtime | 5 | 0 | 5 | 720 |
| WGPU (Vulkan) | 1 | Steelix | 274 | 21 | 274 | 76,576 |
| WebGPU | 1 | ONNX Runtime | 5 | 0 | 5 | 720 |
| WGPU (Vulkan) | 4 | Steelix | 274 | 21 | 274 | 76,576 |
| WebGPU | 4 | ONNX Runtime | 5 | 0 | 5 | 720 |

<details>
<summary>How to read allocations · ORT native counters</summary>

| Counter | What it counts |
| --- | --- |
| New allocations | Requests for heap memory, averaged over 100 calls. 0.01 means one request in 100 calls. |
| Steelix WGPU | Includes command recording. Image and model buffers are reused. |
| ORT Rust | Covers the Rust binding only. |
| ORT arena | Requests to the native memory pool. It can reuse existing space. |
| — | Unavailable or inapplicable. ORT WebGPU supplied no native allocation counts. |

| ORT backend | Images | CPU pool requests per call | Pool expansions per call |
| --- | ---: | ---: | ---: |
| CPU | 1 | 6.0 | 0.0 |
| CPU | 4 | 6.0 | 0.0 |
| WebGPU | 1 | 2.0 | 0.0 |
| WebGPU | 4 | 2.0 | 0.0 |

</details>

## Charts

![Typical time, p95 and p99 in milliseconds.](assets/inference-latency.png)
![Peak RAM and GPU memory in MiB.](assets/inference-memory.png)

<details>
<summary>Timing ranges and model loading</summary>

| Backend | Images | Runtime | Images/s, min–max ↑ | Mean time ↓ | Load only ↓ |
| --- | ---: | --- | ---: | ---: | ---: |
| CPU | 1 | Steelix | 91.6–94.8 | 10.56 ms | 15.63 ms |
| CPU | 1 | ONNX Runtime | 71.1–78.9 | 12.71 ms | 57.78 ms |
| CPU | 4 | Steelix | 88.0–88.2 | 45.45 ms | 15.33 ms |
| CPU | 4 | ONNX Runtime | 73.5–74.9 | 54.37 ms | 57.88 ms |
| WGPU (Vulkan) | 1 | Steelix | 263.1–264.4 | 3.79 ms | 253.66 ms |
| WebGPU | 1 | ONNX Runtime | 170.4–171.3 | 5.85 ms | 238.97 ms |
| WGPU (Vulkan) | 4 | Steelix | 452.1–453.3 | 8.83 ms | 261.83 ms |
| WebGPU | 4 | ONNX Runtime | 276.8–282.5 | 14.44 ms | 244.92 ms |

</details>

<details>
<summary>Output accuracy · all values checked</summary>

| Backend | Images | Runtime | Largest box output error ↓ | Largest mask output error ↓ | Values outside tolerance ↓ |
| --- | ---: | --- | ---: | ---: | ---: |
| CPU | 1 | Steelix | 0.00234985 | 2.35438e-05 | 0 |
| CPU | 1 | ONNX Runtime | 0 | 0 | 0 |
| WGPU (Vulkan) | 1 | Steelix | 0.00244141 | 2.55108e-05 | 0 |
| WebGPU | 1 | ONNX Runtime | 0.000930786 | 2.20537e-05 | 0 |
| CPU | 4 | Steelix | 0.00241089 | 4.40478e-05 | 0 |
| CPU | 4 | ONNX Runtime | 0 | 0 | 0 |
| WGPU (Vulkan) | 4 | Steelix | 0.00244141 | 4.3869e-05 | 0 |
| WebGPU | 4 | ONNX Runtime | 0.00247192 | 2.2471e-05 | 0 |

</details>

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
