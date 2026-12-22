# Ultralytics · Switching ONNX runtimes

**Steelix led median throughput on CPU and Vulkan for every model and batch size.** Timings include cases with [prediction differences](#output-checks).

Steelix WGPU and ONNX Runtime WebGPU both use Vulkan here. Some WebGPU operations ran on CPU. The [five-model comparison](performance-comparison.md) also tests Direct3D 12.

**[Empty Vulkan shader cache](#all-metrics)** · Steelix took longer to load and delivered the first prediction sooner for every model and batch. Peak RAM was usually higher in Steelix.

[**All 110 models in one scrollable plot**](assets/ultralytics-all.svg?raw=1) · Search with Ctrl+F · Batches 1, 4 and 8 · 100 timed calls per setting

[![Inputs per second, warm latency and gain at batches 1, 4 and 8](assets/ultralytics-overview.png)](assets/ultralytics-overview.png)

Each Ultralytics batch takes one call, whether it contains 1, 4 or 8 inputs. Compare bars within the same group and backend. Each model gets equal weight.

[Find a model](#find-a-model) · [All metrics](#all-metrics) · [Exact values and exceptions](ultralytics.csv) · [Raw trials and output checks](ultralytics.json.gz) · [Reproduce](../tools/ultralytics/README.md)

## All metrics

**Shared** lets the driver reuse GPU programs cached during validation. **Empty** measures first use in a separate sweep with a new NVIDIA shader cache for each launch. Both use fresh processes.

[![Steelix and ONNX Runtime wins, ties and missing results per metric](assets/ultralytics-metrics.png)](assets/ultralytics-metrics.png)

[**Scaling**](#batching-and-memory) compares each runtime with its own batch 1. A runtime can scale better and still process fewer inputs per second.

## Two case studies

[![Ultralytics and BoquilaHub throughput by batch strategy](assets/ultralytics-studies.png)](assets/ultralytics-studies.png)

Ultralytics used Steelix [`825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8). BoquilaHub used [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a). Both runs used the same PC, ONNX Runtime release and Vulkan library. Each gain compares the two runtimes within one study.

Ultralytics uses [preprocessed photos and crops](../tools/ultralytics/cases.py). BoquilaHub uses [random inputs from a fixed seed](../tools/benchmark_models.py) for timing and photos for separate detector checks.

| Group | Larger batches |
| --- | --- |
| Ultralytics | One call on both runtimes |
| [BoquilaHub](hub.md) · joint | Both runtimes process the full batch together |
| BoquilaHub · ORT serial | ONNX Runtime processes inputs one at a time for at least one setting |

Each trial times 20 batches after 3 warm-ups for Ultralytics and 5 batches after 2 warm-ups for BoquilaHub. With serial execution, a batch of 8 takes 8 calls.

## Startup and slower calls

**First result** includes loading and one inference. **Warm** is the median after warm-up. Bars show the geometric mean across models in each task.

[![Model load, first result and warm result in milliseconds with shared and empty shader caches](assets/ultralytics-load.png)](assets/ultralytics-load.png)

Sort 100 calls per model from fastest to slowest. **p95** is call 95 and **p99** is the second slowest. Each bar shows the geometric mean across models in one task.

[![Mean, median, p95 and p99 latency per batch](assets/ultralytics-latency.png)](assets/ultralytics-latency.png)

## Find a model

| Task | Inputs per second | Milliseconds per batch |
| --- | --- | --- |
| Detection | [Throughput](assets/ultralytics-detect.png) | [Median, p95 and p99](assets/ultralytics-detect-tails.png) |
| Instance masks | [Throughput](assets/ultralytics-segment.png) | [Median, p95 and p99](assets/ultralytics-segment-tails.png) |
| Pose | [Throughput](assets/ultralytics-pose.png) | [Median, p95 and p99](assets/ultralytics-pose-tails.png) |
| Classification | [Throughput](assets/ultralytics-classify.png) | [Median, p95 and p99](assets/ultralytics-classify-tails.png) |
| Rotated boxes & text | [Throughput](assets/ultralytics-obb.png) | [Median, p95 and p99](assets/ultralytics-obb-tails.png) |
| Semantic masks | [Throughput](assets/ultralytics-semantic.png) | [Median, p95 and p99](assets/ultralytics-semantic-tails.png) |
| Depth | [Throughput](assets/ultralytics-depth.png) | [Median, p95 and p99](assets/ultralytics-depth-tails.png) |
| Re-identification | [Throughput](assets/ultralytics-reid.png) | [Median, p95 and p99](assets/ultralytics-reid-tails.png) |
| Read text | [Throughput](assets/ultralytics-recognition.png) | [Median, p95 and p99](assets/ultralytics-recognition-tails.png) |
| Text orientation | [Throughput](assets/ultralytics-orientation.png) | [Median, p95 and p99](assets/ultralytics-orientation-tails.png) |

## Batching and memory

[![Throughput at batches 4 and 8 relative to batch 1](assets/ultralytics-batching.png)](assets/ultralytics-batching.png)

[![Peak RAM and highest sampled VRAM in MiB with shared and empty shader caches](assets/ultralytics-memory.png)](assets/ultralytics-memory.png)

[![Rust and Windows heap requests and bytes per call](assets/ultralytics-allocations.png)](assets/ultralytics-allocations.png)

The Rust allocator and AddressSanitizer (ASan) can count the same request. The [CSV](ultralytics.csv) lists these and ONNX Runtime’s memory pool separately.

## Output checks

[![Raw output checks against ONNX Runtime CPU](assets/ultralytics-accuracy.png)](assets/ultralytics-accuracy.png)

**Image API** · All 552 decoded checks across 92 models met the [application tolerances](../tools/ultralytics/compare.py). The [adapter](../tools/ultralytics/steelix.patch) and [original application](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) used the same photos. This check is separate from runtime timing.

<details>
<summary>How to read the differences</summary>

| Check | Meaning |
| --- | --- |
| Within tolerance | All outputs agree within absolute and relative tolerances of 0.0001. Task decisions match. |
| Low scores | Detections scoring at least 0.001 match. Small differences below the cutoff also occurred in the CPU control with optimizations disabled. |
| Reordered | The same detections appeared in a different order. The raw comparison still records a mismatch. |
| Raw difference | Values exceeded tolerance, including mixed reordering and score differences. |
| Prediction Δ | A decision changed, or a detection at or above 0.001 had a field outside tolerance after matching. Even a single changed pixel counts. |

The [CSV](ultralytics.csv) includes score cutoffs, changed decisions, similarity of tracking features and WebGPU node counts. The [archive](ultralytics.json.gz) keeps per-output checks, controls and image API errors.

</details>

<details>
<summary>Hardware, inputs and timing</summary>

- Steelix [`825631b`](https://github.com/boquila/steelix/commit/825631bad23047416ba9f589386c563dcd4d55d8) · ONNX Runtime `rel-1.31.0`
- Windows · AMD Ryzen 9 9950X3D 16-Core Processor · NVIDIA GeForce RTX 5080 (Vulkan HAL). Both CPU runners use eight threads.
- The same standalone FP32 graph and input bytes go to both runtimes. The [catalog](../tools/ultralytics/README.md) includes every ONNX download in the pinned app and both RT-DETR exports. Image models use fixed batches. Tracking and text helpers use their released dynamic graphs.
- A separate trace identifies operations that ONNX Runtime WebGPU assigned to the CPU with the [Vulkan build](../tools/ultralytics/README.md#match-the-graphics-api).
- The main timing test alternates runtime order across five trials. Each fresh process warms up three times before twenty timed calls. Throughput divides timed inputs by elapsed time. We take the median of five trials for throughput, load, first result, mean and median latency. Tail percentiles pool all 100 calls. Task plots use geometric means for rates and times and arithmetic means for memory and allocations.
- Timing includes transfers and ends with outputs available on the host. Loading, image preparation, drawing and profiling are separate. Separate ten-call passes measure memory, Rust allocations and the Windows heap. Memory includes startup.
- The [published procedure](../tools/ultralytics/README.md#reproduce-both-studies) measures **Shared** first. For **Empty**, each launch must write to a fresh NVIDIA shader cache. Startup uses the median of three launches. A fourth measures memory through startup, three warm-ups and ten calls. Windows may reuse model files in both tests.
- RAM uses the Windows peak working set. DXGI sums process-local video memory across adapters roughly every 5 ms and once at the end. Short VRAM spikes may go unobserved.
- Each runtime comparison appears on both rows of the CSV. Filter to one runtime to count outcomes.

</details>
