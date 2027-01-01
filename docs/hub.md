# BoquilaHub · 54 ONNX models

**Steelix CUDA had lower warm latency in 160/162 cases. Both CUDA output checks passed in 10/162.** Steelix CUDA flagged 8 cases and ONNX Runtime CUDA flagged 152. ONNX Runtime CUDA used CPU operations in 58 cases. ONNX Runtime CUDA was faster on dinov3-vitl16 (batches 4, 8).

**Steelix won 306/306 median latency comparisons** in the paired CPU and Vulkan trials (Steelix WGPU vs ONNX Runtime WebGPU). 18 Vulkan pairs unavailable. Wins require ≥1.10× speedup, a lead every trial and passing output checks. WebGPU timings include any CPU operations.

Both runtimes exceeded tolerance on CAI UK YOLO10x, CAI UK YOLO26x. The CPU and Vulkan paths matched detections scoring ≥0.001 on four photos. ONNX Runtime CPU optimizations also shifted lower scores.
- **ONNX Runtime WebGPU/Vulkan and ONNX Runtime WebGPU/D3D12 unavailable in GPU-only runs** on 18 models.

The CUDA measurements come from separate feature builds available through the [standalone benchmark](https://github.com/boquila/steelix/tree/steelix-bench). An asterisk marks a raw output difference. A dash means no measurement.

![Median time per input and runtime ratios on CPU, Vulkan and CUDA at batch 1](assets/hub-batch-1.png)

## CUDA timings and memory · 36 models

[Latency and resource charts](assets/hub-cuda-details-1.svg) for batch 1 · [Batch 2](assets/hub-cuda-details-2.svg) · [Batch 4](assets/hub-cuda-details-4.svg) · [Batch 8](assets/hub-cuda-details-8.svg)

[CUDA data](cuda-measurements.csv.gz) · [Steelix CUDA trials](steelix-cuda.json.gz) · [ONNX Runtime CUDA trials](ort-cuda.json.gz) · [Output checks and run history](https://github.com/boquila/steelix/blob/98eb30358023781d16caed530eb648e2a36d115b/docs/cuda-study.md)

## Point clouds · startup and latency

**Point cloud output differences** · Steelix CUDA 0/18 · ONNX Runtime CUDA 16/18. ONNX Runtime CUDA used CPU operations on 18 models. [Separate CUDA measurements](cuda-measurements.csv.gz).

![Throughput, load, first and warm times](assets/hub-profiles-speed.png)

<details>
<summary>Earlier comparison · both runtimes used GPU and CPU</summary>

[Steelix `86f8975` and ONNX Runtime](https://github.com/boquila/steelix/blob/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/hub.md) · WebGPU outputs differed on three models. Steelix used more RAM on three.

![Earlier paired timings](https://raw.githubusercontent.com/boquila/steelix/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/assets/hub-profiles-speed.png)

</details>

p95 and p99 both measure each trial’s slowest call.

![Warm latency](assets/hub-profiles-latency.png)

## Point clouds · memory and allocations

Separate 5-call passes. Rust and Windows heap counts overlap. Pool requests can reuse storage.

![Peak RAM and graphics memory](assets/hub-profiles-memory.png)

![Rust allocations](assets/hub-profiles-allocations.png)

![Windows heap counts](assets/hub-profiles-heap.png)

<details>
<summary>Output checks and profiles</summary>

![Differences from ONNX Runtime CPU](assets/hub-profiles-errors.png)

CPU, Steelix WGPU and ONNX Runtime WebGPU · [Trials](hub-profiles.json) · [Measurements](hub-profiles.csv) · [Losses, ties and gaps](hub-profiles-audit.csv)

Steelix CPU and WGPU `6beae006f9a6` · 3 trials × 10 calls after 2 warm-ups, rotating order.

</details>

## Batching

On CPU and Vulkan, Steelix ran whole batches. ONNX Runtime ran 23 fixed-size exports sequentially. It retried OWL sequentially after a batch error. Steelix gained more from batching in 39/78 comparisons on CPU and Vulkan. Gains compare each runtime’s throughput with batch 1. One scan counts as one input.

Steelix CUDA split 16 requests into smaller groups and ONNX Runtime CUDA split 72. The timings include every input in the request. Of the 10 cases that passed both CUDA checks, 4 ran the full batch on both runtimes without CPU operations. A † marks a split batch. The individual batch plots show the number of inputs per call.

![Throughput gains on variable batches](assets/hub-batching.png)

<details>
<summary>Batch 2</summary>

![Median time per input and runtime ratios on CPU, Vulkan and CUDA at batch 2](assets/hub-batch-2.png)

</details>

<details>
<summary>Batch 4</summary>

![Median time per input and runtime ratios on CPU, Vulkan and CUDA at batch 4](assets/hub-batch-4.png)

</details>

<details>
<summary>Batch 8</summary>

![Median time per input and runtime ratios on CPU, Vulkan and CUDA at batch 8](assets/hub-batch-8.png)

</details>

<details>
<summary>Method and reproduction</summary>

| Setting | Value |
| --- | --- |
| Hardware | AMD Ryzen 9 9950X3D 16-Core Processor · 8 inference threads · NVIDIA GeForce RTX 5080 · Windows-11-10.0.26300-SP0 |
| [CPU and Vulkan batch timings](hub-results.json) | ONNX Runtime rel-1.31.0 · [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) · 5 trials × 5 calls after 2 warm-ups. Preloaded inputs to readable outputs. |
| [Point cloud trials](hub-profiles.json) | 3 trials × 10 calls after 2 warm-ups. Only batch 1. |
| [Separate CUDA runs](https://github.com/boquila/steelix/blob/98eb30358023781d16caed530eb648e2a36d115b/docs/cuda-study.md) | ONNX Runtime CUDA on 30 December 2026 and Steelix CUDA on 1 January 2027. Same graphs, inputs, host, NVIDIA driver 610.88 and timing protocol for each case. The archives retain revisions and worker hashes. |
| Ratio | ONNX Runtime ÷ Steelix time. Each bar shows the median of trial medians divided by the requested batch size. Above 1× favors Steelix. |
| Checks | Exact names, shapes, integers and masks. Float tolerance `0.0001 × (1 + abs(reference))`. The four-photo checks apply only to CPU and Vulkan. |
| Reference | ONNX Runtime CPU 1.27.0 for the paired batches. The CUDA runs used CPU references from 1.27.0 and 1.31.0, which agreed within tolerance on these models. The species sample also appeared in training. |
| — | No measurement. |

Redraw the saved plots with `python tools/plot_bench.py`. For new measurements, use [steelix-bench](../tools/ultralytics/README.md#boquilahub) with `--study hub` or `--study clouds`. [Models and inputs](../tools/study.json)

</details>
