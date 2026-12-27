# BoquilaHub · 54 ONNX models

**Steelix won 306/306 median latency comparisons** on CPU and Vulkan (Steelix WGPU vs ONNX Runtime WebGPU). 18 Vulkan pairs unavailable. Timings include any CPU operations used by WebGPU. Wins require ≥1.10× speedup, a lead every trial and passing output checks.

Both runtimes exceeded tolerance on CAI UK YOLO10x, CAI UK YOLO26x. All measured paths matched detections scoring ≥0.001 on four photos. ONNX Runtime CPU optimizations also shifted lower scores.
- **ONNX Runtime WebGPU/Vulkan and ONNX Runtime WebGPU/D3D12 unavailable in GPU-only runs** on 18 models.

![Time and speedup per input](assets/hub-batch-1.png)

## Startup and latency

![Throughput, load, first and warm times](assets/hub-profiles-speed.png)

<details>
<summary>Earlier comparison · both runtimes used GPU and CPU</summary>

[Steelix `86f8975` and ONNX Runtime](https://github.com/boquila/steelix/blob/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/hub.md) · WebGPU outputs differed on three models. Steelix used more RAM on three.

![Earlier paired timings](https://raw.githubusercontent.com/boquila/steelix/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/assets/hub-profiles-speed.png)

</details>

p95 and p99 both measure each trial’s slowest call.

![Warm latency](assets/hub-profiles-latency.png)

## Memory and allocations

Separate 5-call passes. Rust and Windows heap counts overlap. Pool requests can reuse storage.

![Peak RAM and graphics memory](assets/hub-profiles-memory.png)

![Rust allocations](assets/hub-profiles-allocations.png)

![Windows heap counts](assets/hub-profiles-heap.png)

<details>
<summary>Output checks and profiles</summary>

![Differences from ONNX Runtime CPU](assets/hub-profiles-errors.png)

[Trials](hub-profiles.json) · [Measurements](hub-profiles.csv) · [Losses, ties and gaps](hub-profiles-audit.csv)

Steelix `6beae006f9a6` · 3 trials × 10 calls after 2 warm-ups, rotating order.

</details>

## Batching

Steelix ran whole batches. ONNX Runtime ran 23 fixed-size exports sequentially. It retried OWL sequentially after a batch error. Steelix gained more from batching in 39/78 comparisons. Gains compare each runtime’s throughput with batch 1. One scan counts as one input.

![Throughput gains on variable batches](assets/hub-batching.png)

<details>
<summary>Batch 2</summary>

![Time and speedup at batch 2](assets/hub-batch-2.png)

</details>

<details>
<summary>Batch 4</summary>

![Time and speedup at batch 4](assets/hub-batch-4.png)

</details>

<details>
<summary>Batch 8</summary>

![Time and speedup at batch 8](assets/hub-batch-8.png)

</details>

<details>
<summary>Method and reproduction</summary>

| Setting | Value |
| --- | --- |
| Hardware | AMD Ryzen 9 9950X3D 16-Core Processor · 8 inference threads · NVIDIA GeForce RTX 5080 · Windows-11-10.0.26300-SP0 |
| [Batch timings](hub-results.json) | ONNX Runtime rel-1.31.0 · [Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) · 5 trials × 5 calls after 2 warm-ups. Preloaded inputs to readable outputs. |
| Speedup | ONNX Runtime ÷ Steelix time, median of trial medians |
| Checks | Steelix on both backends, ONNX Runtime on the tested backend. Exact names, shapes, integers and masks. Float tolerance `0.0001 × (1 + abs(reference))`. |
| Reference | ONNX Runtime CPU per input (Python 1.27.0 for batches). The species sample also appeared in training. |
| — | No measurement. |

[Inputs](../tools/study.json) · [Reproduce](../tools/ultralytics/README.md#boquilahub) · Redraw with `python tools/study_report.py --render`.

</details>
