# Steelix CUDA on five models

**Steelix CUDA processed more inputs per second than the fastest available ONNX Runtime GPU backend in 15/15 cases.** Each case pairs a model with a batch of 1, 4 or 8 inputs.

Steelix CUDA passed all output checks. ONNX Runtime CUDA exceeded the [CPU reference limits](performance-comparison.md#output-differences) in 15/15 cases and ran some operations on CPU in 9/15. Its [default settings](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32) allow lower-precision TF32 arithmetic. All timings are included.

For EmbeddingGemma, 795 of 1,277,952 Steelix CUDA token values exceeded the individual limit. Each token’s 768 values passed the error and similarity checks as a group. The [passages](../tools/passages.json) averaged 55% padding. Steelix reuses repeated rows, so longer text may scale differently.

![Throughput, load time, first result and warm median](assets/cuda-overview.png)

![Warm median, p95 and p99 latency](assets/cuda-latency.png)

![Throughput relative to batch 1](assets/cuda-batching.png)

## YOLO26n-seg output differences

Steelix CUDA vs ONNX Runtime 1.27.0 CPU. All 1,629 boxes scoring at least 0.001 in either result matched within tolerance across the three batches. None crossed the cutoff or changed its top class.
The check includes every score, even below 0.001. Each value may differ by 0.0001 plus 0.01% of the absolute CPU value. Lower is better. Each output and column has its own scale.

```text
Output           Batch  Largest difference       Mean difference          Over limit
Detections           1  ███         0.00128174   █████████  1.05445e-06            0
Detections           4  ██████████  0.00398254   ██████████ 1.17869e-06            0
Detections           8  ██████████  0.00398254   ██████████ 1.18911e-06            0
Mask prototypes      1  █████      7.80821e-06   █████████  4.26958e-07            0
Mask prototypes      4  ██████████ 1.49012e-05   ██████████ 4.74099e-07            0
Mask prototypes      8  ██████████ 1.56164e-05   ██████████ 4.82659e-07            0
```

## Memory and allocations

ONNX Runtime CUDA did not record RAM, VRAM or allocation counts. Windows totals the process’s video memory across adapters. The sampler waits 5 ms between queries and may miss short peaks.

![Peak RAM, sampled video memory and allocations per call](assets/cuda-resources.png)

<details>
<summary>Setup and separate runs</summary>

- Both runtimes used the [same verified graphs and inputs](../tools/study.json) on the same GPU and driver. Steelix looked up text tokens on CPU before upload.
- NVIDIA GeForce RTX 5080 · AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads.
- Steelix CUDA · 2027-01-02 [`360c268`](https://github.com/boquila/steelix/commit/360c268f609775bab4b088c15aaaac00c5cd2e19). [Matrix precision](runtime.md#cuda) · On SM80+, eligible products with exact BF16 weights accumulate in FP32. GPU checks can permit two FP16 input terms in place of three BF16 terms.
- ONNX Runtime CUDA · 2026-12-29 [`1d40f19`](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451).
- Ratios use the fastest available ONNX Runtime GPU median per case. A dash means unavailable. D3D12 means Direct3D 12.
- Timings include transfers and show the median of three trials with ten warm-ups and 100 calls each. Output checks can warm the CUDA driver cache. An empty cache can slow the first call. Other programs can affect small differences. GPU utilization readings were incomplete.
- Memory and allocations used separate passes. Rust and AddressSanitizer (ASan) heap counts overlap. Drivers may bypass ASan.

**Measurements reused from separate runs**

- 2026-12-29 ([6100b83](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a)) · ONNX Runtime CPU and WebGPU

</details>

[All backends](performance-comparison.md) · [520 more CUDA cases](cuda-study.md) · [CUDA revisions](cuda-development.md)

[Trials](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [CUDA checks](../tools/cuda_gate.py) · [All checks](gate-findings.json)
