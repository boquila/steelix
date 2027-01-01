# Switching from ONNX Runtime WebGPU and CUDA to Steelix CUDA

**Steelix CUDA processed more inputs per second than the fastest available ONNX Runtime GPU path in 15/15 cases.** Other programs on this computer can affect small differences.

**ONNX Runtime CUDA** used [default settings](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32), which allow faster, lower-precision TF32 arithmetic. 15/15 cases exceeded the CPU reference limits. All Steelix CUDA cases passed. [See the output differences](performance-comparison.md#output-differences).

**Measurements reused from separate runs**

- 2026-12-29 ([6100b83](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a)) · ONNX Runtime CPU and WebGPU, Steelix CPU and WGPU

Within Steelix, CUDA won 15/15 against Steelix WGPU (Vulkan) and 15/15 against Steelix CPU.
The test used NVIDIA GeForce RTX 5080 and AMD Ryzen 9 9950X3D 16-Core Processor with 8 benchmark threads.

Steelix CUDA exceeded the per-value tolerance for 795 of 1,277,952 EmbeddingGemma token values. For each token (a piece of text), the 768 values passed the error and similarity checks as a group.
The [text passages](../tools/passages.json) averaged 55% padding. CUDA can reuse results for repeated rows, so longer text may scale differently.

![Throughput, load time, first result and warm median](assets/cuda-overview.png)

CUDA wins by GPU path were 15/15 against ONNX Runtime WebGPU/Vulkan, 15/15 against ONNX Runtime WebGPU/D3D12, 15/15 against ONNX Runtime CUDA. D3D12 means Direct3D 12. The [main chart](performance-comparison.md) identifies which GPU tests used CPU operations.
A dash marks an unavailable result. The latency and batching charts include the separate ONNX Runtime CUDA run. ONNX Runtime CUDA did not record RAM, VRAM or allocation counts.

![Warm median, p95 and p99 latency](assets/cuda-latency.png)

[Compare with ONNX Runtime](performance-comparison.md) · [Trial values](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [CUDA comparison checks](../tools/cuda_gate.py)

[Compare 520 more CUDA cases](cuda-study.md) · [Compare CUDA revisions and check the default build](cuda-development.md) · [All performance checks](gate-findings.json)

![Throughput relative to batch 1](assets/cuda-batching.png)

![Peak RAM, sampled video memory and allocations per call](assets/cuda-resources.png)

Windows totals the benchmark process’s local video memory across adapters. The sampler waits 5 ms between queries and may miss short peaks.

### Raw YOLO26n-seg differences

Steelix CUDA vs ONNX Runtime CPU. Lower absolute differences are better. Each output and column has its own scale.
The check includes every score, even below 0.001. The limit for each value is 0.0001 plus 0.01% of the absolute CPU value.

```text
Output           Batch  Largest difference       Mean difference          Over limit
Detections           1  ███         0.00128174   █████████  1.05445e-06            0
Detections           4  ██████████  0.00398254   ██████████ 1.17869e-06            0
Detections           8  ██████████  0.00398254   ██████████ 1.18911e-06            0
Mask prototypes      1  █████      7.80821e-06   █████████  4.26958e-07            0
Mask prototypes      4  ██████████ 1.49012e-05   ██████████ 4.74099e-07            0
Mask prototypes      8  ██████████ 1.56164e-05   ██████████ 4.82659e-07            0
```

Across the three batches, all 1,629 candidate boxes with a top class score of at least 0.001 in either result matched the CPU reference within tolerance. No top score crossed that threshold, and the winning class agreed for every such box.

<details>
<summary>How to read the measurements</summary>

- A batch groups inputs in one call. An input is an image, a five-second audio clip or a text passage.
- The GPU ratio divides each median rate by the best available ONNX Runtime GPU median for the same model and batch. A ratio of 1× means equal throughput. Ratios share one scale. Time and throughput scales vary by model.
- Steelix CUDA [`8f552a00`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816) and ONNX Runtime used the [same verified models and inputs](../tools/study.json). ONNX Runtime 1.27.0 CPU supplied the reference answers. Steelix looked up EmbeddingGemma tokens on the CPU before uploading them. [CUDA matrix precision](runtime.md#cuda) includes 32-bit accumulation on Tensor Cores when weights fit exactly in BF16.
- Accuracy checks ran before timing. The CUDA driver could reuse compiled kernels from its cache. A first run with an empty cache can take longer.
- Each timing is the median across three trials of 100 calls after ten warm-up calls. Memory and allocations use separate passes. GPU utilization readings were incomplete. CPU load and GPU board power were also sampled.
- Rust counts allocations in Rust code. Microsoft AddressSanitizer (ASan) counts heap requests it can observe, including resizes. These counts overlap. Drivers may bypass ASan.

</details>
