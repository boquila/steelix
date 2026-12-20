# Boquila Hub

**36/36 models ran on Steelix CPU and WGPU (Vulkan HAL). 34/36 matched within tolerance at both batch sizes.**

[Catalog](https://boquila.org/hub) · [Raw timings and errors](hub-results.json) · [YOLO26n-seg, DINOv3 and Perch v2 benchmarks](performance-comparison.md)

![Median latency and speedup for one sample on Steelix and ONNX Runtime](assets/hub-batch-1.png)

**CAI UK YOLO10x and YOLO26x** return different box rows for nearly tied scores. Both count as raw-output failures. On four photos, both Steelix backends matched every detection scoring at least 0.001. Changing only ONNX Runtime CPU graph optimizations also moved lower-scoring boxes.

## Two samples

**32/36 models process both samples together.** The others reuse a single-sample session. Call `session.execution_batch_size()` to check.

![Throughput gain from batching on models with a variable batch size](assets/hub-batching.png)

![Median latency and speedup for two samples on Steelix and ONNX Runtime](assets/hub-batch-2.png)

<details>
<summary>How to read the results</summary>

| Measure | Method |
| --- | --- |
| Throughput gain | Inputs per second at batch 2 divided by the same runtime’s rate at batch 1. Only variable-batch exports appear. |
| Speedup | ONNX Runtime (ORT) median time divided by Steelix median time. Above 1× favors Steelix. |
| Timing | Two warm-ups, five measured calls, one process per case. The win count uses unrounded medians. Small differences may be noise. |
| Hardware | Ryzen 9 9950X3D, 8 threads, Windows, RTX 5080 |
| Devices | Steelix WGPU (Vulkan HAL) and ORT 1.31 WebGPU with CPU fallback disabled first. ‡ marks a retry with WebGPU + CPU like BoquilaHub. A dash means no comparable timing. |
| Inputs | FP32, seeded random values. HerdNet uses 512 × 512 pixels. AudioBirds uses 469 time steps. |
| Reference | Each sample separately in Python ONNX Runtime 1.27 CPU. Check names, shapes and every value against `0.0001 + 0.0001 × abs(reference)`. |
| Batches | Original Hub exports. Only dynamic-batch exports are timed with ORT at batch 2. |
| Scope | Preloaded input through host-readable outputs. Excludes model load and preprocessing. |

</details>

## Reproduce

Install the [benchmark dependencies](performance-comparison.md#reproduce). The runner uses local BoquilaHub models and downloads missing files into `target/hub`.

```sh
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
python tools/hub.py steelix cpu --batch 1
```

| Task | Command or option |
| --- | --- |
| Full sweep | Run each combination of `steelix` or `ort`, `cpu` or `wgpu`, and `--batch 1` or `--batch 2`. |
| One model | Add `--only dinov3-vits16` |
| CAI photos | Run both Steelix backends with `--photos ../boquilahub/tests/assets --warmup 1 --runs 1` |
| Publish | `python tools/hub_report.py` |
| Redraw saved results | `python tools/hub_report.py --render` |

Execution failures and raw mismatches return a nonzero exit code after the sweep.
