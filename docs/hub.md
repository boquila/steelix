# Case study · Switching ONNX runtimes

**Steelix won 288/288 median latency comparisons.** A win requires at least 1.10× ONNX Runtime’s median speed, a lead in all five trials and passing output checks.

All 36 models ran on Steelix CPU and WGPU (Vulkan HAL) at batches 1, 2, 4 and 8. 34/36 matched every raw value within tolerance. The [ForPT study](hub-point-clouds.md) measures one tree or forest sample per call separately.

**Steelix raw outputs outside tolerance** · CAI UK YOLO10x, CAI UK YOLO26x. ONNX Runtime CPU matched the reference. ONNX Runtime WebGPU/Vulkan also exceeded tolerance with CPU fallback allowed. Only boxes below 0.001 differed on these detectors. Both runtimes on both backends matched all detections scoring at least 0.001 on four photos. Changing ONNX Runtime CPU graph optimizations also moved low-scoring boxes.

**[Batching](#batching)** · Steelix gained more from batching in 39/78 comparisons on variable-batch models. Steelix processed all larger batches jointly. ONNX Runtime used one call per sample for 23 fixed-size exports. It also retried OWL one sample at a time after a batch error.

[Steelix `5e9a057`](https://github.com/boquila/steelix/commit/5e9a0577dff2589317635bb6ad2791bae84a106a) · [Model source](https://boquila.org/hub) · [Study inputs](../tools/study.json) · [Raw timings and errors](hub-results.json) · [Detailed benchmarks](performance-comparison.md) · [Ultralytics](ultralytics.md)

![Median latency and speedup for one sample on Steelix and ONNX Runtime](assets/hub-batch-1.png)

## Batching

Gains compare each runtime with its own single-input speed. † marks one call per sample. ‡ means ONNX Runtime allowed CPU fallback with WebGPU at either batch size.

![Throughput gain at batches 2, 4 and 8 on models with a variable batch size](assets/hub-batching.png)

<details>
<summary>Batch 2 · Time and speedup for all 36 models</summary>

![Median latency and speedup per batch of 2 inputs](assets/hub-batch-2.png)

</details>

<details>
<summary>Batch 4 · Time and speedup for all 36 models</summary>

![Median latency and speedup per batch of 4 inputs](assets/hub-batch-4.png)

</details>

<details>
<summary>Batch 8 · Time and speedup for all 36 models</summary>

![Median latency and speedup per batch of 8 inputs](assets/hub-batch-8.png)

</details>

<details>
<summary>How to read the results</summary>

| Measure | Method |
| --- | --- |
| Throughput gain | Inputs per second at batch 2, 4 or 8 divided by the same runtime’s rate at batch 1. Rates use the median across trials. Only variable-batch exports appear. |
| Speedup | ONNX Runtime (ORT) median time divided by Steelix median time. Above 1× favors Steelix. |
| Timing | Five pairs of fresh processes, alternating runtime order. Each uses two warm-ups and five timed batches. Bars show the median of trial medians. Comparisons use unrounded times. |
| Clear leads | Both runtimes must pass output checks, allowing verified low-score changes. A ~ marks a smaller or inconsistent lead. |
| Hardware | AMD Ryzen 9 9950X3D 16-Core Processor · 8 CPU inference threads · Windows-11-10.0.26300-SP0 · NVIDIA GeForce RTX 5080 |
| CPU setup | The thread count applies to inference. Setup can use additional workers. Steelix prefers separate cores sharing one cache. ONNX Runtime uses its default placement. |
| Devices | Steelix WGPU (Vulkan HAL) and ORT rel-1.31.0 WebGPU (Vulkan) with CPU fallback disabled first. ‡ marks a retry with CPU fallback allowed. A dash means no comparable timing. |
| Inputs | Both runtimes used the same ONNX graph and seeded random FP32 inputs. HerdNet uses 512 × 512 pixels. AudioBirds uses 469 time steps. |
| Reference | Each sample separately in Python ONNX Runtime 1.27.0 CPU. Check names, shapes and every float against `0.0001 + 0.0001 × abs(reference)`. Integer labels and boolean masks must match exactly. |
| Batches | The joint count requires Steelix to process the whole batch together on both backends. Fixed batch-1 exports use one ORT call per sample. If a dynamic batch hits a known shape error, the JSON retains it under `native_error` and reports separate calls. |
| Scope | Preloaded input through host-readable outputs. Excludes model load and preprocessing. When ORT runs one sample at a time, it releases each result before the next call. We assemble those results for validation outside the timer. |

</details>

## Reproduce

Install the [benchmark dependencies](performance-comparison.md#reproduce). Stage the [pinned graphs](../tools/study.json) once. The sweep tests both backends at all four batch sizes, then checks the two detectors on four photos.

```sh
python tools/study.py
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
python tools/ultralytics/dawn.py
python tools/benchmark_models.py study --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll
```

| Task | Command or option |
| --- | --- |
| Compare your own graphs | `python tools/benchmark_models.py pair cpu --models DIRECTORY --batch 1` |
| One model | Add `--only dinov3-vits16` |
| Detector photos | Included in the study. Add `--photos DIRECTORY` to `pair cpu` or `pair wgpu` to check your own photos. |
| Publish | `python tools/study_report.py` |
| Redraw saved results | `python tools/study_report.py --render` |

Execution failures and raw mismatches return a nonzero exit code after the sweep.
