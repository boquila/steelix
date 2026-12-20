# Case study · Switching ONNX runtimes

**36/36 ONNX models ran on Steelix CPU and WGPU (Vulkan HAL). 34/36 matched all raw outputs within tolerance at both batch sizes.**

Each pair uses the same ONNX file and inputs. Shorter bars mean less time waiting for results. A speedup above 1× favors Steelix. A ~ marks a small or inconsistent lead.

[Model source](https://boquila.org/hub) · [Study inputs](../tools/study.json) · [Raw timings and errors](hub-results.json) · [YOLO26n-seg, DINOv3 and Perch v2 benchmarks](performance-comparison.md)

![Median latency and speedup for one sample on Steelix and ONNX Runtime](assets/hub-batch-1.png)

**Steelix raw outputs outside tolerance** · CAI UK YOLO10x, CAI UK YOLO26x. ONNX Runtime also differed on those models. Only boxes below 0.001 differed on these detectors. Both runtimes on both backends matched all detections scoring at least 0.001 on four photos. Changing ONNX Runtime CPU graph optimizations also moved low-scoring boxes.

## Two samples

**Steelix processes both samples together on 36/36 models.** ONNX Runtime rejected a joint batch on OWL. A † marks two calls to the same session.

![Throughput gain from batching on models with a variable batch size](assets/hub-batching.png)

![Median latency and speedup for two samples on Steelix and ONNX Runtime](assets/hub-batch-2.png)

<details>
<summary>How to read the results</summary>

| Measure | Method |
| --- | --- |
| Throughput gain | Inputs per second at batch 2 divided by the same runtime’s rate at batch 1. Rates use the median across trials. Only variable-batch exports appear. |
| Speedup | ONNX Runtime (ORT) median time divided by Steelix median time. Above 1× favors Steelix. |
| Timing | Five pairs of fresh processes, alternating runtime order. Each uses two warm-ups and five timed batches. Bars show the median of trial medians. Comparisons use unrounded times. |
| Clear leads | Steelix is at least 1.10× faster, wins all five pairs and both runtimes pass output checks, allowing verified low-score changes. A ~ marks a smaller or inconsistent lead. |
| Hardware | AMD Ryzen 9 9950X3D 16-Core Processor · 8 threads · Windows-11-10.0.26300-SP0 · NVIDIA GeForce RTX 5080 (Vulkan HAL) |
| Devices | Steelix WGPU (Vulkan HAL) and ORT rel-1.31.0 WebGPU with CPU fallback disabled first. ‡ marks a retry with WebGPU + CPU. A dash means no comparable timing. |
| Inputs | FP32, seeded random values. HerdNet uses 512 × 512 pixels. AudioBirds uses 469 time steps. |
| Reference | Each sample separately in Python ONNX Runtime 1.27.0 CPU. Check names, shapes and every float against `0.0001 + 0.0001 × abs(reference)`. Integer labels and boolean masks must match exactly. |
| Batches | Fixed batch-1 exports use two ORT calls. If a dynamic batch fails, the JSON retains the failure under `native_error` and reports the separate calls. |
| Scope | Preloaded input through host-readable outputs. Excludes model load and preprocessing. |

</details>

## Reproduce

Install the [benchmark dependencies](performance-comparison.md#reproduce). Stage the [pinned graphs](../tools/study.json) once. The sweep tests both backends and batch sizes, then checks the two detectors on photos.

```sh
python tools/study.py
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
python tools/benchmark_models.py study
```

| Task | Command or option |
| --- | --- |
| Compare your own graphs | `python tools/benchmark_models.py pair cpu --models DIRECTORY --batch 1` |
| One model | Add `--only dinov3-vits16` |
| Detector photos | Included in the study. Add `--photos DIRECTORY` to `pair cpu` or `pair wgpu` to check your own photos. |
| Publish | `python tools/study_report.py` |
| Redraw saved results | `python tools/study_report.py --render` |

Execution failures and raw mismatches return a nonzero exit code after the sweep.
