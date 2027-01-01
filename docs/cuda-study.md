# Switching from ONNX Runtime CUDA to Steelix CUDA on an RTX 5080

**Steelix CUDA processed more inputs per second in 517 of 520 cases. Only 29 cases passed both output checks.** Steelix led in all 29. Of those, 15 used the full batch with no ONNX Runtime CPU computation. The other 14 included CPU work in ONNX Runtime CUDA.

[Interactive plots](cuda-study.html) · [All values and checks (CSV)](cuda-study.csv.gz) · [Steelix CUDA trials](steelix-cuda.json.gz) · [ONNX Runtime CUDA trials](ort-cuda.json.gz)

On GitHub, download the HTML file and open it locally. Search by model or filter by study, batch size, output differences and CPU work. Each case is one model and batch size in a study. The [five-model comparison](cuda.md) covers 15 additional cases separately.

![Number of cases led by each CUDA runtime for speed, latency, memory, allocations and batching. Higher throughput and lower time, memory and allocation counts are better.](assets/cuda-study.svg)

## Where ONNX Runtime CUDA was faster

![The three throughput exceptions with output checks, loading, first result, warm median, p95 and p99.](assets/cuda-study/exceptions.svg)

ONNX Runtime CUDA used CPU operators in both DINOv3 cases. For YOLOv8m-pose, the trial ranges overlapped and both runtimes flagged output differences. A small timing lead here may reflect other activity on the machine.

## Timings by model

The charts show inputs per second and milliseconds per batch. First result includes loading. Warm is the median after warm-up. The p95 and p99 times show how long the slower calls took. Each bar pair has its own scale. Select a model in the [interactive plots](cuda-study.html) for peak RAM, video memory, allocations, batch gains and output checks.

| Study | Charts |
|---|---|
| BoquilaHub | [Batch 1](assets/cuda-study/hub-1.svg) · [Batch 2](assets/cuda-study/hub-2.svg) · [Batch 4](assets/cuda-study/hub-4.svg) · [Batch 8](assets/cuda-study/hub-8.svg) |
| Point clouds | [All models](assets/cuda-study/clouds.svg) |
| Other models | [All batches](assets/cuda-study/other.svg) |
| Ultralytics objects | [Detection](assets/cuda-study/ultralytics-detect.svg) · [Rotated boxes](assets/cuda-study/ultralytics-obb.svg) · [Pose](assets/cuda-study/ultralytics-pose.svg) |
| Ultralytics images | [Classification](assets/cuda-study/ultralytics-classify.svg) · [Depth](assets/cuda-study/ultralytics-depth.svg) · [Re-identification](assets/cuda-study/ultralytics-reid.svg) |
| Ultralytics masks | [Instances](assets/cuda-study/ultralytics-segment.svg) · [Semantic classes](assets/cuda-study/ultralytics-semantic.svg) |
| Ultralytics text | [Orientation](assets/cuda-study/ultralytics-orientation.svg) · [Recognition](assets/cuda-study/ultralytics-recognition.svg) |

## Output checks

**Steelix CUDA flagged 125 cases. ONNX Runtime CUDA flagged 491, including all 125.** A flag means a value exceeded the allowed error or a checked decision changed. Every timing stays visible. The two runtimes used different versions of ONNX Runtime CPU for 499 reference checks. The CPU answers themselves differed beyond tolerance in seven cases, all flagged on both CUDA paths.

<details>
<summary>Which outputs differed</summary>

- The seven CPU reference differences were MiniLM INT8 at batches 1, 4 and 8, Whisper encoder at batch 8, Kokoro at batch 1 and RT-DETR-X at batches 4 and 8. The remaining CPU answers agreed within tolerance.
- Steelix recorded 15 changes to decisions or detection matches. In 13 detector cases, output rows differed at scores of at least 0.001, a score crossed that threshold, or a detection failed to match. Nine of those cases matched after accounting for order. The other four were YOLO11m-pose and YOLOv8n-seg, each at batches 4 and 8. Raw differences remain flagged even when detections match.
- Each runtime retains its original checks. A missing decision check means the decision was not evaluated. For 240 Steelix cases, an additional CPU check disabled graph optimizations. It differed from the default CPU calculation in 93 cases.
- The usual allowance is 0.0001 plus 0.01% of the absolute reference value. Discrete outputs such as point-cloud indices require exact matches. The archive records the count outside tolerance, the largest absolute difference and SHA-256 hashes of the two CPU answers in output order as little-endian 32-bit floats.

</details>

<details>
<summary>Machine, separate runs and reproducibility</summary>

Both studies used the same [graphs and inputs](../tools/study.json), Windows 11 machine, NVIDIA GeForce RTX 5080, driver 610.88 and AMD Ryzen 9 9950X3D with eight benchmark threads. Both used the same warm-up calls, timed calls and trials for each case. Each runtime contributed 2,508 trials. Reported values are medians across trials.

- **Steelix CUDA, 1 January 2027.** The [native launcher](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d) reused [100 timing trials from 20 cases](https://github.com/boquila/steelix/commit/7160c5e165f56e2f91aeab1e0e7db473b473a935) and the original output and memory checks for MDv5a batch 1. Timing, allocation and Windows heap workers had identical hashes across builds. These 21 cases used the archived ONNX Runtime CPU 1.27.0 answers. The other 499 used the bundled 1.31.0 CPU worker.
- **ONNX Runtime CUDA, 30 December 2026.** The original 1.31.0 GPU runs used defaults allowing lower-precision TF32 arithmetic. ONNX Runtime CPU 1.27.0 supplied the reference answers. All six source revisions, dates and worker hashes remain in the archive and case details.
- ONNX Runtime ran some operations on CPU in 131 cases. In 76 cases the runtimes processed different numbers of inputs together. Both measurements include the entire requested batch. The full-batch filter requires the full group on both sides and no ONNX Runtime CPU computation.
- Memory and allocation checks ran separately from timings. Rust and Windows AddressSanitizer counts overlap. Steelix recorded zero Rust requests throughout. The only nonzero Steelix heap count was 44 requests across ten calls for YOLO26x-sem at batch 4. Drivers can bypass heap counters. Video memory sampling can miss short peaks.
- [System load and GPU power](cuda-study-activity.csv) were sampled about every 20 seconds during the native run. These readings cannot rule out competing work during individual trials. The [plotting tool](../tools/cuda_study.py) reads the published archives without launching a model.

</details>
