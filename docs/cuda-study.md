# Switching from ONNX Runtime CUDA to Steelix CUDA on an RTX 5080

**Both runtimes passed their output checks in only 29 of 520 cases. Steelix CUDA processed more inputs per second in all 29.** In 15, both processed the full batch on the GPU. In the other 14, ONNX Runtime CUDA also used the CPU.

Including cases with output differences, Steelix CUDA led in 517 cases. Each case tests one model at one batch size in a study. The [five-model comparison](cuda.md) covers 15 more cases.

[Interactive plots](cuda-study.html) · [All values and checks (CSV)](cuda-study.csv.gz) · [Steelix CUDA trials](steelix-cuda.json.gz) · [ONNX Runtime CUDA trials](ort-cuda.json.gz)

![Cases led by Steelix CUDA and ONNX Runtime CUDA. Higher throughput and batch gains are better. Lower times, memory use and allocation counts are better.](assets/cuda-study.svg)

## Where ONNX Runtime CUDA was faster

ONNX Runtime CUDA used the CPU and flagged output differences in both DINOv3 cases. For YOLOv8m-pose, both runtimes flagged differences and the trial ranges overlapped. Other programs may have affected that small lead.

![The three throughput exceptions with output checks, loading, first result, warm median, p95 and p99.](assets/cuda-study/exceptions.svg)

## Timings by model

Open the downloaded [interactive plots](cuda-study.html) locally to search models and filter by study, batch size, output differences or CPU work. Select a case for peak RAM, video memory, allocations, batch gains and output checks.

Each pair has its own scale in inputs per second or milliseconds per batch. First result includes loading. Warm is the median after warm-up. The p95 and p99 times cover at least 95% and 99% of calls in each trial.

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

**ONNX Runtime CUDA flagged 491 cases, including all 125 flagged by Steelix CUDA.** A flag means a value exceeded the allowed error or a checked decision changed. All timings remain visible.

The runs used different ONNX Runtime CPU versions for 499 reference checks. The CPU answers differed beyond tolerance in seven cases. Both CUDA runtimes flagged all seven.

<details>
<summary>Which outputs differed</summary>

- **CPU references** exceeded tolerance on MiniLM INT8 at batches 1, 4 and 8, Whisper encoder at batch 8, Kokoro at batch 1 and RT-DETR-X at batches 4 and 8.
- **Steelix decisions or detection matches** changed in 15 cases. In 13 detector cases, rows differed at scores of at least 0.001, scores crossed that threshold or detections went unmatched. Nine matched after reordering. YOLO11m-pose and YOLOv8n-seg still differed at batches 4 and 8. All raw differences stay flagged.
- **Additional CPU checks** disabled graph optimizations in 240 Steelix cases. Results differed from the default CPU calculation in 93. Each runtime keeps its original checks. A missing decision check means the test skipped that decision.
- **Allowed error** is usually 0.0001 plus 0.01% of the absolute reference value. Discrete outputs such as point-cloud indices must match exactly. The archive records how many values exceeded tolerance, the largest absolute difference and SHA-256 hashes of both CPU answers in output order as little-endian 32-bit floats.

</details>

<details>
<summary>Machine, separate runs and reproducibility</summary>

Both runtimes used the same [ONNX files and inputs](../tools/study.json) on one Windows 11 PC with an NVIDIA GeForce RTX 5080, driver 610.88 and AMD Ryzen 9 9950X3D. Each used eight threads and 2,508 trials, with matching warm-ups, timed calls and trial counts per case. Timings are medians across trials.

- **Steelix CUDA** ran on 1 January 2027. The [native steelix-bench executable](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d) reused [100 trials from 20 cases](https://github.com/boquila/steelix/commit/7160c5e165f56e2f91aeab1e0e7db473b473a935) plus MDv5a’s batch 1 output and memory checks. Timing, allocation and Windows heap executables had identical hashes across builds. These 21 cases used archived ONNX Runtime CPU 1.27.0 answers. The other 499 used the bundled 1.31.0 CPU executable.
- **ONNX Runtime CUDA** ran on 30 December 2026. Version 1.31.0 used default settings allowing lower-precision TF32 arithmetic. ONNX Runtime CPU 1.27.0 supplied the reference answers. The archives and case details retain all six source revisions, dates and executable hashes.
- **Batch timings** include every requested input. The runtimes grouped inputs differently in 76 cases. ONNX Runtime CUDA used CPU operations in 131 cases. The full-batch filter requires both runtimes to process all inputs together without ONNX Runtime CPU work.
- **Memory and allocations** were measured separately from timing. Rust and Windows AddressSanitizer counts overlap. Steelix recorded zero Rust requests and just one nonzero heap count, 44 requests in ten calls for YOLO26x-sem at batch 4. Drivers can bypass heap counters. Video memory sampling can miss short peaks.
- **[System load and GPU power](cuda-study-activity.csv)** were sampled about every 20 seconds during the native run. Other work could overlap a trial between samples. The [plotting tool](../tools/cuda_study.py) reads the archives without running models.

</details>
