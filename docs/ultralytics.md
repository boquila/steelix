# Ultralytics · Switching ONNX runtimes

**Preview** · Steelix led every Vulkan comparison. ONNX Runtime led on CPU for the three text reading and orientation models.

15 of 110 models · One trial of five timed calls per setting · Treat close results as provisional.

![Warm speed on Steelix CPU vs ONNX Runtime CPU and Steelix WGPU vs ONNX Runtime WebGPU, both with Vulkan](assets/ultralytics-batch-1.png)

[Batch 4](#batch-4) · [Batch 8](#batch-8) · [Study differences](#what-changed-between-studies)

A batch is one call with several inputs. At 2×, Steelix takes half as long. Below 1×, ONNX Runtime is faster.

[Raw times, devices and file hashes](ultralytics-preview.json) · [BoquilaHub case study](hub.md) · [Detailed benchmarks](performance-comparison.md) · [Reproduce](../tools/ultralytics/README.md)

## Batch 4

![Median time and speedup for four inputs](assets/ultralytics-batch-4.png)

## Batch 8

![Median time and speedup for eight inputs](assets/ultralytics-batch-8.png)

## What changed between studies?

| | Ultralytics | BoquilaHub |
| --- | --- | --- |
| Models | Detection, masks, pose, depth, tracking and text | Wildlife photos, audio and image features |
| Larger batches | Both runtimes process the full batch in one call | ONNX Runtime processes fixed-size exports one input at a time |
| Input | Photos and crops from [Ultralytics Inference](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) | [Study inputs](../tools/study.json) |
| Baseline | ONNX Runtime CPU and WebGPU with Vulkan | The published WebGPU results predate explicit API selection |

Use each study to compare runtimes on the same workload. The models differ, so their times in milliseconds are not interchangeable.

<details>
<summary>Timing, accuracy and reproduction</summary>

- Tested [Steelix bffb7d5](https://github.com/boquila/steelix/tree/bffb7d5) and ONNX Runtime 1.31.0 on Windows. The CPU test uses eight threads. WGPU and native WebGPU use Vulkan on the same RTX 5080. WebGPU can assign some operations to the CPU.
- Both runtimes receive identical model bytes and preprocessed FP32 inputs. The [pinned weights](../tools/ultralytics/models.sha256) for image models are exported at each batch size. Tracking and text helpers use their released dynamic graphs.
- Two warm-ups precede five calls in each process. Timing includes transfers and reading the output on the host. Loading, image preparation and drawing are separate.
- Timing and prediction quality are separate checks. The [image API test](../tools/ultralytics/verify_app.py) compares decoded results with the unmodified application. Some raw values differ, including low-scoring boxes and individual class labels in segmentation maps. This preview makes no claim of identical outputs.

After [preparing the models and Vulkan build](../tools/ultralytics/README.md), reproduce this preview from the repository root.

```sh
python tools/ultralytics/benchmark.py --build --passes timing --backends ort-cpu steelix-cpu ort-vulkan steelix-vulkan --trials 1 --warmup 2 --runs 5 --models yolo26n yolo26n-seg yolo26n-obb yolo26n-text yolo26n-pose yolo26n-cls yolo26n-sem yolo26n-depth rtdetr-l yolo11n yolov8n yolo26n-reid PP-OCRv6_medium_rec te_PP-OCRv5_mobile_rec PP-LCNet_x0_25_textline_ori
python tools/ultralytics/preview.py --collect target/ultralytics/results
```

</details>
