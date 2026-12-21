# Ultralytics · Switching ONNX runtimes

**Throughput preview** · Steelix processed more inputs per second on CPU and Vulkan for every model and batch size.

[**All 110 models in one scrollable plot**](assets/ultralytics-all.svg?raw=1) · Search with Ctrl+F · Batches 1, 4 and 8 · Five timed calls per setting · Some raw outputs differ

[![Throughput, median time and gain at batches 1, 4 and 8 on CPU and Vulkan](assets/ultralytics-overview.png)](assets/ultralytics-overview.png)

Gain compares inputs per second. A batch groups several inputs in one call. Each task gives every model equal weight using the geometric mean. Compare bars within one task and backend.

### Find a model

| Vision | Masks and geometry | Text and tracking |
| --- | --- | --- |
| [Detection](assets/ultralytics-detect.png) | [Instance masks](assets/ultralytics-segment.png) | [Text reading](assets/ultralytics-recognition.png) |
| [Classification](assets/ultralytics-classify.png) | [Semantic masks](assets/ultralytics-semantic.png) | [Text orientation](assets/ultralytics-orientation.png) |
| [Pose](assets/ultralytics-pose.png) | [Depth](assets/ultralytics-depth.png) | [Re-identification](assets/ultralytics-reid.png) |
| [Rotated boxes and text detection](assets/ultralytics-obb.png) | | |

[Raw times, devices and file hashes](ultralytics-preview.json.gz) · [BoquilaHub case study](hub.md) · [Detailed benchmarks](performance-comparison.md) · [Reproduce](../tools/ultralytics/README.md)

## What changed between studies?

| | Ultralytics | BoquilaHub |
| --- | --- | --- |
| Models | Detection, masks, pose, depth, tracking and text | Wildlife photos, audio and image features |
| Larger batches | Both runtimes process the full batch in one call | ONNX Runtime processes fixed-size exports one input at a time |
| Input | Photos and crops from [Ultralytics Inference](https://github.com/ultralytics/inference/tree/8dae36952d506a974f9b4def561de247bb23df83) | [Study inputs](../tools/study.json) |
| Baseline | ONNX Runtime CPU and WebGPU with Vulkan | ONNX Runtime CPU and WebGPU with Vulkan |

Use each study to compare runtimes on the same workload. The models differ, so their times in milliseconds are not interchangeable.

<details>
<summary>Timing, accuracy and reproduction</summary>

- Tested [Steelix 6388539](https://github.com/boquila/steelix/tree/6388539) and ONNX Runtime 1.31.0 on Windows. The CPU test uses eight threads. WGPU and native WebGPU use Vulkan on the same RTX 5080. WebGPU can assign some operations to the CPU.
- Both runtimes receive identical model bytes and preprocessed FP32 inputs. The [pinned weights](../tools/ultralytics/models.sha256) for image models are exported at each batch size. Tracking and text helpers use their released dynamic graphs.
- Two warm-ups precede five calls in each process. Inputs/s divides all timed inputs by total elapsed time. The time column shows the middle call after sorting the five batch times. Timing includes transfers and ends with outputs available on the host. Loading, image preparation and drawing are separate.
- Timing and prediction quality are separate checks. The [image API test](../tools/ultralytics/verify_app.py) compares decoded results with the unmodified application. Some raw values differ, including low-scoring boxes and individual class labels in segmentation maps. This preview makes no claim of identical outputs.

After [preparing the models and Vulkan build](../tools/ultralytics/README.md), reproduce this preview from the repository root.

```sh
python tools/ultralytics/benchmark.py --build --passes timing --backends ort-cpu steelix-cpu ort-vulkan steelix-vulkan --trials 1 --warmup 2 --runs 5
python tools/ultralytics/preview.py --collect target/ultralytics/results
```

</details>
