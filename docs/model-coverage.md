# Which ONNX models should I test?

**Start with YOLO26n-seg, batdetect2-uk and instance-head at batch 1.** Add models when the operations, their settings, connections or data formats change.

```text
Models      Operator kinds ↑           Direct connections ↑
 3 quick    ████████████░░░░░░ 70/103  ████████░░░░░░░░░░ 409/890
16 core     ██████████████████ 103/103 ███████████████░░░ 762/890
38 extended ██████████████████ 103/103 ██████████████████ 890/890
```

These 176 distinct batch-one graphs come from four studies. Inference can skip branches or combine operations.

## Core tests

Prepare the linked study, then [run](../tools/ultralytics/README.md#try-one-change) `python tools/quick.py MODEL --study STUDY` to check Steelix CPU and WGPU against ONNX Runtime CPU. Use `--backend cpu` if your GPU lacks [dynamic shape support](runtime.md#data-dependent-shapes) for `instance-head`.

| Model | Study | What to check |
| --- | --- | --- |
| `yolo26n-seg` | [suite](performance-comparison.md#reproduce) | Raw detections and mask prototypes |
| `batdetect2-uk` | [hub](../tools/ultralytics/README.md#boquilahub) | STFT audio spectrum and Boolean output |
| `instance-head` | hub | **Loop**, nested `Min` and integer tree IDs. Requires [local graph and forest-source.npz](../tools/study.json). |
| `dinov3-vits16` | hub | **SplitToSequence** and indexing |
| `dinov3-vitl16` | hub | **Size** and branches absent from ViT-S |
| `perch-v2` | hub | **DFT** audio transform and multiple outputs |
| `Alita` | hub | **Ceil** rounding |
| `embeddinggemma-300m` | suite | **MultiHeadAttention**, integer tokens and external weights |
| `en_PP-OCRv5_mobile_rec` | [ultralytics](../tools/ultralytics/README.md#reproduce-both-studies) | **AveragePool** in an older export (opset 7) |
| `PP-LCNet_x0_25_textline_ori` | ultralytics | **HardSwish** activation |
| `rtdetr-x` | ultralytics | **GridSample** interpolation. [RT-DETR-L reordered detections](ultralytics.csv) at batch 1. |
| `minilm-int8` | [other](other.md) | **MatMulInteger** and 8-bit weights |
| `smollm2` | other | **MatMulNBits**, 4-bit weights and cached attention |
| `magika` | other | **Reciprocal** and INT32 file bytes |
| `realesrgan` | other | **DepthToSpace** and image enlargement |
| `kokoro` | other | **LSTM** and variable-length audio |

**The 14 rows with bold operators are a minimum set.** They cover all 103 kinds and no graph contains two bold operators. The first two rows add quick checks for masks and audio.

The Ultralytics exports of `yolo26n-seg` and `yolo26l-seg` share all 24 operator kinds and 65 connections. Switch from `suite` to `ultralytics` to test detection selection inside the graph with `TopK`.

<details>
<summary>Extended tests for changes that combine operations</summary>

Add these to the core for every observed connection.

- **hub** · `OWL`, `prototypes`, `species-lin`, `SpeciesNetv4.0.0a`, `MD_AudioBirds_V1`, `MDv1000-cedar`, `MDV6-yolov9e`, `MDv5a`, `bioclip2`, `cai_uk_mammals_yolo10x_v1.0.0`, `cai_uk_mammals_yolo26x_v1.0.0`
- **ultralytics** · `yolo26n-reid`, `PP-OCRv6_medium_rec`, `yolov8n-cls`, `yolo11n-obb`, `yolo11n-pose`, `yolo26n-depth`, `yolo26n-obb`, `yolo26n-sem`
- **other** · `u2netp`, `silero-vad`, `whisper-encoder`

Also pair `minilm` with `minilm-int8` to test precision, or run `whisper-decoder` to test input-controlled branches and empty caches.

[Check known output differences](hub.md) before treating a mismatch as new. [Ultralytics results](ultralytics.md#output-checks) include reordered detections.

</details>

<details>
<summary>How to count coverage</summary>

Deduplicate [suite](performance-comparison.json), [hub](hub.md), [Ultralytics](ultralytics.json.gz) and [other](other.md) batch-one graphs by file SHA-256. Count distinct operator names per domain from [`steelix summary`](cli.md), including nested graphs. Count each direct producer → consumer pair of operator kinds once in the main graph with `steelix plot`. Test shapes, precision and memory limits separately.

</details>
