# Which ONNX models should I test?

**Start with YOLO26n-seg, batdetect2-uk and instance-head at batch 1.** Add models for new operations, settings, connections or data types.

```text
Models      Operator kinds ↑           Direct connections ↑
 3 quick    ████████████░░░░░░ 70/103  ████████░░░░░░░░░░ 409/890
16 core     ██████████████████ 103/103 ███████████████░░░ 762/890
38 extended ██████████████████ 103/103 ██████████████████ 890/890
```

Counts cover 176 distinct graphs. Inference may skip branches or combine operations.

## Core tests

[Run](../tools/ultralytics/README.md#try-one-change) `python tools/quick.py MODEL --study STUDY` after setup. It checks CPU and WGPU against ONNX Runtime CPU. For `instance-head`, use `--backend cpu` if your GPU lacks [dynamic shape support](runtime.md#data-dependent-shapes).

| Model | Study | What to check |
| --- | --- | --- |
| `yolo26n-seg` | [suite](performance-comparison.md#reproduce) | Raw detections and mask prototypes |
| `batdetect2-uk` | [hub](../tools/ultralytics/README.md#boquilahub) | STFT audio spectrum and Boolean output |
| `instance-head` | hub | **Loop**, nested `Min`, integer IDs. Requires [local graph and forest-source.npz](../tools/study.json). |
| `dinov3-vits16` | hub | **SplitToSequence** and indexing |
| `dinov3-vitl16` | hub | **Size** and branches absent from ViT-S |
| `perch-v2` | hub | **DFT** audio transform and multiple outputs |
| `Alita` | hub | **Ceil** rounding |
| `embeddinggemma-300m` | suite | **MultiHeadAttention**, integer tokens and external weights |
| `en_PP-OCRv5_mobile_rec` | [ultralytics](../tools/ultralytics/README.md#reproduce-both-studies) | **AveragePool** (opset 7) |
| `PP-LCNet_x0_25_textline_ori` | ultralytics | **HardSwish** activation |
| `rtdetr-x` | ultralytics | **GridSample** interpolation. [RT-DETR-L reordered detections](ultralytics.csv) at batch 1. |
| `minilm-int8` | [other](other.md) | **MatMulInteger**, 8-bit weights |
| `smollm2` | other | **MatMulNBits**, 4-bit weights and cached attention |
| `magika` | other | **Reciprocal**, file bytes as INT32 |
| `realesrgan` | other | **DepthToSpace** image enlargement |
| `kokoro` | other | **LSTM**, variable-length audio |

**The 14 marked models are a minimum set.** They cover all 103 kinds. No graph contains two bold operators.

Ultralytics `yolo26n-seg` and `yolo26l-seg` share all 24 kinds and 65 connections. Use `--study ultralytics` to test `TopK` detection selection.

<details>
<summary>Add these models to the core for all 890 connections</summary>

- **hub** · `OWL`, `prototypes`, `species-lin`, `SpeciesNetv4.0.0a`, `MD_AudioBirds_V1`, `MDv1000-cedar`, `MDV6-yolov9e`, `MDv5a`, `bioclip2`, `cai_uk_mammals_yolo10x_v1.0.0`, `cai_uk_mammals_yolo26x_v1.0.0`
- **ultralytics** · `yolo26n-reid`, `PP-OCRv6_medium_rec`, `yolov8n-cls`, `yolo11n-obb`, `yolo11n-pose`, `yolo26n-depth`, `yolo26n-obb`, `yolo26n-sem`
- **other** · `u2netp`, `silero-vad`, `whisper-encoder`

For precision, compare `minilm` and `minilm-int8`. For input-controlled branches and empty caches, run `whisper-decoder`.

Known differences · [BoquilaHub](hub.md) · [Ultralytics](ultralytics.md#output-checks) · [Other](other.md)

</details>

<details>
<summary>How to count coverage</summary>

Deduplicate batch-1 [suite](performance-comparison.json), [hub](hub.md), [Ultralytics](ultralytics.json.gz) and [other](other.md) graphs by SHA-256. Count unique operators per domain with [`steelix summary`](cli.md) (includes nested graphs) and unique producer → consumer operator pairs with `steelix plot` (main graph only). Test shapes, precision and memory separately.

</details>
