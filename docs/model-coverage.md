# Which ONNX models should I test?

**Start with YOLO26n-seg, batdetect2-uk and instance-head at batch 1.** Add models when the operations, their settings, connections or data formats change.

```text
Models      Operator kinds ↑           Direct connections ↑
 3 quick    ██████████████░░░░ 70/90   ██████████░░░░░░░░ 409/762
13 core     ██████████████████ 90/90   ████████████████░░ 661/762
30 extended ██████████████████ 90/90   ██████████████████ 762/762
```

All 166 distinct batch-one graphs loaded on Steelix CPU. Counts describe these graphs only. Inference can skip branches or combine operations.

## Core tests

Prepare the linked study, then [run](../tools/ultralytics/README.md#try-one-change) `python tools/quick.py MODEL --study STUDY` to check Steelix CPU and WGPU against ONNX Runtime CPU. Use `--backend cpu` if your GPU lacks [dynamic shape support](runtime.md#data-dependent-shapes) for `instance-head`.

| Model | Study | What to check |
| --- | --- | --- |
| `yolo26n-seg` | [suite](performance-comparison.md#reproduce) | Raw detections and mask prototypes |
| `batdetect2-uk` | [hub](../tools/ultralytics/README.md#boquilahub) | **STFT** audio spectrum and Boolean output |
| `instance-head` | hub | **Loop**, nested `Min` and integer tree IDs. Requires [local graph and forest-source.npz](../tools/study.json). |
| `dinov3-vits16` | hub | **SplitToSequence** and indexing |
| `dinov3-vitl16` | hub | **If** branches absent from ViT-S |
| `perch-v2` | hub | **DFT** audio transform and multiple outputs |
| `OWL` | hub | **ScatterND** indexed updates |
| `Alita` | hub | **Ceil** rounding |
| `embeddinggemma-300m` | suite | **RotaryEmbedding**, integer tokens, masks and external weights |
| `en_PP-OCRv5_mobile_rec` | [ultralytics](../tools/ultralytics/README.md#reproduce-both-studies) | **AveragePool** in an older export (opset 7) |
| `PP-LCNet_x0_25_textline_ori` | ultralytics | **HardSwish** activation |
| `rtdetr-x` | ultralytics | **GridSample** interpolation. [RT-DETR-L reordered detections](ultralytics.csv) at batch 1. |
| `yolo26n-reid` | ultralytics | **GlobalMaxPool** over image features |

**The 12 rows with bold operators are a minimum set.** They cover all 90 kinds and no graph contains two bold operators. YOLO adds a small mask test.

The Ultralytics exports of `yolo26n-seg` and `yolo26l-seg` share all 24 operator kinds and 65 connections. Switch from `suite` to `ultralytics` to test detection selection inside the graph with `TopK`.

<details>
<summary>Extended tests for changes that combine operations</summary>

Add these to the core for every observed connection.

- **hub** · `prototypes`, `species-lin`, `SpeciesNetv4.0.0a`, `MD_AudioBirds_V1`, `MDv1000-cedar`, `MDV6-yolov9e`, `MDv5a`, `bioclip2`, `cai_uk_mammals_yolo10x_v1.0.0`, `cai_uk_mammals_yolo26x_v1.0.0`
- **ultralytics** · `PP-OCRv6_medium_rec`, `yolov8n-cls`, `yolo11n-obb`, `yolo11n-pose`, `yolo26n-depth`, `yolo26n-obb`, `yolo26n-sem`

[Check known output differences](hub.md) before treating a mismatch as new. [Ultralytics results](ultralytics.md#output-checks) include reordered detections.

</details>

## Gaps worth testing next

ONNX Runtime 1.27 CPU opened every file below. [`steelix check`](cli.md#will-it-load) shows the first CPU import blocker on [Steelix `3ff67e3`](https://github.com/boquila/steelix/commit/3ff67e325d10f47644c13f25ca769eb35b77f426).

| Export | What it adds | Steelix CPU import |
| --- | --- | --- |
| MiniLM [float](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model.onnx) / [8-bit](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_quint8_avx2.onnx) | Text search at two precisions | Float loads. 8-bit stops at UINT8 constants. |
| [rembg U²-Netp](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) | Background removal | Dilated convolution |
| [Silero VAD](https://github.com/snakers4/silero-vad/blob/v6.3/src/silero_vad/data/silero_vad.onnx) | Speech detection across audio chunks | Multiple outputs from `If` |
| [Real-ESRGAN](https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/blob/c6a971706797c7502945a2b4c4274fce4900d4ab/realesr-general-x4v3.onnx) | 4× image enlargement with `DepthToSpace` | `PRelu` |
| [Magika](https://github.com/google/magika/blob/d7f66fcfe86935b715c2e44e5d7f5168d02b661a/assets/models/standard_v3_3/model.onnx) | File identification from bytes | INT32 constants |
| Whisper tiny.en [encoder](https://huggingface.co/onnx-community/whisper-tiny.en/blob/794207fec2761281fe63a23a94b7e9f53a4efbc1/onnx/encoder_model.onnx) / [decoder](https://huggingface.co/onnx-community/whisper-tiny.en/blob/794207fec2761281fe63a23a94b7e9f53a4efbc1/onnx/decoder_model_merged.onnx) | Speech recognition with cached tokens | First 1D convolution layout / Boolean input |
| [Kokoro](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/blob/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model.onnx) | Speech synthesis with `LSTM` | Multiple inputs with dynamic shapes |
| [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model_q4.onnx) | 4-bit text generation with cached attention | UINT8 constants |

**Floating-point MiniLM also passed inference.** At batches 1 and 2, padded to 16 tokens, every Steelix CPU and WGPU/Vulkan output matched ONNX Runtime CPU within `0.0001 × (1 + abs(reference))`.

<details>
<summary>How to count coverage</summary>

Deduplicate [suite](performance-comparison.json), [hub](hub.md) and [Ultralytics](ultralytics.json.gz) batch-one graphs by file SHA-256. Count distinct operator names per domain from [`steelix summary`](cli.md), including nested graphs. Count each direct producer → consumer pair of operator kinds once in the main graph with `steelix plot`. Test shapes, precision and memory limits separately.

</details>
