# Steelix CUDA development history

**Steelix CUDA processed the most inputs per second in all 15 cases in the December 2026 study.** It used more RAM and video memory than Steelix WGPU (Vulkan). On EmbeddingGemma at batch 1, WGPU loaded faster and returned the first result sooner.

All 15 Steelix CUDA cases passed the [output checks](performance-comparison.md#output-differences). Default ONNX Runtime CUDA exceeded the CPU reference limits in all 15 and ran some operations on the CPU in nine. The two CUDA runs used the same RTX 5080 at different times.

[Five-model plots](cuda.md) · [All backends](performance-comparison.md) · [Separate 520-case study](cuda-study.md) · [All exceptions](gate-findings.json)

## Five models at batches of 1, 4 and 8

Steelix CUDA [`8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816) grouped more calculations, skipped repeated rows and reused nearby pixels. Throughput rose in 13 cases. **DINOv3 at batch 1 remained 0.49% slower in [four extra pairs of trials](cuda-repeat.json.gz).** The small slowdown for YOLO26n-seg at batch 8 reversed to a 0.22% gain. Both models produced identical bytes across builds.

Steelix CUDA throughput change from [`86b23cd`](https://github.com/boquila/steelix/blob/28bca5fc75b4a5424b96eee65220b0794a64c1fe/docs/performance-comparison.json) to [`8f552a0`](performance-comparison.json) in the original trials. Higher is better. One full block represents 2 percentage points.

```text
                   Batch 1                 Batch 4                 Batch 8
YOLO26n-seg       │▊               +1.41%  │▏               +0.20% ▏│                -0.05%
SpeciesNet        │██▍             +4.67%  │████▏           +8.26%  │████▍           +8.65%
DINOv3           ▎│                -0.46%  │█               +1.95%  │█▌              +2.92%
Perch v2          │▏               +0.12%  │█▏              +2.21%  │█▋              +3.14%
EmbeddingGemma    │███████████▍   +22.67%  │█████▊         +11.59%  │█████▎         +10.60%
```

[Trial values](performance-comparison.csv) · [CUDA trials](cuda-five.json.gz) · [Earlier revisions](https://github.com/boquila/steelix/blob/28bca5fc75b4a5424b96eee65220b0794a64c1fe/docs/cuda-development.md) · [Earlier Perch repeats](cuda-perch-repeat.json.gz)

<details>
<summary>Which measurements came from each build</summary>

Only Steelix CUDA ran again for the December 30 update. The CPU and WebGPU results for ONNX Runtime and the CPU and WGPU results for Steelix came from [`6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a). ONNX Runtime CUDA came from [`1d40f19`](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451). The [model files and inputs](../tools/study.json), Windows machine and driver matched. CPU use peaked at 17.2%. Windows reported zero GPU use during known GPU work, so competing activity was possible.

The CPU prepared inputs, including text lookups. [Steelix CUDA ran the network on the GPU](runtime.md#what-stays-on-the-gpu). Some EmbeddingGemma values exceeded the individual limit, but each group of values describing one piece of text passed.

After ten warm-ups, separate 100-call checks recorded zero Rust allocations and zero Windows AddressSanitizer heap requests in all 15 Steelix CUDA cases. The counters overlap and may miss driver activity.

[Study setup](performance-comparison.md#reproduce) · [Compare selected models](../tools/ultralytics/README.md#compare-selected-models) · [CUDA in Rust](runtime.md#cuda)

</details>

## Returning images and masks

**Larger groups improved throughput at the cost of more GPU memory.** Steelix CUDA processed two images together for U2NetP and four for Real-ESRGAN. All 16 outputs matched byte for byte. Both warm allocation counters stayed at zero on the updated build.

Steelix CUDA on the RTX 5080 from `6100b83` to `98fdbb6`. Higher throughput and lower peak video memory are better.

```text
Model       Batch   Throughput gain           Images/s         Peak MiB
U2NetP         4   ████████          +16.0%  268.9 → 311.9    352 → 480
U2NetP         8   ████████▊         +17.6%  264.1 → 310.5    352 → 480
Real-ESRGAN    4   ████████████████▉ +33.7%  602.6 → 805.5    256 → 288
Real-ESRGAN    8   ███████████████▉  +31.7%  603.7 → 794.9    256 → 288
```

For each [image model](other.md), the [saved trials](cuda-followup.json.gz) include four sets of 50 calls after ten warm-ups per build and separate 40-call memory checks. The builds ran at different times.

## From the first CUDA build to `6100b83`

**Warm time per batch fell by 58% to 87%.** Both versions replayed a fixed sequence of GPU operations. The later build reused smaller regions of memory and combined operations to avoid writing and rereading intermediate results.

![Warm milliseconds per batch on Steelix CUDA and Steelix WGPU (Vulkan). Lower is better.](assets/cuda-development.svg)

[Each trial and output check](cuda-development.csv) · [Raw trials and controls](cuda-development.json.gz)

<details>
<summary>Timing method</summary>

[First CUDA build `9f2cae8`](https://github.com/boquila/steelix/commit/9f2cae8defe4fc02507d99868d5e1888176ecccc), Steelix CUDA and Steelix WGPU (Vulkan) at `6100b83` each took every position in the running order once. Each bar shows the median of three trial medians, with eight warm-ups and 60 timed calls per trial. ONNX Runtime CPU supplied reference answers. The [five-model comparison](cuda.md) used separate 100-call trials.

</details>

## CPU and Vulkan with CUDA disabled

**All outputs matched exactly** between [`e1d5c50`](https://github.com/boquila/steelix/commit/e1d5c504a4fe7f66913cc81bbd1b5c68aed423b5) and `6100b83`. The largest throughput drop was 0.31% on DINOv3 at batch 4 with Steelix WGPU (Vulkan). No throughput drop repeated in every pair of trials.

![Steelix CPU and WGPU (Vulkan) throughput by revision in inputs per second. Higher is better.](assets/cuda-defaults-current.svg)

- **Perch v2 on WGPU (Vulkan)** recorded 49 Windows heap requests at batch 4 and 500 at batch 8 over 100 calls in the five-model study. Rust accounted for 40 at batch 8, though its separate check recorded zero. Neither build repeated the heap activity in two more pairs per batch.
- **CPU times varied** for Perch v2 and EmbeddingGemma. One Perch trial had 11 calls longer than a second. EmbeddingGemma at batch 1 lost 0.58% throughput in further checks. Slow calls also varied when the same executable ran twice, leaving the cause unclear.

[All settings and metrics](cuda-defaults-current.csv) · [Longer timing checks](cuda-controls-current.csv) · [Raw trials and heap checks](cuda-development.json.gz)

<details>
<summary>Paired trials and the earlier check at 6fc5935</summary>

For each setting, two pairs of fresh processes alternated order. Each process made five warm-up calls and 20 timed calls. We repeated the 28 settings with any loss, reversing the starting order. The plot uses the median across trials. Five differences in startup or slow calls persisted in all four short pairs. None persisted in all six longer pairs of 100 calls.

In four more 100-call CPU pairs, EmbeddingGemma took longer at the slowest 5% and 1% cutoffs in three pairs. Running the same executable twice also produced a higher 1% cutoff on one side in three pairs.

The earlier comparison of `e1d5c50` and [`6fc5935`](https://github.com/boquila/steelix/commit/6fc5935d1b779ca2a5279236d0a1f195e3a1ea87) also had identical outputs. Both builds occasionally stalled on YOLO26n-seg at batch 8 on CPU. At batch 4 on WGPU, YOLO26n-seg stayed slower in follow-up runs, though the same executable also varied between runs.

![Steelix CPU and WGPU (Vulkan) throughput by model and batch. Higher is better.](assets/cuda-defaults.svg)

[Every gain, loss and tie](cuda-defaults.csv) · [Follow-up runs](cuda-controls.csv) · [Raw trials](cuda-development.json.gz)

</details>

## Input and GPU memory reuse

**Writing directly into [pinned memory](runtime.md#reuse-a-cuda-input-buffer) saved time.** This is RAM the operating system keeps in place for GPU transfers. When a Rust `Vec<f32>` already held the inputs, passing it directly was faster than making an extra copy.

![Warm time for three ways to feed Steelix CUDA on YOLO26n-seg. Lower is better.](assets/cuda-pinned-input.svg)

At `6100b83`, all six orders of the three methods ran once, with three warm-ups and 35 timed calls per block. Timing included any extra copy. Both outputs matched exactly on the last call of every block.

[All 1,890 calls](cuda-pinned-input.csv) · [Benchmark source](../tools/benchmark/src/bin/steelix-pin-input-probe.rs)

**Reusing GPU memory after the last read reduced sampled peaks in three of five cases at batch 8.** Windows sampling can miss brief peaks.

![Peak process GPU memory and system RAM for Steelix CUDA at batch 8. Lower is better.](assets/cuda-buffer-reuse.svg)

The executables built just before [`027b40b`](https://github.com/boquila/steelix/commit/027b40b499914e10599a3d642ae7c952b3d1406a) and [`1758874`](https://github.com/boquila/steelix/commit/17588744ace87448ea462e86d1efeedc69cf4cc0) ran in opposite orders across two pairs of processes. [Memory samples and file hashes](cuda-buffer-reuse.csv) cover 40 calls after ten warm-ups per process.

## Eight more image models

**All 991 detections scoring at least 0.001 matched the CPU reference on Steelix CUDA and Steelix WGPU (Vulkan).** The [eight models](ultralytics.md) ran at batch 1 on `6100b83`.

![Raw differences by value and by row for YOLO26n-pose and RT-DETR-L](assets/cuda-detectors.svg)

Every affected Steelix pose score was below 0.000046. Changing only the ONNX Runtime 1.31.0 CPU optimization setting also changed scores up to about 0.000111. For RT-DETR-L, WGPU returned two matching detections in a different order. Every CUDA value was within tolerance.

[Raw output checks](cuda-detectors.json) · [Single-image comparison](../tools/ultralytics/README.md#check-one-image-on-cuda)

## Exceptions across the saved studies

The [complete findings](gate-findings.json) list every loss, tie, missing result and output difference by study, model, batch and backend. All ties were zero allocation counts.

- **Steelix CUDA** trailed on 124 individual measures of memory, startup and gains from batching in the five-model study. ONNX Runtime CUDA lacked RAM, video memory and seven allocation measures, leaving 135 comparisons unavailable.
- **ONNX Runtime CUDA** gained more from batching in eight of ten comparisons, even though Steelix CUDA processed more inputs per second. ONNX Runtime gained more from batching in 17 CPU and WGPU comparisons.
- **[BoquilaHub](hub.md)** had four cases where only low scores differed. The [profiles](hub-profiles.json) lack 612 comparisons because ONNX Runtime WebGPU needed CPU work in 36 settings across Vulkan and Direct3D 12.
- **[Other models](other.md)** had raw output differences in 33 cases. Six of them changed eight labels or text tokens.
