# Steelix CUDA performance and correctness

**Steelix CUDA led on throughput in all 15 README cases** against Steelix WGPU (Vulkan) and default ONNX Runtime CUDA. It used more RAM and video memory than WGPU. ONNX Runtime CUDA gained more from batching in 8 of 10 comparisons. The CUDA runs used the same RTX 5080 at different times.

[Throughput and first results](cuda.md) · [Seven-backend overview](performance-comparison.md) · [Compare selected models](../tools/ultralytics/README.md#compare-selected-models) · [Use CUDA from Rust](runtime.md#cuda)

### What changed in [`8f552a0`](https://github.com/boquila/steelix/commit/8f552a004f555d48b7caae4b4eb88150cb773816)

CUDA now processes more projections together, skips work on repeated rows and reuses nearby pixels. Throughput rose in 13 of 15 cases. DINOv3 was slightly slower at batch 1. Steelix WGPU (Vulkan) loaded EmbeddingGemma and returned its first result faster at batch 1. [Cold starts and warm runs](cuda.md)

Throughput change from [`86b23cd`](https://github.com/boquila/steelix/blob/28bca5fc75b4a5424b96eee65220b0794a64c1fe/docs/performance-comparison.json) to [this run](performance-comparison.json). Higher is better. Each full block is 2 percentage points.

```text
                   Batch 1                 Batch 4                 Batch 8
YOLO26n-seg       │▊               +1.41%  │▏               +0.20% ▏│                -0.05%
SpeciesNet        │██▍             +4.67%  │████▏           +8.26%  │████▍           +8.65%
DINOv3           ▎│                -0.46%  │█               +1.95%  │█▌              +2.92%
Perch v2          │▏               +0.12%  │█▏              +2.21%  │█▋              +3.14%
EmbeddingGemma    │███████████▍   +22.67%  │█████▊         +11.59%  │█████▎         +10.60%
```

**Both warm allocation checks recorded zero in all 15 cases.** After ten warm-ups, separate processes counted Rust allocations and Windows AddressSanitizer heap requests for 100 calls each. These counters overlap and can miss internal driver activity. [Peak memory and allocation charts](cuda.md)

The CPU prepares inputs, including the text lookup. After upload, Steelix runs the network on the GPU. CUDA reuses weights, temporary buffers and the sequence of GPU operations on each call. [What stays on the GPU](runtime.md#what-stays-on-the-gpu)

<details>
<summary>How the latest measurements were checked</summary>

The five models used the same graphs, inputs, Windows machine and driver. Only Steelix CUDA ran again. Steelix CPU and WGPU (Vulkan) and ONNX Runtime CPU and WebGPU retain their [`6100b83` measurements](performance-comparison.csv). ONNX Runtime CUDA retains its separate [`1d40f19` run](https://github.com/boquila/steelix/commit/1d40f19448c635efe9d9ca758d01b146c646d451). The driver could reuse compiled kernels.

Steelix CUDA’s output checks matched the previous build in all 15 cases. Some EmbeddingGemma values exceeded the individual limit. Every vector passed the group checks. ONNX Runtime CUDA exceeded the CPU tolerance in all 15 cases. Its original runs did not measure RAM, video memory or allocations. [Output differences](performance-comparison.md#output-differences)

We sampled CPU use and GPU board power around each timing. CPU use peaked at 17.2% across 45 timings. Windows reported zero GPU utilization even during CUDA work, so other GPU activity cannot be ruled out.

[Four more pairs per case](cuda-repeat.json.gz) alternated the two Steelix CUDA builds. DINOv3 at batch 1 stayed 0.49% slower. YOLO26n-seg at batch 8 went from 0.05% slower to 0.22% faster. Their outputs matched byte for byte. The charts keep the original trials.

[Previous CUDA changes and measurements](https://github.com/boquila/steelix/blob/28bca5fc75b4a5424b96eee65220b0794a64c1fe/docs/cuda-development.md)

</details>

## Returning images and masks

**Larger groups improved throughput by 16% to 34% at the cost of more GPU memory.** Both versions of Steelix CUDA returned identical bytes for all 16 output tensors. Both warm allocation counters stayed at zero on the new build.

Throughput change from `6100b83` to `98fdbb6` on the same RTX 5080. Higher throughput is better. Lower peak video memory is better.

```text
Model       Batch   Throughput gain           Images/s         Peak MiB
U2NetP         4   ████████          +16.0%  268.9 → 311.9    352 → 480
U2NetP         8   ████████▊         +17.6%  264.1 → 310.5    352 → 480
Real-ESRGAN    4   ████████████████▉ +33.7%  602.6 → 805.5    256 → 288
Real-ESRGAN    8   ███████████████▉  +31.7%  603.7 → 794.9    256 → 288
```

U2NetP now processes two images at once and Real-ESRGAN processes four. The extra memory lets Steelix share work across the group. For larger batches, it writes each group's finished outputs straight into their final locations in system RAM.

<details>
<summary>How the image tests were checked</summary>

These two [image models](other.md) use the graphs and inputs in the [study manifest](../tools/study.json). We reused earlier trials of the original release executable and measured the new build separately. Each result is the median of four trials of 50 calls after ten warm-ups. We repeated one earlier trial with a CPU peak above 20%. The GPU utilization counter stayed at zero during known GPU work.

Each build had a separate 40-call memory pass. On the new build, separate processes counted Rust allocations and Windows AddressSanitizer heap requests for 100 warm calls per case. The [raw trials](cuda-followup.json.gz) include peak system RAM, sampled video memory, latency, allocation checks and output hashes. These results are separate from the README chart.

</details>

## From the first CUDA build to the tuned kernels at `6100b83`

**CUDA cut warm time per batch by 58% to 87% from the first CUDA build across 15 settings.** Both CUDA versions replayed a fixed sequence of Rust kernels on the GPU. Later versions reused smaller regions of GPU memory and combined successive operations to avoid storing and rereading full intermediate results. The runtime selects kernels by the operation, data layout, dimensions and GPU capabilities.

![Warm milliseconds per batch on the first and tuned CUDA versions. Lower is better.](assets/cuda-development.svg)

[Each trial and output check](cuda-development.csv) · [Raw trials and controls](cuda-development.json.gz)

<details>
<summary>How we timed the two CUDA builds</summary>

This separate run compares [first CUDA `9f2cae8`](https://github.com/boquila/steelix/commit/9f2cae8defe4fc02507d99868d5e1888176ecccc) with [CUDA and WGPU at `6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a). Each ran the same [verified model files and inputs](../tools/study.json) on the same RTX 5080. ONNX Runtime CPU supplied the reference answers. Its timings do not enter this comparison.

Each setting used three trials, with eight warm-up calls and 60 timed calls per trial. Each backend went first, second and third once. The bars show the median of the three median times. The CSV also records throughput, load time, first result time and the slowest 5% and 1% cutoffs. The CUDA columns give changes from the first CUDA build and from WGPU. A negative change in time is faster.

The NVIDIA driver can reuse compiled kernels. Loading a model for the first time on a new machine can take longer. The [full comparison](cuda.md) uses its own 100-call trials and includes ONNX Runtime. Small gaps can change between runs.

</details>

## Did the default build change?

**Every CPU and WGPU output on `6100b83` matched `main` bit for bit.** These builds had CUDA disabled. Throughput rose in 21 of the 30 settings and fell in nine. The largest drop was 0.31%, on DINOv3 at batch 4 with Steelix WGPU (Vulkan). No throughput drop repeated in every paired trial.

![Steelix CPU and WGPU on Vulkan before and after the branch. Inputs per second. Higher is better.](assets/cuda-defaults-current.svg)

Five small differences persisted in all four paired timing trials. WGPU loaded Perch more slowly and took longer to return its first result at batch 4. On CPU, Perch at batch 8 had a higher p99. EmbeddingGemma at batch 1 had higher p95 and p99. These times mark the cutoffs for the slowest 5% and 1% of calls. With 20 calls, p99 is the slowest call.

None of those five differences repeated in all six longer pairs. The largest timing swings were on CPU. One Perch trial had 11 calls longer than a second. In these six pairs, EmbeddingGemma had a higher p95 only when the branch ran second. All samples remain in the data.

In four further CPU pairs per model, with 100 calls per build in each pair, Perch had a higher p99 twice. No call lasted a second. EmbeddingGemma had higher p95 and p99 in three pairs, including one where the branch ran first. Median throughput fell 0.58%. When the same `main` executable ran on both sides, EmbeddingGemma also had a higher p99 on one side in three pairs. These checks could not isolate a code regression.

The full comparison recorded Windows heap activity on Perch with WGPU (Vulkan). In 100 calls per batch, AddressSanitizer counted 49 requests at batch 4 and 500 at batch 8. At batch 8, Rust accounted for 40 of those requests. The separate Rust allocation pass counted zero. Neither build repeated the heap activity in two more alternating pairs per batch. These counts do not identify the cause.

[All settings and metrics](cuda-defaults-current.csv) · [Longer timing checks](cuda-controls-current.csv) · [Raw trials](cuda-development.json.gz)

<details>
<summary>How the default builds were compared</summary>

The release builds of [main `e1d5c50`](https://github.com/boquila/steelix/commit/e1d5c504a4fe7f66913cc81bbd1b5c68aed423b5) and [branch `6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a) used the same graphs, inputs and hardware. Both run the same CPU and WGPU inference code. The benchmark program gained a CUDA option.

For each setting, two pairs of fresh processes ran in alternating order. Each process warmed up five times and made 20 timed calls. We repeated all 28 settings with any loss, reversing which build ran first. Each plotted value is the median across individual trials. The 58 output comparisons covered 114 tensors.

Separate passes measured memory and allocations. All 406 Rust and Windows AddressSanitizer allocation comparisons tied at zero. The two counters cover some of the same operations. The 26 other ties were video memory measurements.

To check startup, throughput and slow calls more closely, we ran five settings again. Each used six pairs of processes with neutral file names. We swapped those names halfway through, alternating the execution order within each pair. The longer runs used eight warm-ups and 100 timed calls. They are separate from the chart.

</details>

<details>
<summary>Earlier default-build check on 6fc5935</summary>

**Steelix CPU and Steelix WGPU (Vulkan) returned bit-for-bit identical outputs on both revisions.** Throughput rose in 17 settings and fell in 13. Both builds had CUDA disabled.

![Default Steelix CPU and WGPU (Vulkan) throughput by model and batch. Higher is better.](assets/cuda-defaults.svg)

The two largest CPU drops reversed in follow-up runs. YOLO26n-seg at batch 4 remained slower on WGPU, but even the same executable varied between runs on this shared machine. The tests could not isolate a cause for that difference.

[Every gain, loss and tie](cuda-defaults.csv) · [Follow-up runs](cuda-controls.csv) · [Raw trials](cuda-development.json.gz)

<details>
<summary>How the default builds were compared</summary>

The release builds of [main `e1d5c50`](https://github.com/boquila/steelix/commit/e1d5c504a4fe7f66913cc81bbd1b5c68aed423b5) and [branch `6fc5935`](https://github.com/boquila/steelix/commit/6fc5935d1b779ca2a5279236d0a1f195e3a1ea87) ran the same graphs and inputs in alternating order. Each bar shows the median of all trial rates for that setting, giving each trial equal weight.

The initial and repeat passes used two pairs of 20 calls after five warm-ups. Selected recurring slowdowns received a closer check with four pairs of 60 calls after eight warm-ups. Both revisions had occasional stalls on YOLO26n-seg at batch 8 on CPU. All samples remain in the data.

Separate passes measured memory and allocations. Rust and Windows AddressSanitizer each recorded zero allocations per warm call on both revisions. These counters overlap. The chart excludes the follow-up runs that swapped executable names and the comparison of the main binary against itself.

</details>

</details>

## When to use a pinned input

**Write directly into a [reusable pinned input](runtime.md#reuse-a-cuda-input-buffer) when the application produces the numbers itself.** Pinned memory is system RAM that the operating system keeps in place for GPU transfers. If the numbers are already in a Rust `Vec<f32>`, passing that buffer directly was faster than making an extra copy.

![Warm time for three ways to feed Steelix CUDA on YOLO26n-seg. Lower is better.](assets/cuda-pinned-input.svg)

[All 1,890 calls](cuda-pinned-input.csv) · [Benchmark source](../tools/benchmark/src/bin/steelix-pin-input-probe.rs)

<details>
<summary>How to reproduce the input comparison</summary>

This separate test at [`6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a) used the [same graph and input hashes](performance-comparison.json) as the five-model study. Each batch size used its own session. The timer starts with a ready input, includes the copy for the copy-on-every-call case, and ends when inference returns. Allocation and initial input preparation happened before timing. The main throughput chart uses ordinary inputs.

After [preparing the suite](performance-comparison.md#reproduce), run the probe from the repository root.

```sh
python tools/quick.py yolo26n-seg --study suite --backend cuda --batches 1 4 8
cargo build --manifest-path tools/benchmark/Cargo.toml --release --locked --no-default-features --features cuda --bin steelix-pin-input-probe --target-dir target/benchmark
target/benchmark/release/steelix-pin-input-probe .steelix-local/data/quick/suite/yolo26n-seg/8 35
target/benchmark/release/steelix-pin-input-probe .steelix-local/data/quick/suite/yolo26n-seg/4 35
target/benchmark/release/steelix-pin-input-probe .steelix-local/data/quick/suite/yolo26n-seg/1 35
```

All six possible orders of the three methods ran once. Each block used three warm-up calls and 35 timed calls. Both outputs matched byte for byte on the last call of every block. The chart shows the median of the six block medians for each method. Each percentage compares that time with the ordinary buffer.

</details>

## How much GPU memory did reuse save?

**Reusing parts of a buffer reduced peak GPU memory in three of five cases.** Each CUDA session keeps its weights and working memory on the device. Once a layer finishes its last read, later layers can reuse that space. The runtime keeps outputs available until it copies them back.

![Peak process GPU memory and system RAM at batch eight. Lower is better.](assets/cuda-buffer-reuse.svg)

[All memory samples by trial](cuda-buffer-reuse.csv) · [How Steelix runs on the GPU](runtime.md#cuda)

<details>
<summary>How buffer reuse was measured</summary>

This earlier experiment compared the code in [`027b40b`](https://github.com/boquila/steelix/commit/027b40b499914e10599a3d642ae7c952b3d1406a) and [`1758874`](https://github.com/boquila/steelix/commit/17588744ace87448ea462e86d1efeedc69cf4cc0). Binaries were built just before each commit. The CSV identifies each executable, input and model by file hash.

For each model, two pairs of fresh processes ran in opposite orders. Each loaded the model, warmed up ten times and ran 40 calls at batch eight. The chart shows the median sampled peak for each version. The Windows sampler can miss short peaks. See the [full study](cuda.md) for the latest code.

</details>

## Eight more image models

**All 991 detections scoring at least 0.001 matched on both Steelix GPU backends.** Each [published graph](ultralytics.md) ran at batch one on [`6100b83`](https://github.com/boquila/steelix/commit/6100b837b3fd51c5490d706bbddaac833b181b1a). These accuracy checks used fresh ONNX Runtime 1.31.0 CPU results with optimizations on and off.

![Raw differences by value and by row for YOLO26n-pose and RT-DETR-L](assets/cuda-detectors.svg)

Every affected Steelix pose score was below 0.000046. Changing only the ONNX Runtime CPU optimization setting also changed low scores. The highest affected score in that control was about 0.000111. For RT-DETR-L, Steelix WGPU (Vulkan) returned two detections in a different order. Both matched one-to-one when compared by their fields. Every Steelix CUDA value for that graph was within tolerance.

[Inspect the raw checks](cuda-detectors.json) · [Run the same checks](../tools/ultralytics/README.md#check-one-image-on-cuda)

## Checks that still block a merge

**Both performance checks found exceptions.** [Every loss, tie, missing result and output exception](gate-findings.json) is grouped by study, measurement and case. A case combines a model, batch and pair of backends. Zero-allocation ties count as ties.

In the five-model study, ONNX Runtime gained more from batching in 17 comparisons with Steelix CPU and WGPU. Four were on CPU, eight on WebGPU with Vulkan and five on WebGPU with Direct3D 12. All 45 ties were zero allocation counts.

The CUDA check recorded 124 losses across individual metrics.

- Against ONNX Runtime CUDA, Steelix CUDA lost eight times on batch scaling. Steelix CUDA had higher throughput in all 15 cases. All 15 ONNX Runtime CUDA outputs exceeded the CPU reference limits. All 15 Steelix CUDA outputs passed.
- Against Steelix WGPU (Vulkan), CUDA lost six times on batch scaling, once each on loading and first result, and 15 each on RAM and video memory.
- Against Steelix CPU, CUDA lost 13 times on loading, nine on time to first result and 15 on RAM.
- Against ONNX Runtime WebGPU (Vulkan), CUDA lost ten times on batch scaling, seven on RAM and six on video memory. On Direct3D 12 the counts were six, seven and five.

The saved ONNX Runtime CUDA runs lack comparable RAM, video memory and seven allocation measurements. That leaves 135 missing comparisons across 15 cases. The CUDA check recorded 234 ties, all at zero allocations. Neither check found a nonzero tie. Batch scaling measures how much faster a backend gets when it handles several inputs at once. A smaller gain can still leave it faster overall.

<details>
<summary>Results carried forward from earlier studies</summary>

The [BoquilaHub](hub.md) and [Other](other.md) studies recorded 39 and 35 batch scaling losses respectively. BoquilaHub had four differences limited to low scores. In the Other study, 33 cases had raw output differences. Six of those cases had eight changed labels or tokens. The earlier studies had 93 ties at zero allocations.

The [BoquilaHub profiles](hub-profiles.json) lack 612 comparisons because ONNX Runtime could not run 36 settings entirely on the GPU. These were 18 on WebGPU with Vulkan and 18 on WebGPU with Direct3D 12.

The earlier results retain their original code versions. None of their timings appear in the new comparison.

</details>

To check the saved data without running the models, run `python tools/performance_gate.py` and `python tools/cuda_gate.py`. The command `python tools/gate_findings.py --output docs/gate-findings.json` runs both checks and writes the grouped findings. It returns a nonzero exit code while exceptions remain.
