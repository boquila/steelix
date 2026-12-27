# Steelix CPU on Linux and Apple Silicon

**Steelix CPU ran over 5× faster with AVX2 than with its generic x86 code.** ONNX Runtime CPU still led on Intel. On a virtual Mac, DINOv3 gained 4.4–5.0×. YOLO11n’s gain disappeared on repeat.

![Throughput, load, first and warm times](assets/cpu-simd-speed.svg)

Compare workers within each host. “Before” is [74097df](https://github.com/boquila/steelix/commit/74097df). Only Steelix was capped at AVX2. ONNX Runtime CPU 1.31.0 chose its own instructions. Both processed whole batches except ONNX Runtime on YOLO11n, which ran one image at a time.

## Linux

- **AVX2** · ONNX Runtime led on [Intel](https://github.com/boquila/steelix/actions/runs/51890567700) and on YOLO11n on [AMD](https://github.com/boquila/steelix/actions/runs/51894928478). Steelix led on [AMD DINOv3](https://github.com/boquila/steelix/actions/runs/51886434255). Intel loading slowed, first results improved.
- **[AVX-512](https://github.com/boquila/steelix/actions/runs/51889019841)** · Steelix led throughout. Versus earlier Steelix, YOLO11n lost 0.3–1.1% throughput. DINOv3 lost 0.5% at batch 1 and gained 1.1–1.9% at larger batches. Peak RAM rose 1.19–1.36 MiB.

Vectorizing filter setup reversed the [startup slowdown](https://github.com/boquila/steelix/actions/runs/51892644050). [Peak RAM](https://github.com/boquila/steelix/actions/runs/51894619418) stayed about 1.2 MiB higher.

```text
YOLO11n  ·  first result including load, ms  ·  shorter is better
                         Batch 1            Batch 4              Batch 8
Steelix CPU 74097df      ███ 25.93          █████████ 79.90       ███████████████████ 167.07
Steelix CPU 074e23d      ███ 26.64          █████████ 80.99       ███████████████████ 166.43
Steelix CPU 1d11fa6      ███ 25.15          █████████ 78.79       ██████████████████  165.15
ONNX Runtime CPU         ███████ 61.12      ██████████████ 124.74 ███████████████████████ 206.58
```

## Apple Silicon

Steelix led ONNX Runtime CPU in [all six comparisons](https://github.com/boquila/steelix/actions/runs/51893036313). DINOv3 took longer to load but returned its first result sooner. YOLO11n used more RAM at batch 1. A [12-trial repeat](https://github.com/boquila/steelix/actions/runs/51895502474) showed 2% lower YOLO11n throughput than earlier Steelix despite faster typical calls.

```text
Apple M1 virtual CPU  ·  batch 1  ·  images/s  ·  higher is better
                         YOLO11n                    DINOv3
Steelix CPU 74097df      ██████████████ 13.88       ███           2.98
Steelix CPU 1d11fa6      ██████████████ 13.59       ████████████ 11.96
ONNX Runtime CPU         ████████████   11.80       ██████████   10.25

YOLO11n  ·  warm batch 1 latency, ms  ·  lower is better
                         Median                 p95 and p99
Steelix CPU 74097df      ███████   65.14         ███████████     109.18
Steelix CPU 1d11fa6      █████     54.34         ███████████████ 145.05
ONNX Runtime CPU         ████████  82.57         █████████        91.16
```

### Earlier YOLO11n study

[NEON](https://github.com/boquila/steelix/actions/runs/51691606897) computes several values per instruction. Steelix CPU processed 4.14× as many images per second at batch 1. ONNX Runtime CPU won one trial and had a lower median trial maximum.

```text
YOLO11n  ·  batch 1  ·  images/s ↑ higher is better     warm median ms ↓
Steelix CPU before  ██████                    2.30         432.14
Steelix CPU NEON    ███████████████████████   9.54          99.34
ONNX Runtime CPU    ███████████████████       7.77         127.70
```

![YOLO11n speed, startup, latency, memory and scaling](assets/apple-cpu.svg)

All 9,172,800 output values matched within tolerance. Batch 4 scaled less. The [startup repeat](https://github.com/boquila/steelix/actions/runs/51690734998) confirmed higher peak RAM at batches 4 and 8 and slower loading at batch 8. First results improved throughout.

[Trials](apple-cpu.csv) · [Raw runs](apple-cpu.json) · [Full study](https://github.com/boquila/steelix/actions/runs/51688502146) · [Settings](https://github.com/boquila/steelix/tree/1c6c5f0eb153cc75192d4e8278a75a97d8ee1b64/tools/mac)

## Memory and batch scaling

![Peak RAM, Rust allocations and throughput relative to batch 1](assets/cpu-simd-memory.svg)

Reusing DINOv3 weights saved 27–81 MiB on Intel versus `f36dadf`. A [second host](https://github.com/boquila/steelix/actions/runs/51889368960) confirmed the savings but had a slower warm call at batch 1. Steelix made zero warm Rust allocations or frees. Both runtimes tied at zero Rust reallocations.

## AudioBirds mismatch

Steelix agreed across [Mac](https://github.com/boquila/steelix/actions/runs/51885954305) and [Linux](https://github.com/boquila/steelix/actions/runs/51885574490). ONNX Runtime CPU on Mac differed from the ONNX 1.22 reference with optimizations on and off. The cause remains unknown.

```text
MD_AudioBirds_V1  ·  output score  ·  closer to the independent reference is better
                                 ← more negative                       zero
ONNX reference                    ████████████████████████████████  −4.0176334
Steelix CPU before, both hosts    ████████████████████████████████  −4.0176330
Steelix CPU candidate, both       ████████████████████████████████  −4.0176339
ONNX Runtime CPU, Linux           ████████████████████████████████  −4.0176330
ONNX Runtime CPU, Mac                           ██████████████████  −2.2718582
```

<details>
<summary>Method and data</summary>

- Two threads per worker, identical [graphs](../tools/study.json) and [inputs](hub-results.json). Absolute error limit `0.0001 × (1 + abs(reference))`.
- Three or four trials with rotating order and fresh processes. Median across trials, two warm-ups and five timed batches per trial. Both p95 and p99 measure the slowest call. Startup checks timed one call and reversed the second rotation.
- Separate peak RAM and ten-call Rust allocation passes. CSV rows repeat those readings. Native heap counts unavailable.

[Trials](cpu-simd.csv) · [Raw runs by job ID](cpu-simd.json) · [Linux settings](https://github.com/boquila/steelix/tree/9ce8f74/tools/mac) · [Mac settings](https://github.com/boquila/steelix/tree/440294a/tools/mac)

</details>
