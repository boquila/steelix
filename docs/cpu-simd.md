# Steelix CPU on Linux and Apple Silicon

**Steelix CPU gained more than 5× over its old generic x86 path on both models. On Apple Silicon, DINOv3 gained 4.4–5.0× over the earlier NEON path.** ONNX Runtime CPU still beat capped Steelix on the Intel runner. The cap only affects Steelix. The virtual Mac had substantial run-to-run variation.

The YOLO11n graph accepts one image at a time in ONNX Runtime, so its CPU worker ran batches 4 and 8 sequentially. Steelix processed each batch jointly. Both runtimes processed DINOv3 batches jointly.

![Inputs per second, load time and first and warm response times for both models at batches 1, 4 and 8](assets/cpu-simd-speed.svg)

Each group compares CPU workers on the **same machine**. Before is [Steelix 74097df](https://github.com/boquila/steelix/commit/74097df250466fc97209e92a1aabf1ef9d486f36). New is the revision shown in that group. The optional fourth worker is [f36dadf](https://github.com/boquila/steelix/commit/f36dadf9842c1bfc20f5b5b811ce055bb899d212), before the memory improvement. ONNX Runtime CPU 1.31.0 (`402979a`) always selected its own instructions.

### Where the results differ

- [Final AVX2 run](https://github.com/boquila/steelix/actions/runs/51894928478) on an EPYC 9V45 used [1d11fa6](https://github.com/boquila/steelix/commit/1d11fa6b7ac5162750df5d92e80d784bf47973c1). YOLO11n processed 7.4–7.9× as many images per second as the previous generic path. ONNX Runtime led on throughput at all sizes. Steelix returned the first image sooner at batch 1. This host also supported AVX-512.
- [Linux AVX2 on Intel](https://github.com/boquila/steelix/actions/runs/51890567700) used [8c45a9f](https://github.com/boquila/steelix/commit/8c45a9f205ab7e39235949f4f885254aa543e463). Loading was slower than on the generic path. The first result arrived sooner at every size. ONNX Runtime led on throughput for both models at all sizes. The host exposed AVX-512. The cap applies to Steelix CPU kernels only.
- [Linux AVX2 on AMD](https://github.com/boquila/steelix/actions/runs/51886434255) used [50be6d8](https://github.com/boquila/steelix/commit/50be6d88b18a9ad8067b80926b8073c3b9c59f8d) on an EPYC 7763 without AVX-512. Steelix led ONNX Runtime on DINOv3, and ONNX Runtime led on YOLO11n. This earlier run preceded the memory improvement and extra overflow checks.
- [Native AVX-512](https://github.com/boquila/steelix/actions/runs/51889019841) on the EPYC 9V45 compared `f36dadf` with the original wide kernels. Steelix led ONNX Runtime at all sizes. Compared with the previous Steelix, YOLO11n throughput fell 0.3–1.1%. DINOv3 fell 0.5% at batch 1 and rose 1.1–1.9% at larger batches. Peak process RAM rose by 1.19–1.36 MiB.
- [Apple Silicon](https://github.com/boquila/steelix/actions/runs/51893036313) used [074e23d](https://github.com/boquila/steelix/commit/074e23da4c4dc56628213b833369b49bd6d77439). Steelix led ONNX Runtime on throughput across all six cases. YOLO11n throughput rose 9–11% over the previous Steelix, but batch 1 median latency rose and the slowest calls took longer at batches 1 and 4. The batch 1 first result took 4.22 ms longer and peak RAM rose 4.52 MiB. DINOv3 loading took 31–74 ms longer, though the first result arrived sooner at every size.

### Mac batch 1 repeat

The [longer repeat](https://github.com/boquila/steelix/actions/runs/51895502474) used the final code and [four rotations](https://github.com/boquila/steelix/tree/ac85956/tools/mac), alternating the order for 12 trials per worker. DINOv3 retained a clear gain. YOLO11n had a faster median call but slower outliers and 2% lower throughput than the previous Steelix. Its throughput gain from the shorter study did not hold up.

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

### AVX-512 startup after the final change

The [first repeat](https://github.com/boquila/steelix/actions/runs/51892644050) confirmed slower YOLO11n startup. After vectorizing filter preparation, the [final repeat](https://github.com/boquila/steelix/actions/runs/51894619418) on an EPYC 9V45 returned the first result sooner than the original Steelix at every batch size. The single warm call was within 1% at all sizes. Peak RAM was still about 1.2 MiB higher.

```text
YOLO11n  ·  first result including load, ms  ·  shorter is better
                         Batch 1            Batch 4              Batch 8
Steelix CPU 74097df      ███ 25.93          █████████ 79.90       ███████████████████ 167.07
Steelix CPU 074e23d      ███ 26.64          █████████ 80.99       ███████████████████ 166.43
Steelix CPU 1d11fa6      ███ 25.15          █████████ 78.79       ██████████████████  165.15
ONNX Runtime CPU         ███████ 61.12      ██████████████ 124.74 ███████████████████████ 206.58
```

## Memory and batch scaling

![Peak resident memory, Rust allocation counters and throughput relative to batch 1 for each model and CPU worker](assets/cpu-simd-memory.svg)

Reusing weight storage for DINOv3 reduced peak RAM by 26.94–80.55 MiB on the Intel Xeon 6975P-C compared with `f36dadf`. Load time fell by 9–13 ms. Warm throughput stayed within 1%. A [separate startup check](https://github.com/boquila/steelix/actions/runs/51889368960) on a Xeon 6973P-C also showed lower RAM and faster first results, but a slower single warm call at batch 1. The two jobs ran on different machines.

All Steelix versions recorded zero Rust allocations, reallocations and frees during the measured warm calls. ONNX Runtime's Rust wrapper recorded allocations and frees and tied at zero reallocations.

## The AudioBirds check on Mac failed

[Mac](https://github.com/boquila/steelix/actions/runs/51885954305) and [Linux](https://github.com/boquila/steelix/actions/runs/51885574490) produced the same Steelix output for this graph at batch 1. Mac ONNX Runtime returned a different score with graph optimizations both on and off. The cause remains open. These diagnostic runs used [36ce71c](https://github.com/boquila/steelix/commit/36ce71c52454c63ddf37e2342b90c0453479ecf5). Their timings are separate from the plots.

```text
MD_AudioBirds_V1  ·  output score  ·  closer to the independent reference is better
                                 ← more negative                       zero
ONNX reference                    ████████████████████████████████  −4.0176334
Steelix CPU before, both hosts    ████████████████████████████████  −4.0176330
Steelix CPU candidate, both       ████████████████████████████████  −4.0176339
ONNX Runtime CPU, Linux           ████████████████████████████████  −4.0176330
ONNX Runtime CPU, Mac                           ██████████████████  −2.2718582
```

The independent check used ONNX 1.22.0 `ReferenceEvaluator` on Windows with NumPy 2.4.6. Both the graph and input matched the SHA-256 hashes in the raw reports. The Mac check still fails by about 1.746. No tolerance was relaxed.

<details>
<summary>How to read and reproduce the runs</summary>

- AVX2 and NEON let a processor calculate several values in one instruction. FMA combines multiplication and addition with one rounding. The previous x86 path used the generic implementation without AVX-512. The previous Apple path already accelerated some convolutions with NEON.
- Each job used two threads per worker. The [study manifest](../tools/study.json) identifies the model and graph. The [Hub study](hub.md) supplies input hashes. The workers opened the same standalone graph with identical input bytes. Batches of 1, 4 and 8 count images per call.
- Each full run rotated worker order over three trials with three workers or four trials with four workers. Each fresh process made two warm-up calls and five timed calls. Throughput divides the number of images by total measured time. The plots use the median across trials. First result includes loading. Warm latencies cover the entire batch. With five calls, p95 and p99 both measure the slowest call, so long-run tail latency remains uncertain.
- Startup checks reversed the second rotation. They used one warm-up and one timed call per trial. They measured peak RAM separately and skipped allocation counts. The CSV omits their latency percentiles.
- A separate process measured peak resident memory with `/usr/bin/time`. Another counted Rust allocations, reallocations, frees and bytes over ten warm calls. The trial CSV repeats those single measurements. ONNX Runtime memory pool counters overlap with other memory measurements. Native heap counts were unavailable. GPU memory does not apply to CPU tests.
- Output checks ran separately. Every element must be finite and differ from ONNX Runtime CPU by at most `0.0001 + 0.0001 × abs(reference)`. A disagreement triggered another ONNX Runtime CPU run with graph optimizations disabled.
- See the [Linux settings and worker code](https://github.com/boquila/steelix/tree/9ce8f74/tools/mac) and [Mac settings and worker code](https://github.com/boquila/steelix/tree/440294a/tools/mac). Each JSON key is a GitHub run ID. The CSV keeps each trial. Shared runners can vary between jobs, so compare workers within a job.
- Before reducing the convolution tile size, the [first Mac comparison](https://github.com/boquila/steelix/actions/runs/51887711879) and [reverse-order repeat](https://github.com/boquila/steelix/actions/runs/51890064953) both found about 10% lower YOLO11n throughput at batch 4 versus the earlier NEON path. Those measurements stay in the CSV and JSON. The Mac plot shows the later run with smaller tiles.
- The [Intel check of the smaller tiles](https://github.com/boquila/steelix/actions/runs/51892013680) measured 6.5–6.6× the old generic throughput for YOLO11n. It preceded the final filter preparation change. The [first Mac pilot](https://github.com/boquila/steelix/actions/runs/51884974523) did not record the selected instruction set. Both runs are in the CSV and JSON.

</details>

[Raw JSON](cpu-simd.json) · [Trial CSV](cpu-simd.csv) · [Windows study](performance-comparison.md)
