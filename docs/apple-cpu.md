# YOLO11n on Apple Silicon

**Steelix CPU processed 4.14× as many images per second as before at batch 1.** Its median was 23% above ONNX Runtime CPU on this virtual Mac. ONNX Runtime won one of the three trials and had a lower median trial maximum. The [final batch 1 run](https://github.com/boquila/steelix/actions/runs/51691606897) used revision `2547920` with two CPU threads.

```text
YOLO11n  ·  batch 1  ·  images/s ↑ higher is better     warm median ms ↓
Steelix CPU before  ██████                    2.30         432.14
Steelix CPU NEON    ███████████████████████   9.54          99.34
ONNX Runtime CPU    ███████████████████       7.77         127.70
```

The final batch 1 run recorded 0.65 ms more load time than before. The first result including loading arrived in 112.56 ms. With only five timed calls per trial, the maximum is a poor estimate of long-run tail latency.

## All three batch sizes

The full study used `e916a72`, before the final load-time change. The bottom row of charts shows a separate startup check on `2547920`. Each comparison uses measurements from a single job.

The new CPU path uses NEON, Arm instructions that calculate several values at once. It reuses filter weights across nearby pixels. At batches 4 and 8, Steelix processes the batch together. ONNX Runtime runs one image at a time because the same ONNX file specifies a fixed batch of one.

![Throughput, startup, warm latency, peak RAM, Rust allocations and scaling at batches 1, 4 and 8](assets/apple-cpu.svg)

**All outputs passed.** For each Steelix revision, all 9,172,800 output values across the three batches were within tolerance of ONNX Runtime CPU. The largest absolute difference for the new path was 0.00443. The check allows an error of `0.0001 + 0.0001 × |reference|` per value.

**Tradeoffs.** Batch 4 gained less throughput relative to batch 1 than before, even though its absolute speed improved. In the full run the new path took longer to load at batch 8 and used more peak RAM at batches 4 and 8. A [six-trial repeat](https://github.com/boquila/steelix/actions/runs/51689757103) found a smaller gap.

The [final revision](https://github.com/boquila/steelix/commit/254792063dad0faf7c68bd42dc92fd53474f768f) also checks several filter weights at once during loading. In its [startup run](https://github.com/boquila/steelix/actions/runs/51690734998), median batch 8 load time was 1.21 ms higher than before NEON. Peak RAM rose by 0.10 MiB at batch 4 and 0.17 MiB at batch 8. The first batch finished sooner at all three sizes. On the single timed call after startup, ONNX Runtime won batch 4 in the first repeat and batch 1 in the final startup run.

[Trial CSV](apple-cpu.csv) · [Raw JSON](apple-cpu.json) · [Full study](https://github.com/boquila/steelix/actions/runs/51688502146) · [Full study settings](https://github.com/boquila/steelix/tree/1c6c5f0eb153cc75192d4e8278a75a97d8ee1b64/tools/mac) · [Final batch 1 settings](https://github.com/boquila/steelix/tree/454ff59b7f5b263e1d6789ed0ab5b68d498b032c/tools/mac)

<details>
<summary>How the comparison works</summary>

- A GitHub Actions virtual Apple M1 with three virtual cores and 7 GiB of RAM ran all three CPU workers serially with two threads each. Steelix [before](https://github.com/boquila/steelix/commit/134dc4080416f47c1800ceb4fb834d7cb802390c) and [with NEON](https://github.com/boquila/steelix/commit/e916a721736480a8e48ed93487e2dfb12fba196b) used release builds. ONNX Runtime CPU used version 1.31.0, revision `402979a`.
- All workers used the same standalone graph from the [study manifest](../tools/study.json) and the [Hub study](hub.md) inputs. The runner verified file and input hashes. Accuracy checks ran separately.
- The full run and final batch 1 run used three trials per batch size and runtime with rotating order, a fresh process, two warm-up calls and five timed calls. Bars show medians across trials. Throughput divides the number of images by elapsed time. Latencies cover a complete batch. First result includes model loading. Batch scaling divides throughput by each runtime’s own batch 1 throughput.
- Separate passes measured peak resident memory with `/usr/bin/time -l` and counted allocations over ten warm calls. The CSV repeats those single measurements on each timing row. Both Steelix revisions tied at zero Rust allocations, reallocations and frees. All workers tied at zero Rust reallocations. The ONNX Runtime CPU pool recorded two allocation requests per image, separate from the Rust wrapper. No native heap trace was collected. GPU memory does not apply to these CPU runs.

- The two startup checks used separate virtual Mac jobs. Each ran six trials with the second rotation reversed. Load and peak RAM came from separate processes, each with a first call and one timed call. These runs measure startup. The CSV leaves their latency percentiles blank. The JSON groups the four original reports by GitHub run ID.

</details>
