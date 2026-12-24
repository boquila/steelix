# Does Steelix keep its speed advantage on AMD, Intel and NVIDIA GPUs?

**Allow about 3 h 07 min for 110 Ultralytics models at batch 1 on one new Windows PC.** With the proposed single executable, allow about **15 minutes for setup and export** and **2 h 53 min for the benchmark**. Reserve 4 hours. The old 90-minute setup allowance gave 4 h 23 min and a 5-hour reservation. Both are projections from the same RTX 5080 data.

**Design only.** The launcher has not been built. The estimate assumes prepared downloads, a working graphics driver, a sustained 250 Mbps connection and a machine taking 2.5 times the local benchmark time. Totals use unrounded minutes. No other GPU has been timed for this plan.

Every test compares **Steelix WGPU (Vulkan) with ONNX Runtime WebGPU (Vulkan)** on the same GPU. Measure throughput in inputs per second. A batch is the number of inputs processed together. The Windows studies include Steelix CPU and ONNX Runtime CPU. The five-model study also tests ONNX Runtime WebGPU (Direct3D 12).

## Proposed one-command setup

**The first version would run 110 models at batch 1 on Windows x64.** A user downloads one signed executable and runs it. No Git checkout, compiler, Python installation or model export on the rental. These are proposed commands.

```powershell
.\steelix-bench.exe
.\steelix-bench.exe --check
.\steelix-bench.exe --study ultralytics --batches 1 --resume
```

The first command runs the full 110-model batch-1 study including application checks. The second runs only the hardware check. The third resumes the same study after an interruption. Later versions would add `--study five`, `--study hub` and `--study all`. With all studies selected, each would keep its own supported batch sizes.

| When | What the executable does |
| --- | --- |
| Before renting | Build the launcher once per release. Bundle the existing release runners, separate measurement builds, CPU reference, Vulkan and packaged Dawn libraries, app verifiers and their dependencies. Prepare the exact ONNX files, input generation steps and checksums outside the rental. Pin a signed file list with versions, byte sizes, hashes and permitted download locations. Keep restricted assets in authorized storage. |
| First minute | Validate the signed file list and unpack into a versioned user cache. Show OS, driver, GPU, available GPU memory and free disk space. Choose the hardware adapter automatically on a single-GPU PC. List adapters and require an explicit choice if ambiguous. Check the required scratch space, cache hits, missing bytes and estimated finish time before bulk downloads. |
| Before model downloads | Run a tiny bundled graph through ONNX Runtime CPU and both Vulkan paths. Verify adapter identity, actual Vulkan execution, GPU work in the ONNX Runtime trace and agreement with the CPU output. Fail early on software rendering, a wrong device, CPU-only fallback or an incorrect result. Show the failing check and remedy. Test Direct3D 12 when requested. |
| Download | Fetch only missing files for the selected studies and batches. Resume partial transfers when supported. Check SHA-256 while streaming, move verified files into the cache and retry corrupt files. Recheck cached content before reuse. Finish all transfers before timing. |
| Measure | Use isolated processes for each pass. Give both runtimes the same verified standalone graph and input bytes. Keep accuracy, timing, memory and allocation passes separate. Retain the application checks. Mark missing counters and unsupported first-use tests explicitly. Show completed cases, estimated remaining time and the first error. |
| Resume | Save each completed pair atomically. Reuse it only if the release, binaries, files, inputs, settings, GPU, OS and driver match. Repeat both sides of an interrupted pair. On a replacement machine, reuse verified assets and start fresh measurements. |
| Finish | Produce one local archive containing a readable summary, CSV, raw trials, accuracy differences, traces, hardware, hashes, missing measurements and stage durations. Use distinct exit states for complete, differences, incomplete and execution failure. Print its path. If a persistent folder is configured, write checkpoints there throughout the run. |

**Keep one benchmark implementation.** Package the existing [study driver](../tools/ultralytics/benchmark.py) and its private dependencies behind the launcher. Keep the timing executables unchanged. Use separate library directories for Vulkan and Direct3D 12. Pass only the requested study, batches, files and results directory to the driver. Name the local archive `steelix-results-<run-id>.zip`. A partial run must list unfinished cases and never count them as wins.

**Release check.** On a clean Windows PC with the vendor driver installed, compare a small run with the existing scripts on the same build. Check graph and input hashes, outputs, backends, counts and trial order. Test a corrupt file, missing Vulkan, interrupted download, interrupted trial, changed driver and offline rerun with a complete cache. Before trusting the time budget, log setup, transfer and export separately on the first rental. Confirm that all 110 timing cases and 92 application checks finish for batch 1.

## Choose the workload

**For a quick portability check, start with 5 models at batches 1, 4 and 8.** Choose 110 at batch 1 for broad vision coverage. All 146 names at batch 1 fit the same four-hour reservation by less than two minutes. Use the smaller study if a hard stop matters.

| Models | Batch sizes | Cases | Download | Setup and export | Benchmark | Total per new PC | Reserve |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | 1 | 5 | 2.5 GB | 6.3 min | 15.4 min | 22 min | `▌` 1 h |
| 5 | 1, 4, 8 | 15 | 2.6 GB | 6.4 min | 79.4 min | 1 h 26 min | `█` 2 h |
| 36 BoquilaHub | 1 | 36 | 8.6 GB | 9.6 min | 30.6 min | 40 min | `▌` 1 h |
| 36 BoquilaHub | 1, 2, 4, 8 | 144 | 8.6 GB | 9.6 min | 340.8 min | 5 h 50 min | `███` 6 h |
| **110 Ultralytics** | **1** | **110** | **18.5 GB** | **14.9 min** | **172.5 min** | **3 h 07 min** | **`██` 4 h** |
| 110 Ultralytics | 1, 4, 8 | 330 | 36.5 GB | 24.5 min | 1,376.0 min | 23 h 20 min | `████████████` 24 h |
| 146 distinct names | 1 | 151 | 27.9 GB | 19.9 min | 218.5 min | 3 h 58 min | `██` 4 h |
| 146 distinct names | 1, 4, 8 plus batch 2 for 36 | 489 | 45.9 GB | 29.5 min | 1,796.2 min | 30 h 26 min | `███████████████▌` 31 h |

One block is two reserved hours. Shorter is faster. Choose a row. The 146-name options combine all three studies with one setup per machine. Each new GPU gets the same allowance until a pilot measures its speed. The estimates for other studies assume the launcher design has been extended to them.

**Why 151 cases for 146 names?** A case is one model, batch size and study before counting runtimes or trials. The [5-model study](performance-comparison.md), [36 BoquilaHub models](hub.md) and [110 Ultralytics models](ultralytics.md) share five names. SpeciesNet, DINOv3 ViT-S/16, Perch, YOLO26n-seg and YOLO11n-seg each appear twice. Keep both tests because the inputs or exports can differ. The full count is 5 × 3 + 36 × 4 + 110 × 3 = 489.

## Which GPU to test first

**Allow about 4 h 54 min and $14 for the first four machines running 5 models at batches 1, 4 and 8.** Reserve 6 h 37 min if using whole-hour slots. This assumes a borrowed Intel PC, which is unconfirmed. The [Intel rental](#intel-access) was booked out when checked and requires a Linux port.

| Order | GPU | Test objective | Expected time | Cumulative time |
| --- | --- | --- | ---: | --- |
| 1 | NVIDIA RTX 5080 · Blackwell | Establish the local reference using cached files | 37 min | `▋` 37 min |
| 2 | AMD Radeon Pro V710 · RDNA 3 | Check a different graphics driver and GPU vendor | 1 h 26 min | `██` 2 h 03 min |
| 3 | Intel Arc B580 · Xe2 | Check a third vendor on Windows | 1 h 26 min | `███▌` 3 h 28 min |
| 4 | NVIDIA RTX 3090 · Ampere | Test an older NVIDIA architecture | 1 h 26 min | `████▉` 4 h 54 min |
| 5 | AMD Radeon Pro V620 · RDNA 2 | Check whether AMD results persist on an older generation | 1 h 26 min | `██████▍` 6 h 20 min |
| 6 | NVIDIA RTX 4080 · Ada Lovelace | Hold back a second NVIDIA generation to verify later changes | 1 h 26 min | `███████▊` 7 h 46 min |

Shorter bars take less time. One block is one hour. Round after summing. If a GPU produces wrong answers, falls back to software rendering or repeatedly loses on Vulkan, investigate that case before broadening coverage. The two professional AMD cards leave desktop Radeon drivers untested.

## Total time and cash budget

The first two prices cover Windows rentals. The last column assumes the two AMD and two NVIDIA rentals, one borrowed Intel PC and the local RTX 5080. It includes a fresh local control. The local machine and borrowed PC add no rental fees.

| Models and batches | 2 AMD GPUs | 2 AMD + 2 NVIDIA GPUs | Intel B70 rental instead of a loan, extra | All 6 machines, reserved serially |
| --- | ---: | ---: | ---: | ---: |
| 5 · 1 | $4 | $16 | €1.10 | `▌` 5 h 12 min |
| 5 · 1, 4, 8 | $6 | $18 | €1.65 | `█` 10 h 37 min |
| 36 · 1 | $12 | $32 | €1.10 | `▌` 5 h 18 min |
| 36 · 1, 2, 4, 8 | $20 | $40 | €4.40 | `███▎` 32 h 22 min |
| **110 · 1** | **$17** | **$37** | **€2.75** | **`██▏` 21 h 15 min** |
| 110 · 1, 4, 8 | $50 | $100 | €16.50 | `████████████▉` 129 h 16 min |
| 146 names · 1 | $17 | $37 | €2.75 | `██▏` 21 h 33 min |
| 146 names · 1, 4, 8 plus 2 for 36 | $61 | $123 | €21.45 | `████████████████▊` 167 h 04 min |

One block is ten hours. Shorter is faster. USD and EUR are separate. The Intel column includes whole prepaid hours for repeats. For the AMD pair alone, allow twice the per-machine slot plus the local control. For the four Windows rentals, allow four slots plus the local control. **A 31-hour slot per GPU means about a week for all six machines.** Queue time, interruptions, engineering work and actual reruns can extend these totals.

### Intel access

- **Windows first.** Borrow an [Arc B580][b580] for the matched Windows study. An [Arc A770][a770] adds an older discrete design. A laptop with [Arc 140V graphics][i140] tests shared system memory. For each optional machine, allow a separate slot and check the actual adapter, power mode and memory limits. Report laptop results separately.
- **Hourly alternative.** [Trooper.AI][intelprice] listed the Arc Pro B70 in Frankfurt at €0.55/hour for `vanguard.m1.de-fra` with eight virtual CPUs. The order page showed it booked out when checked. [Ubuntu and Vulkan are advertised][intelhw]. The [prepaid terms][intelpay] can require a starting balance. Confirm capacity and the minimum before paying.
- **Linux prerequisite.** The [Vulkan helper](../tools/study.py) copies Windows executables and a Dawn DLL. The Ultralytics runner also needs a Linux port. First prepare compatible Linux release binaries and verify hardware Vulkan in **both** runtimes. Run a Linux RTX 5080 control with the same Linux build. Add that local control time if keeping the Windows control too. The rental estimate uses the Windows time allowance as a placeholder and excludes porting and validation work. Linux results cannot supply Windows Direct3D 12 or Windows heap counts.

<details>
<summary><strong>Rental rates, alternatives and cost calculations</strong></summary>

Windows hourly prices checked 24 December 2026 in USD before tax. Shorter bars cost less. Azure prices are for full GPUs.

| GPU | Architecture | Machine | Hourly rate |
| --- | --- | --- | --- |
| AMD Radeon Pro V710 | RDNA 3 | [Azure Spot, East US][v710] · `Standard_NV24ads_V710_v5` | `███████████▌` $0.573619 |
| AMD Radeon Pro V620 | RDNA 2 | [Azure Spot, East US 2][v620] · `Standard_NG32ads_V620_v1` | `██████████████▊` $0.741418 |
| NVIDIA RTX 3090 | Ampere | [SkyRig][sky] | `█████████████` $0.65 estimated |
| NVIDIA RTX 4080 | Ada Lovelace | [SkyRig][sky] | `█████████████▋` $0.68 estimated |
| NVIDIA RTX 5080 | Blackwell | Local reference | $0 rental |

**AMD.** Check [Spot capacity and interruption history][spot] before booking. If needed, check West US 3 for the V620 ($0.741418/hour) or North Central US for the V710 ($0.647539/hour). Save each finished pair of measurements off the machine. Rerun both runtimes after an interruption. At two hours per GPU, Spot brings AMD compute down from $14.23 on demand to $2.63.

**NVIDIA.** [SkyRig][sky] lists $0.35/hour and $0.38/hour with four virtual CPUs and 16 GB of RAM. Both estimates add $0.30/hour for at least eight virtual CPUs, 32 GB of RAM and storage. Confirm the configured prices and [workload terms][skyterms] before paying.

**Optional consumer Radeon test.** [RentGPUPower][radeon] listed a Linux RX 6600 at $0.07/hour and RX 7700 XT at $0.16/hour. Two hours each would use $0.46 of credit. A [first $5 card top-up][fees] costs $5.78. Apply the same Linux checks as for Intel. Keep these results separate from the Windows study.

Set `h` to the reserved hours per new machine. Allow `e` of $1 per Windows rental for storage and transfers for 5 models or $5 for any larger study. The 25% contingency covers some repeats. Round the USD cash budget up once, after summing. The [SkyRig $10 minimum][credits] assumes a zero starting balance. Unused credits stay in the account.

```text
AMD pair usage (USD)      = h × (0.573619 + 0.741418)
NVIDIA pair usage (USD)   = h × (0.65 + 0.68)
AMD pair cash (USD)       = 1.25 × AMD pair usage + 2 × e
Four rentals (USD)        = AMD pair cash + max(10, 1.25 × NVIDIA pair usage) + 2 × e
Intel add-on (EUR)        = 0.55 × round_up_to_whole_hour(1.25 × h)
```

For the first four machines in the priority list, the RTX 5080 and borrowed B580 cost $0 in rent. The V710 costs $1.15 for two hours and the RTX 3090 uses an estimated $1.30 of prepaid credit. With reserves, the cash needed is 1.25 × 2 × $0.573619 + $10 + $2 = $13.43, rounded up to **$14**. The Intel rental would add €1.10 for two hours of use, or €1.65 with a spare hour.

These estimates exclude tax, labor, electricity and extra licenses. Delete rented disks and public IPs after exporting results.

</details>

## Where the benchmark time goes

Estimates below are minutes on **one new machine**, excluding setup. The five models cover image segmentation, animal classification, image features, audio and text. Shorter bars mean less time. One block is about two minutes.

| Model | Batch 1 | Batch 4 | Batch 8 | Total minutes |
| --- | ---: | ---: | ---: | --- |
| `dinov3-vits16` | 2.92 | 3.73 | 5.16 | `█████▉` 11.81 |
| `yolo26n-seg` | 2.53 | 3.79 | 5.77 | `██████` 12.10 |
| `perch-v2` | 2.85 | 4.46 | 7.23 | `███████▎` 14.54 |
| `embeddinggemma-300m` | 3.36 | 4.68 | 6.76 | `███████▍` 14.81 |
| `SpeciesNetv4.0.0a` | 3.75 | 7.72 | 14.69 | `█████████████▏` 26.16 |

<details>
<summary><strong>36 BoquilaHub models · minutes per batch size on one machine</strong></summary>

Shortest total first. Each block represents 4 minutes. Shorter is faster. Setup is excluded.

| Model | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Total minutes |
| --- | ---: | ---: | ---: | ---: | --- |
| `yolov11n` | 0.15 | 0.19 | 0.26 | 0.40 | `▎` 1.00 |
| `MD_AudioBirds_V1` | 0.19 | 0.22 | 0.28 | 0.39 | `▎` 1.09 |
| `MDv1000-spruce` | 0.17 | 0.21 | 0.32 | 0.49 | `▎` 1.20 |
| `yolo11n-seg` | 0.17 | 0.22 | 0.32 | 0.52 | `▎` 1.24 |
| `dinov3-vits16` | 0.24 | 0.27 | 0.33 | 0.47 | `▍` 1.32 |
| `dinov3-vits16plus` | 0.27 | 0.30 | 0.37 | 0.54 | `▍` 1.48 |
| `batdetect2-uk` | 0.19 | 0.27 | 0.44 | 0.79 | `▍` 1.69 |
| `flat-bugN` | 0.22 | 0.33 | 0.55 | 1.00 | `▌` 2.11 |
| `Alita` | 0.35 | 0.43 | 0.60 | 1.05 | `▋` 2.43 |
| `perch-v2` | 0.47 | 0.52 | 0.64 | 0.95 | `▋` 2.59 |
| `dinov3-vitb16` | 0.42 | 0.51 | 0.72 | 1.14 | `▊` 2.79 |
| `MDv1000-sorrel` | 0.32 | 0.48 | 0.86 | 1.58 | `▊` 3.25 |
| `HerdNet-General` | 0.33 | 0.52 | 0.90 | 1.68 | `▉` 3.42 |
| `pyronear-yolov11s` | 0.35 | 0.54 | 0.94 | 1.76 | `▉` 3.59 |
| `pyronear-yolov8s` | 0.35 | 0.54 | 0.95 | 1.75 | `▉` 3.59 |
| `SpeciesNetv4.0.0a` | 0.54 | 0.67 | 0.95 | 1.73 | `█` 3.89 |
| `SpeciesNetv4.0.0b` | 0.55 | 0.67 | 0.96 | 1.73 | `█` 3.91 |
| `MDv1000-larch` | 0.45 | 0.69 | 1.19 | 2.18 | `█▏` 4.52 |
| `flat-bugS` | 0.40 | 0.67 | 1.22 | 2.29 | `█▏` 4.59 |
| `MDV6-yolov9c` | 0.48 | 0.75 | 1.28 | 2.40 | `█▎` 4.91 |
| `MDv1000-cedar` | 0.51 | 0.79 | 1.44 | 2.88 | `█▍` 5.62 |
| `cai_uk_mammals_yolo10x_v1.0.0` | 0.65 | 1.08 | 1.94 | 3.74 | `█▉` 7.41 |
| `OWL` | 0.99 | 1.38 | 2.06 | 3.44 | `██` 7.87 |
| `dinov3-vitl16` | 1.24 | 1.51 | 2.13 | 3.52 | `██▏` 8.40 |
| `cai_uk_mammals_yolo26x_v1.0.0` | 0.79 | 1.34 | 2.33 | 4.39 | `██▎` 8.85 |
| `bioclip2` | 1.29 | 1.67 | 2.56 | 4.36 | `██▌` 9.89 |
| `flat-bugM` | 0.80 | 1.42 | 2.65 | 5.15 | `██▌` 10.03 |
| `MDV6-yolov9e` | 0.97 | 1.62 | 2.86 | 5.44 | `██▊` 10.89 |
| `boquilanet-gen` | 1.19 | 2.14 | 4.02 | 7.84 | `███▊` 15.18 |
| `boquilanet-cl` | 1.20 | 2.15 | 4.07 | 7.91 | `███▉` 15.32 |
| `flat-bugL` | 1.37 | 2.47 | 4.70 | 9.26 | `████▌` 17.80 |
| `MDv1000-redwood` | 2.45 | 4.32 | 8.18 | 15.70 | `███████▋` 30.65 |
| `MDv5a` | 2.47 | 4.32 | 8.15 | 15.71 | `███████▋` 30.66 |
| `MDv5b` | 2.48 | 4.33 | 8.11 | 15.87 | `███████▊` 30.78 |
| `cfd-yolov12x-1.00` | 2.43 | 4.55 | 8.79 | 17.84 | `████████▍` 33.60 |
| `MDV6-yolov9-e-1280` | 3.15 | 5.90 | 11.51 | 22.69 | `██████████▊` 43.25 |

</details>

<details>
<summary><strong>110 Ultralytics models · minutes per batch size on one machine</strong></summary>

The table excludes the shared application checks. Add about 23 minutes once per machine for those checks.

Shortest total first. Each block represents 8 minutes. Shorter is faster. Setup is excluded.

| Model | Batch 1 | Batch 4 | Batch 8 | Total minutes |
| --- | ---: | ---: | ---: | --- |
| `yolo26n-cls` | 0.39 | 0.40 | 0.43 | `▏` 1.22 |
| `PP-LCNet_x0_25_textline_ori` | 0.71 | 0.39 | 0.36 | `▏` 1.46 |
| `yolo11n-cls` | 0.49 | 0.49 | 0.49 | `▏` 1.47 |
| `yolo26n-reid` | 0.51 | 0.50 | 0.50 | `▎` 1.52 |
| `yolo26s-reid` | 0.49 | 0.54 | 0.58 | `▎` 1.61 |
| `cyrillic_PP-OCRv5_mobile_rec` | 0.47 | 0.54 | 0.61 | `▎` 1.62 |
| `el_PP-OCRv5_mobile_rec` | 0.47 | 0.54 | 0.61 | `▎` 1.62 |
| `th_PP-OCRv5_mobile_rec` | 0.49 | 0.55 | 0.62 | `▎` 1.65 |
| `ta_PP-OCRv5_mobile_rec` | 0.49 | 0.55 | 0.62 | `▎` 1.65 |
| `devanagari_PP-OCRv5_mobile_rec` | 0.48 | 0.55 | 0.63 | `▎` 1.65 |
| `en_PP-OCRv5_mobile_rec` | 0.50 | 0.55 | 0.61 | `▎` 1.66 |
| `eslav_PP-OCRv5_mobile_rec` | 0.49 | 0.55 | 0.63 | `▎` 1.66 |
| `te_PP-OCRv5_mobile_rec` | 0.49 | 0.55 | 0.62 | `▎` 1.66 |
| `latin_PP-OCRv5_mobile_rec` | 0.49 | 0.55 | 0.63 | `▎` 1.67 |
| `korean_PP-OCRv5_mobile_rec` | 0.50 | 0.57 | 0.66 | `▎` 1.73 |
| `yolov8n-cls` | 0.41 | 0.57 | 0.84 | `▎` 1.82 |
| `arabic_PP-OCRv5_mobile_rec` | 0.65 | 0.62 | 0.66 | `▎` 1.93 |
| `yolo26m-reid` | 0.64 | 0.71 | 0.89 | `▎` 2.24 |
| `yolo26l-reid` | 0.70 | 0.80 | 1.01 | `▍` 2.51 |
| `yolo26n-text` | 0.64 | 0.90 | 1.33 | `▍` 2.88 |
| `yolov8s-cls` | 0.49 | 0.92 | 1.54 | `▍` 2.96 |
| `yolo26n` | 0.67 | 0.95 | 1.42 | `▍` 3.04 |
| `yolo26s-cls` | 0.53 | 0.95 | 1.59 | `▍` 3.07 |
| `yolo11s-cls` | 0.53 | 0.96 | 1.60 | `▍` 3.09 |
| `yolov8n` | 0.69 | 1.01 | 1.48 | `▍` 3.18 |
| `yolov8n-pose` | 0.64 | 1.01 | 1.57 | `▍` 3.22 |
| `PP-OCRv6_medium_rec` | 0.83 | 1.02 | 1.38 | `▍` 3.23 |
| `yolo11n` | 0.78 | 1.02 | 1.47 | `▍` 3.28 |
| `yolo11n-pose` | 0.75 | 1.06 | 1.60 | `▍` 3.42 |
| `yolo26n-pose` | 0.74 | 1.09 | 1.60 | `▍` 3.43 |
| `yolo26x-reid` | 0.87 | 1.13 | 1.58 | `▌` 3.58 |
| `yolo11n-seg` | 0.71 | 1.14 | 1.81 | `▌` 3.66 |
| `yolo26n-seg` | 0.72 | 1.14 | 1.81 | `▌` 3.67 |
| `yolov8n-seg` | 0.69 | 1.16 | 1.89 | `▌` 3.74 |
| `yolo26s` | 0.81 | 1.53 | 2.68 | `▋` 5.01 |
| `yolo26s-text` | 0.81 | 1.53 | 2.68 | `▋` 5.03 |
| `yolo11s` | 0.82 | 1.53 | 2.71 | `▋` 5.06 |
| `yolo26s-obb` | 0.82 | 1.59 | 2.77 | `▋` 5.19 |
| `yolo11s-obb` | 0.82 | 1.61 | 2.84 | `▋` 5.27 |
| `yolov8s` | 0.83 | 1.64 | 2.82 | `▋` 5.29 |
| `yolov8s-pose` | 0.82 | 1.69 | 2.93 | `▋` 5.43 |
| `yolo11s-pose` | 0.87 | 1.70 | 2.94 | `▊` 5.51 |
| `yolo26n-obb` | 0.80 | 1.71 | 3.09 | `▊` 5.60 |
| `yolo26s-pose` | 0.94 | 1.77 | 3.01 | `▊` 5.73 |
| `yolov8n-obb` | 0.85 | 1.80 | 3.22 | `▊` 5.87 |
| `yolo26n-sem` | 0.73 | 1.83 | 3.42 | `▊` 5.99 |
| `yolo11n-obb` | 1.04 | 1.92 | 3.37 | `▊` 6.33 |
| `yolov8m-cls` | 0.81 | 1.94 | 3.65 | `▊` 6.41 |
| `yolov8s-seg` | 0.88 | 1.97 | 3.56 | `▊` 6.41 |
| `yolo11s-seg` | 0.91 | 1.96 | 3.56 | `▊` 6.43 |
| `yolo26m-cls` | 0.77 | 1.94 | 3.74 | `▊` 6.45 |
| `yolo11m-cls` | 0.77 | 1.94 | 3.76 | `▊` 6.48 |
| `yolo26s-seg` | 0.97 | 2.07 | 3.70 | `▉` 6.75 |
| `yolo26n-depth` | 0.94 | 2.14 | 3.74 | `▉` 6.82 |
| `yolo26l-cls` | 0.89 | 2.32 | 4.59 | `█` 7.80 |
| `yolo11l-cls` | 0.90 | 2.32 | 4.58 | `█` 7.80 |
| `yolo26s-depth` | 1.12 | 2.94 | 5.60 | `█▎` 9.66 |
| `yolov8m` | 1.37 | 3.24 | 6.05 | `█▍` 10.66 |
| `yolo26m` | 1.22 | 3.23 | 6.35 | `█▍` 10.80 |
| `yolov8m-pose` | 1.33 | 3.31 | 6.23 | `█▍` 10.87 |
| `yolo26m-text` | 1.24 | 3.27 | 6.42 | `█▍` 10.93 |
| `yolo26s-sem` | 1.13 | 3.25 | 6.58 | `█▍` 10.95 |
| `yolo11m-obb` | 1.26 | 3.28 | 6.52 | `█▍` 11.06 |
| `yolo26m-obb` | 1.26 | 3.35 | 6.51 | `█▍` 11.12 |
| `yolo11m-pose` | 1.26 | 3.31 | 6.58 | `█▍` 11.15 |
| `yolo11m` | 1.44 | 3.37 | 6.45 | `█▍` 11.25 |
| `yolov8l-cls` | 1.25 | 3.46 | 6.88 | `█▌` 11.59 |
| `yolo26m-pose` | 1.37 | 3.52 | 6.78 | `█▌` 11.68 |
| `yolov8s-obb` | 1.37 | 3.69 | 6.88 | `█▌` 11.94 |
| `yolov8m-seg` | 1.44 | 3.88 | 7.60 | `█▋` 12.93 |
| `yolo26l` | 1.44 | 3.90 | 7.74 | `█▋` 13.08 |
| `yolo26l-text` | 1.43 | 3.91 | 7.76 | `█▋` 13.10 |
| `yolo11l-obb` | 1.46 | 3.93 | 7.79 | `█▋` 13.18 |
| `yolo11l-pose` | 1.47 | 3.99 | 7.89 | `█▋` 13.35 |
| `yolo26l-obb` | 1.48 | 3.99 | 7.91 | `█▋` 13.37 |
| `yolo11l` | 1.70 | 4.07 | 7.87 | `█▊` 13.63 |
| `yolo26l-pose` | 1.62 | 4.21 | 8.23 | `█▊` 14.05 |
| `yolo11m-seg` | 1.53 | 4.49 | 8.84 | `█▉` 14.85 |
| `yolo26x-cls` | 1.42 | 4.44 | 9.01 | `█▉` 14.87 |
| `yolo11x-cls` | 1.43 | 4.44 | 9.01 | `█▉` 14.89 |
| `yolo26m-seg` | 1.62 | 4.72 | 9.38 | `██` 15.71 |
| `yolo11l-seg` | 1.76 | 5.15 | 10.23 | `██▏` 17.14 |
| `yolo26m-depth` | 1.72 | 5.20 | 10.47 | `██▏` 17.39 |
| `yolov8x-cls` | 1.73 | 5.31 | 10.38 | `██▏` 17.42 |
| `yolov8l` | 1.83 | 5.39 | 10.75 | `██▎` 17.97 |
| `yolo26l-seg` | 1.83 | 5.49 | 10.72 | `██▎` 18.04 |
| `yolov8l-pose` | 1.84 | 5.46 | 10.94 | `██▎` 18.25 |
| `rtdetr-l` | 2.56 | 5.94 | 11.24 | `██▌` 19.75 |
| `yolo26l-depth` | 2.04 | 6.19 | 12.49 | `██▋` 20.72 |
| `yolov8l-seg` | 2.11 | 6.57 | 13.16 | `██▊` 21.84 |
| `yolo26m-sem` | 2.01 | 7.26 | 15.12 | `███` 24.39 |
| `yolo26x` | 2.34 | 7.50 | 15.30 | `███▏` 25.14 |
| `yolo26x-text` | 2.38 | 7.58 | 15.60 | `███▎` 25.56 |
| `yolo11x` | 2.58 | 7.60 | 15.43 | `███▎` 25.60 |
| `yolo11x-obb` | 2.40 | 7.62 | 15.59 | `███▎` 25.61 |
| `yolo26x-obb` | 2.40 | 7.72 | 15.73 | `███▎` 25.84 |
| `yolo11x-pose` | 2.43 | 7.74 | 15.74 | `███▎` 25.92 |
| `yolo26x-pose` | 2.41 | 7.69 | 15.88 | `███▎` 25.98 |
| `yolov8m-obb` | 2.48 | 8.02 | 15.55 | `███▎` 26.04 |
| `yolov8x` | 2.81 | 8.39 | 16.24 | `███▍` 27.44 |
| `yolov8x-pose` | 2.65 | 8.50 | 16.80 | `███▌` 27.96 |
| `yolo26l-sem` | 2.44 | 8.81 | 18.64 | `███▊` 29.89 |
| `rtdetr-x` | 3.20 | 9.07 | 17.91 | `███▊` 30.17 |
| `yolov8x-seg` | 3.09 | 10.16 | 20.06 | `████▏` 33.30 |
| `yolo11x-seg` | 3.01 | 10.10 | 20.48 | `████▎` 33.58 |
| `yolo26x-seg` | 3.19 | 10.61 | 21.46 | `████▍` 35.25 |
| `yolo26x-depth` | 3.14 | 11.14 | 23.05 | `████▋` 37.34 |
| `yolov8l-obb` | 3.76 | 13.69 | 28.45 | `█████▊` 45.90 |
| `yolo26x-sem` | 4.42 | 17.31 | 36.53 | `███████▎` 58.26 |
| `yolov8x-obb` | 5.79 | 21.45 | 43.35 | `████████▉` 70.59 |

</details>

<details>
<summary><strong>How the time estimates were calculated and how to adjust them</strong></summary>

The [five-model][fivedata] and [BoquilaHub][hubdata] measurements used Steelix `5e9a057`. [Ultralytics][udata] used `825631b`. Both runtimes are included in these saved measurements. They inform the time budget only.

| Study | Local batch 1 | Local complete run | Time calculation |
| --- | ---: | ---: | --- |
| 5 models | 6.17 min | 31.76 min | Sum recorded loop durations for timing, memory and allocation passes. Add 47.69 seconds per case for other work. The first 12 cases spanned 1,550.54 seconds and included 978.29 seconds of loops. |
| 36 BoquilaHub models | 12.24 min | 136.32 min | Sum trial load times and 7/5 of timed loops for two warm-ups and five timed calls. Multiply by 1.5 for process startup and output validation. |
| 110 Ultralytics models | 69.01 min | 550.39 min | Assign each gap between 14,520 saved timestamps to the model and batch that finished. Add 9.02 minutes in either scenario for application checks, using the local run log. |
| All three studies | 87.41 min | 718.48 min | Sum the estimates before rounding. |

The individual model times approximate each model’s share. Round totals only after summing unrounded times. Fixed overhead, cache state and the missing interval before the first timestamp can affect individual estimates. The tables use a **2.5× planning factor** for slower CPUs, GPUs and drivers. This is an assumption. For a better estimate, time the same paired cases on the new machine and divide by their local run time. Substitute that ratio for 2.5.

Prepare the build and model exports once before renting. The launcher would download the selected graphs and generate the same inputs locally. The estimate assumes **5 minutes of fixed work** per machine, including cached runs. Allow one minute to start and unpack, two for preflight, one for file checks beyond the transfer and one to package results. These are targets. Compiling, exporting models, obtaining access or installing drivers on the rented PC falls outside this estimate.

**How much to download.** Count unique graph files by hash. Use decimal GB and add 0.5 GB per machine as an unmeasured allowance for the launcher, tools, images and metadata. Round the total up to 0.1 GB. Local file sizes give the following estimates.

- **110 models, batch 1.** The [timing inputs](../tools/ultralytics/cases.py) use 92 fixed exports (8.973 GB) and 18 helper graphs (0.446 GB). The [application checks](../tools/ultralytics/verify_app.py) reuse RT-DETR L and X and add 90 [released graphs](../tools/ultralytics/models.sha256) totaling 8.575 GB. That gives 200 distinct graphs, 17.994 GB before tools and **18.5 GB** with the allowance. Batches 4 and 8 add about 8.973 GB each. Preserve the separate app checks even when only timing batch 1.
- **36 models.** The [study manifest](../tools/study.json) contains 8.071 GB of standalone graphs shared across batches.
- **5 models.** Three graphs shared with BoquilaHub total 0.720 GB. EmbeddingGemma files add 1.255 GB. YOLO26n-seg adds about 0.011 GB per batch. Combined studies reuse identical files and pay the tool allowance once. The combined estimates include up to 0.1 GB extra rounding margin.

```text
Transfer minutes   = uncached GB × 8,000 / sustained Mbps / 60
New host minutes   = 5 + transfer minutes + local benchmark minutes × 2.5
Local control      = 5 + local benchmark minutes, with a verified warm file cache
Reserved hours     = round_up(new host minutes / 60)
Serial reservation = 60 × reserved hours × new machines + round_up(local control)
```

**Worked example for 110 models at batch 1.** At 250 Mbps, 18.5 × 8,000 / 250 / 60 = 9.87 minutes. Add 5 minutes for fixed work and 69.00586 × 2.5 ≈ 172.51 minutes for both runtimes and app checks. Total 187.38 minutes, about 3 h 07 min. Four Windows rentals plus a borrowed Intel PC and the cached local control would take about 16 h 51 min of actual running time, or 21 h 15 min reserved.

| Effective download rate | Setup and export, lower is better | Total per new PC |
| --- | --- | ---: |
| 50 Mbps | `██████████████████` 54.3 min | 3 h 47 min |
| 100 Mbps | `█████████▉` 29.7 min | 3 h 22 min |
| 250 Mbps | `█████` 14.9 min | 3 h 07 min |
| Verified local cache | `█▋` 5.0 min | 2 h 58 min |

One block is about three minutes. A warm file cache saves transfer time. It does not replace the first-use shader-cache checks. At 250 Mbps, a machine taking 4× the local benchmark time would need about 4 h 51 min instead of 3 h 07 min. Use the launcher’s measured transfer rate and completed pair times to update the estimate.

</details>

## How to decide whether the gains transfer

1. **Freeze the build and inputs.** Pick one Steelix commit. Use the same release binaries within each operating system. Verify that both runtimes open the same standalone ONNX graph and inputs by hash. Record CPU, GPU, drivers, OS and binary hashes. Use eight CPU inference threads.
2. **Verify real GPU execution.** Check the adapter and graphics API for both runtimes on one small model. Reject software rendering and record any work sent to the CPU. Close other GPU workloads. Compare outputs with ONNX Runtime CPU and keep raw differences visible.
3. **Run paired trials.** On Windows, rotate the three graphics paths across three fresh trials for the five models. Use 10 warm-ups and 100 timed calls per trial. BoquilaHub uses five paired trials. The two larger studies compare both CPU runtimes and both Vulkan paths. Ultralytics uses NVIDIA controls for an empty shader cache. Verify fresh cache writes on AMD and Intel or mark that first-use measurement missing.
4. **Score Vulkan separately.** Divide median Steelix WGPU (Vulkan) throughput by median ONNX Runtime WebGPU (Vulkan) throughput on the same machine. Above 1× favors Steelix. Compare that ratio with the RTX 5080 ratio for the same model, batch and OS. For the five-model Windows study, also score Direct3D 12 separately and report gain against the faster ONNX Runtime median.
5. **Repeat losses in alternating order.** A repeatable drop relative to the RTX 5080 identifies work to investigate. Different host CPUs and drivers can also explain it. Keep losses, ties, missing counters and batch scaling visible. Check any tuning on a held-back GPU and independent inputs.

For the five-model comparison, report throughput, load time, first result including loading, warm median and 95th and 99th percentile latency. Measure RAM, GPU memory and allocations in separate passes. Verify Windows heap counters before reporting them.

<details>
<summary><strong>Current manual workflow and limits of the batch 1 option</strong></summary>

Until the launcher exists, keep the previous manual setup allowances of 40 minutes for 5 models or 90 minutes for larger studies when budgeting. Use a separate checkout per machine because the final comparison writes to `docs/`. Prepare the [five-model inputs](performance-comparison.md#reproduce) and [Dawn graphics library][instructions] before renting. Install the [Azure AMD driver][drivers] where applicable.

```sh
python tools/benchmark_performance.py --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll --windows-control
python tools/performance_gate.py
```

The [five-model runner][runner] runs batches 1, 4 and 8 together. Batch 1 alone requires changes to batch selection, input validation and reporting. The quick runner times only Steelix. The [BoquilaHub study command](../tools/benchmark_models.py) loops over all batch sizes. Its pair mode accepts a single batch with `pair cpu --batch 1` and `pair wgpu --batch 1`. Include the Vulkan library option for the GPU run. Check that the selected subset preserves all required validation. The [Ultralytics runner](../tools/ultralytics/benchmark.py) accepts `--batches 1`. Follow the [combined study procedure][instructions] for a full run.

</details>

[v710]: https://prices.azure.com/api/retail/prices?%24filter=armSkuName%20eq%20%27Standard_NV24ads_V710_v5%27%20and%20armRegionName%20eq%20%27eastus%27%20and%20productName%20eq%20%27Virtual%20Machines%20NVadsV710v5%20Series%20Windows%27%20and%20priceType%20eq%20%27Consumption%27%20and%20skuName%20eq%20%27NV24adsV710v5%20Spot%27
[v620]: https://prices.azure.com/api/retail/prices?%24filter=armSkuName%20eq%20%27Standard_NG32ads_V620_v1%27%20and%20armRegionName%20eq%20%27eastus2%27%20and%20productName%20eq%20%27Virtual%20Machines%20NGadsV620v1%20Series%20Windows%27%20and%20priceType%20eq%20%27Consumption%27%20and%20skuName%20eq%20%27NG32adsV620%20Spot%27
[sky]: https://skyrig.cloud/pricing
[spot]: https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms/
[skyterms]: https://pro.skyrig.cloud/pro/acceptable-use-policy
[radeon]: https://rentgpupower.com/amd
[fees]: https://rentgpupower.com/help
[credits]: https://pro.skyrig.cloud/help/articles/setting-up-your-cloud-pc
[fivedata]: https://github.com/boquila/steelix/blob/134dc4080416f47c1800ceb4fb834d7cb802390c/docs/performance-comparison.json
[hubdata]: https://github.com/boquila/steelix/blob/134dc4080416f47c1800ceb4fb834d7cb802390c/docs/hub-results.json
[udata]: https://github.com/boquila/steelix/blob/134dc4080416f47c1800ceb4fb834d7cb802390c/docs/ultralytics.json.gz
[instructions]: ../tools/ultralytics/README.md
[drivers]: https://learn.microsoft.com/en-us/azure/virtual-machines/windows/n-series-amd-driver-setup
[runner]: ../tools/benchmark_performance.py
[b580]: https://www.intel.com/content/www/us/en/products/sku/241598/intel-arc-b580-graphics/specifications.html
[a770]: https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html
[i140]: https://www.intel.com/content/www/us/en/products/sku/240957/intel-core-ultra-7-processor-258v-12m-cache-up-to-4-80-ghz/specifications.html
[intelprice]: https://www.trooper.ai/order?gpu_type=Arc+Pro+B70
[intelhw]: https://www.trooper.ai/gpus/arc-pro-b70
[intelpay]: https://www.trooper.ai/docs/blibs/payment
