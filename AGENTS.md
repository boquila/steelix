# Steelix

Use **Steelix** as the short name and **Steelix runtime** as the full name.

## Writing for a five-second read

- Apply this to all documentation, READMEs, PRs, reports, and user-facing summaries.
- Lead with the result or decision. A first-time reader should understand what matters in five seconds.
- Use a plot whenever a comparison can be plotted. Label values, units, backends and whether higher or lower is better. Use Markdown tables for nonnumeric lookups and instructions.
- Use plain language. Assume the reader has never worked with machine learning. Explain unfamiliar terms where they first appear.
- Compare numeric values with bars or another quantitative plot. Show the difference through length or position. Use text labels for the exact values. Reserve colored grids for categories such as wins and ties.
- Keep caveats that change the conclusion next to the result. Put methodology, long explanations and raw data in a linked deep dive or a collapsed section.
- Cut filler. Avoid repeating a plot as a table or restating its numbers in prose.

## Development workflow

- Keep every Cargo `target/` directory disposable. `cargo clean` must always be safe. Never store data, scripts, model files, benchmark inputs, reference answers, results or worktrees there. Reserve it for rebuildable Cargo output.
- Keep disk use small. Check free space and existing files before large builds or downloads. Reuse verified inputs and share a build cache across agents when possible. Avoid copying model weights or keeping a full build per experiment.
- Keep study data in `.steelix-local/data/` and temporary work in a separate task-specific folder. Clean up your own scratch files, build caches and temporary worktrees when finished. Preserve unique results and other people's work.
- **Every change to `main` must enter through a squash-merged pull request.** Never push directly to `main`, create a merge commit, or use rebase-and-merge. This also applies to docs, CI, and small fixes.
- Start work on a dedicated branch from the latest `main`. Keep unrelated work on separate branches.
- When the change is complete and tested, open a pull request targeting `main`.
- Use all available subagent slots for independent implementation, code review, chart checks and benchmark verification when the work can run in parallel. Run hardware benchmarks serially so they do not compete for resources.
- Prefer independent reviews by multiple subagents before merging. Have each reviewer examine the PR separately, then address any confirmed issues.
- Wait for all required CI checks on the latest PR commit to pass before merging. Report relevant local checks in the PR.
- Once the PR is ready, squash and merge it into `main`.

## Performance comparisons

- Prefer the standalone [steelix-bench](https://github.com/boquila/steelix/blob/steelix-bench/README.md) executable to study and compare selected models on one or more backends.
- Frame comparisons as case studies of switching ONNX runtimes. Keep model sources and dataset metadata in the study manifest. Both runtimes must open the same verified standalone ONNX graph. Keep application-specific packaging and model names out of the runtime.
- Select kernels by operator semantics, tensor layout, dimensions and hardware capabilities. Never dispatch by model identity, node names, graph fingerprints or benchmark inputs. Exercise optimizations with independent graphs and shapes.
- Combine plots that answer the same question. Preserve all measurements, exact values in the source files, and visible exceptions.
- Name each runtime's actual execution backend in tables, charts and summaries. For example, compare Steelix WGPU (Vulkan) with ONNX Runtime WebGPU. A GPU model alone does not identify the backend. Give each runtime and backend its own bar color and legend entry, including CPU. Include the underlying graphics API only when verified.
- Optimize against CPU and matched Vulkan. Only add `--windows-control` to the final README benchmark before a PR is ready. On Windows the README plot also shows the packaged ONNX Runtime WebGPU path. Both WebGPU paths use Dawn. Label Direct3D 12 and Vulkan separately. For a new model, rotate the three graphics paths across trials and use the same ONNX Runtime executable and inputs for both WebGPU paths. Keep both sets of results and score each separately.
- Keep intermediate tensors on the GPU for both WGPU and CUDA. Reuse device storage across runs. After input upload, run the graph without CPU operators or intermediate readbacks. Keep input preparation before upload and read final outputs and any validation status together.
- A bounded increase in RAM or GPU memory is acceptable for a repeatable speedup. Report the tradeoff and keep storage reusable. Keep disk use small.
- Protect existing behavior and performance on `main`. Compare both revisions on the same hardware, inputs, builds and batches. Check output accuracy, throughput, latency tails, load time, RAM, VRAM and allocations. Repeat potential slowdowns in alternating order. Fix confirmed regressions before merging.
- Build charts directly from recorded measurements. Never rerun ONNX Runtime CUDA or WebGPU on Vulkan for an existing model. When adding models, collect controls only for the new models. A Steelix build change, missing local binaries, a cleaned Cargo directory or a presentation change must leave these controls intact.
- Check the graph, inputs, host, driver and measurement settings before using a control. If they differ, report the mismatch and preserve the original measurements. Label runs made separately and keep the original dates, revisions, hashes and accuracy flags. Before repeating a long benchmark, ask an independent agent which measurements are still needed.
- For an extra backend in a published chart, reuse verified trials from unchanged binaries. Measure only the new configuration on the same host, models, inputs and timing protocol. Label separate runs and record their dates, revisions, settings and hashes. Check for competing workloads before and during timed runs.
- Use [`python tools/benchmark_performance.py MODEL`](tools/ultralytics/README.md#compare-selected-models) for selected README results or omit the names to redraw the full report. Use `python tools/iterate.py MODEL` for Steelix development runs. Prefer `--runner PATH` when the executable already exists.
- During development, use focused tests and `python tools/quick.py MODEL` for batch 1. Pass `--batches 1 4 8` to check multiple sizes in one build. Pick the affected `--study` and `--backend`. Reuse saved ONNX Runtime CPU answers and time only Steelix. Keep published comparisons on the standard release build. For presentation changes, [redraw the plots from the saved data](tools/ultralytics/README.md#redraw-without-inference).
- For inference, backend or memory changes, run the [final comparison](tools/ultralytics/README.md#match-the-graphics-api) and update `docs/performance-comparison.md`, the charts, CSV and raw JSON together. Report any missing hardware or counters.
- Show throughput, load time, first result and warm result up front. First result includes loading. Warm result is the median after warm-up. Keep the median, p95 and p99 latency plot visible without expanding a section. Include RAM, VRAM and allocations for each model and backend at batches 1, 4 and 8. Show throughput gains from batch 1 to both larger batches.
- Keep timing, memory sampling and allocation counting in separate benchmark passes. Keep profiling logic out of runtime hot paths. Verify the loaded collector and its controls before publishing Windows heap counts. Label Rust, AddressSanitizer and runtime memory pool activity separately. They overlap.
- Run `python tools/performance_gate.py` and report every loss, nonzero tie or missing comparison. Show zero allocation ties as ties. Keep relative batch scaling separate from absolute throughput. Never slow down batch 1 to improve a ratio.
- Keep raw detector differences visible. Only accept small score differences when all detections scoring at least 0.001 match on both backends and the independent ONNX Runtime CPU control confirms low-score instability.
