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

- **Every change to `main` must enter through a squash-merged pull request.** Never push directly to `main`, create a merge commit, or use rebase-and-merge. This also applies to docs, CI, and small fixes.
- Start work on a dedicated branch from the latest `main`. Keep unrelated work on separate branches.
- When the change is complete and tested, open a pull request targeting `main`.
- Prefer independent reviews by multiple subagents before merging. Have each reviewer examine the PR separately, then address any confirmed issues.
- Wait for all required CI checks on the latest PR commit to pass before merging. Report relevant local checks in the PR.
- For [PR #2](https://github.com/boquila/steelix/pull/2), keep the PR in draft until Steelix beats ONNX Runtime on every metric. Run `python tools/performance_gate.py`. Any loss, tie or unresolved comparison blocks the merge.
- Once the PR is ready, squash and merge it into `main`.

## Performance comparisons

- Name each runtime's actual execution backend in tables, charts and summaries. For example, compare Steelix WGPU (Vulkan) with ONNX Runtime WebGPU. A GPU model alone does not identify the backend. Include the underlying graphics API only when verified.
- For inference, backend or memory changes, rerun `python tools/benchmark_performance.py` and update `docs/performance-comparison.md`, the charts, CSV and raw JSON together. Report any missing hardware or counters.
- Show throughput, model load time and time to first result up front. Include median, p95 and p99 latency, RAM, VRAM and allocations for each model, backend and batch size.
- Keep timing, memory sampling and allocation counting in separate benchmark passes. Keep profiling logic out of runtime hot paths.
