# Development workflow

- Start each substantial feature, experiment, or refactor on a dedicated branch from the latest `main`. Keep unrelated work on separate branches.
- When the change is complete and tested, open a pull request targeting `main`.
- Prefer independent reviews by multiple subagents before merging. Have each reviewer examine the PR separately, then address any confirmed issues.
- Wait for all required CI checks to pass before merging. While CI is unconfigured, run the relevant checks locally and report the results in the PR.
- Once the PR is ready, squash and merge it into `main`.

## Performance comparisons

- For inference, backend or memory changes, rerun `python tools/benchmark_performance.py` and update `docs/performance-comparison.md`, the charts, CSV and raw JSON together. Report any missing hardware or counters.
- Keep timing, memory sampling and allocation counting in separate benchmark passes. Keep profiling logic out of runtime hot paths.
