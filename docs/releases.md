# Steelix downloads

[GitHub Releases](https://github.com/boquila/steelix/releases) offers two downloads per platform. Before the first release, build the [CLI](cli.md) or [C library](c-api.md) from source.

| Computer | [Inspect ONNX files in a terminal](cli.md) | [Run models from C or C++](c-api.md) |
| --- | --- | --- |
| Windows x64 | `steelix-windows-x86_64.zip` | `steelix-c-windows-x86_64.zip` |
| Linux x64 | `steelix-linux-x86_64.tar.gz` | `steelix-c-linux-x86_64.tar.gz` |
| Mac with Apple silicon | `steelix-macos-arm64.tar.gz` | `steelix-c-macos-arm64.tar.gz` |

The CLI runs without Rust or a GPU. The C development kit (SDK) includes the header, shared library, build instructions, C example and sample model. It supports CPU and WGPU. On Linux the CLI uses static musl and the SDK uses glibc from Ubuntu 24.04.

## Check your download

Compare the result with the matching `.sha256` file before extracting. Replace `FILE` with the archive name.

| System | Checksum command |
| --- | --- |
| Windows PowerShell | `Get-FileHash FILE` |
| Linux | `sha256sum FILE` |
| macOS | `shasum -a 256 FILE` |

Each archive includes the [AGPL-3.0-only license](../LICENSE). The same release provides source code.

## For maintainers

| Goal | Action |
| --- | --- |
| Test a change | PRs build the affected downloads. Run [Release downloads](https://github.com/boquila/steelix/actions/workflows/release.yml) manually for all six. Get the files from the workflow run. |
| Publish downloads | Publish a GitHub release from `main` with a tag matching `workspace.package.version` in `Cargo.toml`, with or without a leading `v`. |
| Recover an interrupted upload | Upload only the missing files from the same workflow run. The workflow preserves existing assets. |
| Check the Rust package locally | `cargo package --locked -p steelix` builds the packaged source. Publishing to crates.io is separate. |

Each runner extracts its archives, tests all four CLI commands and compiles the packaged C example. The example verifies the library version, binary interface and CPU inference results. When building all six downloads, CI checks every filename and SHA-256 checksum together. Only a published release can upload files.
