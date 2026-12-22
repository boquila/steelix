# Steelix CLI downloads

Get the [Steelix CLI](cli.md) from [GitHub Releases](https://github.com/boquila/steelix/releases). It inspects ONNX files without Rust or a GPU.

| Computer | Download | Check the download |
| --- | --- | --- |
| Windows x64 | `steelix-windows-x86_64.zip` | `Get-FileHash steelix-windows-x86_64.zip` |
| Linux x64 | `steelix-linux-x86_64.tar.gz` | `sha256sum steelix-linux-x86_64.tar.gz` |
| Mac with Apple silicon | `steelix-macos-arm64.tar.gz` | `shasum -a 256 steelix-macos-arm64.tar.gz` |

Compare the result with the matching `.sha256` file. Extract the archive and run `./steelix summary model.onnx` from that folder. Each archive includes the [AGPL-3.0-only license](../LICENSE). The same release provides the source code.

## For maintainers

| Goal | Action |
| --- | --- |
| Test all three downloads | Run [CLI release](https://github.com/boquila/steelix/actions/workflows/release.yml) manually or open a PR changing the CLI or packaging. Download the tested archives from the workflow run. |
| Publish downloads | Publish a GitHub release from `main` with a tag matching the version in `Cargo.toml`, with or without a leading `v`. All three archives must pass before any upload to the release. |

Each build extracts its archive, checks the license and version, and inspects a sample ONNX file. Publishing the Rust library to crates.io is a separate step.
