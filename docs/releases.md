# Steelix downloads

Download [AGPL-3.0-only](../LICENSE) archives and source from [GitHub Releases](https://github.com/boquila/steelix/releases) or build using these guides.

| Platform | [CLI](cli.md) | [C and C++ SDK](c-api.md) |
| --- | --- | --- |
| Windows x64 | `steelix-windows-x86_64.zip` | `steelix-c-windows-x86_64.zip` |
| Linux x64 | `steelix-linux-x86_64.tar.gz` | `steelix-c-linux-x86_64.tar.gz` |
| Apple silicon | `steelix-macos-arm64.tar.gz` | `steelix-c-macos-arm64.tar.gz` |

The CLI runs without Rust or a GPU. The CPU/WGPU SDK includes a header, library, instructions, C example and model. Linux uses static musl (CLI) and Ubuntu 24.04 glibc (SDK).

## Check your download

Before extracting, compare your archive’s hash with its `.sha256` file. Substitute the filename for `FILE`.

| System | Command |
| --- | --- |
| Windows PowerShell | `Get-FileHash FILE` |
| Linux | `sha256sum FILE` |
| macOS | `shasum -a 256 FILE` |

## For maintainers

PRs test affected archives. Run [Release downloads](https://github.com/boquila/steelix/actions/workflows/release.yml) manually for all six artifacts. CI tests packaged CLI commands and the C example (version, ABI, CPU results). Full runs verify filenames and checksums.

- Publish a GitHub release from `main` tagged with `workspace.package.version` in `Cargo.toml`, optionally prefixed `v`. Only published releases trigger uploads.
- Recover missing files from the same run. Preserve existing assets.
- `cargo package --locked -p steelix` checks the source package locally. Publishing to crates.io is separate.
