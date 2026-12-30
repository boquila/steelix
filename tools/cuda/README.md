# Steelix CUDA kernels

**Use `cargo build --features cuda` for inference.** Steelix ships PTX, the instructions the NVIDIA driver compiles for your GPU. Only kernel authors need `cargo-oxide`.

| Bundled instructions | GPU support | Device crate build |
| --- | --- | --- |
| [General kernels](../../src/cuda/kernels.ptx) | Compute capability 7.5 or later | `sm_75`, default features |
| [Data-dependent kernels](../../src/cuda/dynamic.ptx) | Compute capability 7.5 or later | `sm_75`, `--features dynamic` |
| [Tensor Core kernels](../../src/cuda/tensor.ptx) | Compute capability 8.0 or later | `sm_80`, `--features tensor` |

The [checked matrix kernels](src/panels/checked.rs) can shorten the three-part input split for large products. They encode each 64-column weight block exactly once during upload. A replay checks the current input on the GPU. It uses two FP16 terms only when conversion is lossless for the weights, the estimated input error is small and the partial sums leave room for rounding. A rejected block uses the original three BF16 terms. The estimate is local to the product. It does not bound the final model output.

## Rebuild after editing the Rust kernels

The [device crate](Cargo.toml) pins [NVIDIA CUDA Rust](https://github.com/NVIDIA/cuda-rust/tree/bf327fe521ac842f74e8539505a279bd4593f1cb/cuda-oxide). Follow its [Linux](https://github.com/NVIDIA/cuda-rust/blob/bf327fe521ac842f74e8539505a279bd4593f1cb/cuda-oxide/cuda-oxide-book/getting-started/installation.md) or [Windows](https://github.com/NVIDIA/cuda-rust/blob/bf327fe521ac842f74e8539505a279bd4593f1cb/cuda-oxide/cuda-oxide-book/getting-started/windows.md) compiler setup. Install the matching tools and run these commands from the Steelix repository root.

```sh
rustup toolchain install 1.99.1 --profile minimal --component rust-src,rustc-dev,llvm-tools
cargo +1.99.1 install --locked --git https://github.com/NVIDIA/cuda-rust.git --rev bf327fe521ac842f74e8539505a279bd4593f1cb cargo-oxide
python tools/cuda/regenerate.py
python tools/cuda/regenerate.py --check
```

On Windows, start in x64 Developer PowerShell for Visual Studio. Set `LIBCLANG_PATH` and `VCPKG_ROOT` before installing and rebuilding. With an existing x64 libffi installation, set `LIBFFI_LIB_DIR` to the directory containing `ffi.lib` and `LIBFFI_BIN_DIR` to the matching DLL directory.

The first run builds the compiler backend. All builds share this crate's lockfile and Cargo cache. `--check` rebuilds every bundle and compares the text without replacing any files. Commit the generated PTX with its sources. Keep kernel argument order, types and launch dimensions in sync with the [Rust scheduler](../../src/cuda/schedule.rs).

CI runs `python tools/cuda/regenerate.py --verify-sources` without installing the compiler. It checks the target GPU architecture and separate SHA-256 checksums for the device sources and generated PTX. Both checks tolerate Windows and Linux line endings. Run `--check` locally to confirm that the compiler reproduces the bundled instructions.

When finished, run `cargo clean --manifest-path tools/cuda/Cargo.toml --target-dir tools/cuda/target` from the repository root to remove only the default device build cache. Leave shared caches in place. After the compiler exits, you can discard the ignored `.oxide-artifacts/`, `.steelix_kernels.oxide-pipeline.lock` and `steelix_kernels.{ll,opt.ll,ptx}` under `tools/cuda/`. Keep all tracked bundles in `src/cuda/`.

## Test

Run the host checks on Linux or Windows without a GPU.

```sh
cargo test --locked --no-default-features --features cuda
```

On a supported NVIDIA GPU, run the hardware tests one at a time.

```sh
cargo test --locked --no-default-features --features cuda -- --ignored --test-threads=1
```
