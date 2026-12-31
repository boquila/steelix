#!/usr/bin/env bash
# The checkout is disposable. Keep each runtime in a separate source directory.
set -euo pipefail
export RUSTUP_TOOLCHAIN=1.100.0
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --no-self-update
export CARGO_TARGET_DIR="$PWD/target/mac"
work="$PWD/.steelix-local/mac"
mkdir -p "$CARGO_TARGET_DIR" "$work"
# The historical CPU experiment instruments releases with an older Rust API.
harness=99e1482890af282fd436dea541fae4ebb98f6e16
git fetch -q --depth=1 "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY.git" "$harness"
git archive -o "$work/harness.tar" "$harness" tools/benchmark
rpath='@loader_path'
if [[ $(uname) == Linux ]]; then rpath='$ORIGIN'; fi
sides=(baseline)
if jq -e .previous tools/mac/run.json >/dev/null; then sides+=(previous); fi
for side in "${sides[@]}" candidate; do
  rev=$(jq -er ".$side" tools/mac/run.json)
  [[ $rev =~ ^[0-9a-f]{40}$ ]]
  git fetch -q --depth=1 "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY.git" "$rev"
  dir="$work/$side"
  mkdir -p "$dir/tools"
  # BSD tar may close a pipe before Git finishes writing the archive padding.
  git archive -o "$work/runtime.tar" "$rev" src Cargo.toml Cargo.lock README.md
  tar -xf "$work/runtime.tar" -C "$dir"
  node tools/mac/instrument.mjs "$dir" "$rev"
  tar -xf "$work/harness.tar" -C "$dir"
  opts=(--manifest-path "$dir/tools/benchmark/Cargo.toml" --locked --release --no-default-features)
  if [[ $side = baseline ]]; then
    cargo rustc "${opts[@]}" --features ort --bin ort-bench -- -C "link-arg=-Wl,-rpath,$rpath"
    if jq -e .full tools/mac/run.json >/dev/null; then
      cp "$CARGO_TARGET_DIR/release/ort-bench" "$CARGO_TARGET_DIR/release/ort-timing"
      cargo rustc "${opts[@]}" --features ort,allocations --bin ort-bench -- -C "link-arg=-Wl,-rpath,$rpath"
      cp "$CARGO_TARGET_DIR/release/ort-bench" "$CARGO_TARGET_DIR/release/ort-bench-alloc"
      cp "$CARGO_TARGET_DIR/release/ort-timing" "$CARGO_TARGET_DIR/release/ort-bench"
    fi
  fi
  cargo build "${opts[@]}" --bin steelix-bench
  cp "$CARGO_TARGET_DIR/release/steelix-bench" "$CARGO_TARGET_DIR/release/$side"
  if jq -e .full tools/mac/run.json >/dev/null; then
    cargo build "${opts[@]}" --features allocations --bin steelix-bench
    cp "$CARGO_TARGET_DIR/release/steelix-bench" "$CARGO_TARGET_DIR/release/$side-alloc"
  fi
done
if [[ $(jq -r .cpu_isa tools/mac/run.json) == avx2 ]]; then export STEELIX_BENCH_CPU_ISA=avx2; fi
cargo test --locked --manifest-path "$dir/Cargo.toml" --release --no-default-features --lib
