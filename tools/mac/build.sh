#!/usr/bin/env bash
# The checkout is disposable. Keep each runtime in a separate source directory.
set -euo pipefail
export RUSTUP_TOOLCHAIN=1.100.0
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --no-self-update
export CARGO_TARGET_DIR="$PWD/target/mac"
mkdir -p "$CARGO_TARGET_DIR"
rpath='@loader_path'
if [[ $(uname) == Linux ]]; then rpath='$ORIGIN'; fi
sides=(baseline)
if jq -e .previous tools/mac/run.json >/dev/null; then sides+=(previous); fi
for side in "${sides[@]}" candidate; do
  rev=$(jq -er ".$side" tools/mac/run.json)
  [[ $rev =~ ^[0-9a-f]{40}$ ]]
  git fetch -q --depth=1 "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY.git" "$rev"
  dir="$CARGO_TARGET_DIR/$side"
  mkdir -p "$dir/tools"
  # BSD tar may close a pipe before Git finishes writing the archive padding.
  git archive -o "$CARGO_TARGET_DIR/runtime.tar" "$rev" src Cargo.toml Cargo.lock README.md
  tar -xf "$CARGO_TARGET_DIR/runtime.tar" -C "$dir"
  node tools/mac/instrument.mjs "$dir" "$rev"
  cp -R tools/benchmark "$dir/tools/"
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
  # Apply a runtime revision's optional Linux layout at the final link only.
  link=()
  layout="$dir/src/cpu/linux-x86_64.ld"
  if [[ $(uname) == Linux && -f $layout ]]; then
    link=(-C "link-arg=-Wl,-T,$layout")
  fi
  cargo rustc "${opts[@]}" --bin steelix-bench -- "${link[@]}"
  cp "$CARGO_TARGET_DIR/release/steelix-bench" "$CARGO_TARGET_DIR/release/$side"
  if (( ${#link[@]} )); then
    size -A "$CARGO_TARGET_DIR/release/$side" | grep '^\.steelix\.'
  fi
  if jq -e .full tools/mac/run.json >/dev/null; then
    cargo rustc "${opts[@]}" --features allocations --bin steelix-bench -- "${link[@]}"
    cp "$CARGO_TARGET_DIR/release/steelix-bench" "$CARGO_TARGET_DIR/release/$side-alloc"
  fi
done
if [[ $(jq -r .cpu_isa tools/mac/run.json) == avx2 ]]; then export STEELIX_BENCH_CPU_ISA=avx2; fi
cargo test --locked --manifest-path "$dir/Cargo.toml" --release --no-default-features --lib
