# Steelix for C and C++

Include `steelix.h`. Replace ONNX Runtime calls with the Steelix API.

## Try the included model

Extract your [`steelix-c` download](https://github.com/boquila/steelix/releases). Run from its root. Expect **`y [-9, -11, -13]`**.

| System | Build `examples/infer.c` | Run |
| --- | --- | --- |
| Windows x64, x64 Native Tools Command Prompt for VS | `cl /nologo /std:c11 /Iinclude examples\infer.c lib\steelix_c.lib /Fe:bin\infer.exe` | `bin\infer.exe examples\linear.onnx` |
| Linux x64 | `cc -std=c11 -Iinclude examples/infer.c -Llib -lsteelix_c -Wl,-rpath,'$ORIGIN/lib' -o infer` | `./infer examples/linear.onnx` |
| Apple silicon | `cc -std=c11 -Iinclude examples/infer.c -Llib -lsteelix_c -Wl,-rpath,@loader_path/lib -o infer` | `./infer examples/linear.onnx` |

## Use your own model

**Use only trusted models.** Keep the library loaded until process exit. Allow one caller per session, including reads. Never free borrowed pointers. See `include/steelix.h` for alignment and lifetimes.

| Step | API |
| --- | --- |
| Before using structs | Check `steelix_abi_version()` against `STEELIX_ABI_VERSION`. `steelix_version()` reports the package version. |
| File | `steelix_open(path, NULL, &session)`. Keep external weights unchanged at their relative paths until close. |
| Embedded weights | `steelix_open_memory(bytes, len, NULL, &session)`. Bytes need only survive this call. |
| Metadata | `steelix_info(session)` lists device, counts, names, types and shapes until close. |
| Run | `steelix_run(session, inputs, count, &outputs)` borrows contiguous row-major arrays. Follow model order for inputs and all `output_count` outputs. Copy results before the next run attempt or close. |
| Failure | If status differs from `STEELIX_OK`, read `steelix_last_error()` on the same thread before another failure. After `STEELIX_PANIC`, only close. |
| Finish | `steelix_close(session)` once per successful open |

### Choose a device, batch or input shape

`NULL` or zeroed options use CPU and declared dimensions. Override with `&options`.

```c
const size_t dims[] = {4, 3, 224, 224};
const SteelixShape shape = {"images", dims, 4};
const SteelixOptions options = {STEELIX_WGPU, 4, &shape, 1};
```

Paths and names require NUL-terminated UTF-8, including on Windows. Options and shapes need only survive open. A nonzero batch sets every input’s leading dimension. Include it in each supplied shape. `len` counts elements across the batch.

- Inputs accept `float`, `int32_t`, `int64_t` and Boolean bytes (0 or 1), up to eight dimensions. Fixed-shape integer inputs must fit exactly in FP32.
- Outputs use `float`, `uint8_t`, `int32_t`, `int64_t` or one byte per Boolean (0 or 1). Fixed-shape signed integer outputs must lie strictly between −2²⁴ and 2²⁴.
- For [data-dependent shapes](https://github.com/boquila/steelix/blob/main/docs/runtime.md#data-dependent-shapes), leave `batch_size` zero. Read actual output lengths from `outputs`. Metadata dimensions can remain zero.

## Build from the repository

`cargo build --locked --release -p steelix-c` builds into `target/release`. Add `--no-default-features` for CPU only. Include `src/capi/include/steelix.h`. Windows builds link `steelix_c.dll.lib` (`steelix_c.lib` in downloads). Keep `steelix_c.dll` beside the executable.

[Source and example](https://github.com/boquila/steelix/tree/main/src/capi) · [Supported ONNX operations](https://github.com/boquila/steelix/blob/main/docs/runtime.md#onnx-operators) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
