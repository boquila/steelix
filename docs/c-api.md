# Steelix for C and C++

Run ONNX models on CPU or WGPU with one shared library and a C header. Steelix has its own C interface. An application using ONNX Runtime needs to change its calls.

## Try the included model

Extract the `steelix-c` archive for your system from [GitHub Releases](https://github.com/boquila/steelix/releases). Run these commands from the extracted directory. The last line should be **`y [-9, -11, -13]`**.

| System | Build `examples/infer.c` | Run |
| --- | --- | --- |
| Windows x64, x64 Native Tools Command Prompt for VS | `cl /nologo /std:c11 /Iinclude examples\infer.c lib\steelix_c.lib /Fe:bin\infer.exe` | `bin\infer.exe examples\linear.onnx` |
| Linux x64 | `cc -std=c11 -Iinclude examples/infer.c -Llib -lsteelix_c -Wl,-rpath,'$ORIGIN/lib' -o infer` | `./infer examples/linear.onnx` |
| Apple silicon | `cc -std=c11 -Iinclude examples/infer.c -Llib -lsteelix_c -Wl,-rpath,@loader_path/lib -o infer` | `./infer examples/linear.onnx` |

## Use your own model

Include `steelix.h` from C or C++. The header lists every function and the lifetime of each pointer. Use trusted models. Keep the shared library loaded until the process exits because worker threads may outlive a session.

| Step | What to do |
| --- | --- |
| Check versions | Compare `steelix_abi_version()` with `STEELIX_ABI_VERSION` before using any structs. `steelix_version()` is the package version. |
| Load once | `steelix_open(path, NULL, &session)` uses CPU. Keep external files in their declared relative locations and unchanged until close. `steelix_open_memory(bytes, len, NULL, &session)` needs embedded weights. You can release the bytes after it returns. |
| Discover inputs | `steelix_info(session)` gives the device, counts, names, types and resolved shapes until close. Put inputs in that order. Each `len` counts **elements** across the whole batch. |
| Run repeatedly | `steelix_run(session, inputs, count, &outputs)` borrows your contiguous, row-major input arrays during the call. Read all `output_count` results in model order. Copy what you need before the next run attempt or close. |
| Handle errors | On a status other than `STEELIX_OK`, read `steelix_last_error()` on the same thread before another failure. After `STEELIX_PANIC`, close the handle. |
| Finish | `steelix_close(session)` releases the session. Use one caller at a time per session, including reads of its results. Never free borrowed pointers. |

### Choose a device, batch or input shape

Pass `&options` instead of `NULL` at open. This example loads four RGB images per call. Replace `images` and the dimensions with your model's input.

```c
const size_t dims[] = {4, 3, 224, 224};
const SteelixShape shape = {"images", dims, 4};
const SteelixOptions options = {STEELIX_WGPU, 4, &shape, 1};
```

Paths and input names are NUL-terminated UTF-8, including on Windows. The example converts the Windows command line to UTF-8. You can release options and shape arrays when open returns.

Zero-initialized options select CPU and the model's dimensions. A nonzero batch size sets the first dimension of every input. Include it in each supplied shape. Only supply shapes for inputs you need to specify.

| Data | Supported values |
| --- | --- |
| Input | `float` or `int64_t`, up to eight dimensions. Integer IDs and masks must be exactly representable as 32-bit floats. |
| Output | `float`, `uint8_t`, `int32_t`, `int64_t` or one byte per Boolean (0 or 1). Signed integer results must be strictly between −16,777,216 and 16,777,216. |

## Build from the repository

Run `cargo build --locked --release -p steelix-c` for CPU and WGPU. Add `--no-default-features` for CPU only. The header is `src/capi/include/steelix.h`. Libraries go in `target/release`. On Windows, link `steelix_c.dll.lib` and keep `steelix_c.dll` beside your executable. The downloadable kit calls the import library `steelix_c.lib`.

[Source and example](https://github.com/boquila/steelix/tree/main/src/capi) · [Supported ONNX operations](https://github.com/boquila/steelix/blob/main/docs/runtime.md#onnx-operators) · [AGPL-3.0-only](https://github.com/boquila/steelix/blob/main/LICENSE)
