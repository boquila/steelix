# Run Steelix in a browser

Use `Session.cpu` for single-threaded WebAssembly or `await Session.webgpu` for browser WebGPU. Both take a standalone ONNX file with embedded weights, one fixed-size input and one or more outputs. All values must be 32-bit floating-point numbers (FP32).

## Build from the repository root

Install Rust and the matching JavaScript binding generator once.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
```

Build both backends in one package.

```sh
cargo build --locked --release -p steelix-web --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir target/webgpu target/wasm32-unknown-unknown/release/steelix_web.wasm
```

For the smaller CPU-only package, add `--no-default-features` to the build and change the output directory to `target/cpu`. The desktop build does not use either package.

## Run the example

Serve the generated files and [linear.onnx](../tests/fixtures/linear.onnx) together over HTTPS or localhost. Serve the Wasm file as `application/wasm`. In a JavaScript module in the same directory, run the following code.

```js
import init, { Session } from "./steelix_web.js";

await init();
const response = await fetch("./linear.onnx");
if (!response.ok) throw new Error(response.statusText);
const model = new Uint8Array(await response.arrayBuffer());
const session = await Session.webgpu(model); // Or Session.cpu(model)
try {
    console.log(session.device, session.inputShape);
    const outputs = await session.infer(new Float32Array([2, -3]));
    console.log(session.outputNames[0], session.outputShape(0), outputs[0]);
    // y [1, 3] [-9, -11, -13]
} finally {
    session.free();
}
```

Pass a flat, row-major input. Await each call before using the session again. Results are independent `Float32Array` copies in graph order. WebGPU rejects the request if no adapter is available. The CPU runs on the calling thread, so use a Web Worker for expensive models.

## Reproduce the browser checks

Build each package as above before testing it. Use a Python environment with Playwright installed.

```sh
python -m pip install playwright==1.59.0
python -m playwright install chromium --only-shell
python web/test.py cpu
python web/test.py webgpu
```

CI runs Chromium on Linux. SwiftShader executes WebGPU in software, so the checks cover browser correctness without measuring physical GPU performance. On Windows the tests launch installed Microsoft Edge. They check repeated inference, invalid input, multiple outputs, a direct copy and the absence of a GPU. The WebGPU test also observes compute dispatches.
