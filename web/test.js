backend => {
    function check(condition, message) {
        if (!condition) throw new Error(message);
    }

    async function rejects(action, pattern) {
        try {
            await action();
        } catch (error) {
            check(pattern.test(error.message), String(error));
            return;
        }
        throw new Error("expected an error matching " + pattern);
    }

    async function test() {
        let dispatches = 0;
        let invalidDispatch = false;
        if (backend === "webgpu") {
            check(navigator.gpu, "browser WebGPU is unavailable");
            const pass = GPUComputePassEncoder.prototype;
            const dispatch = pass.dispatchWorkgroups;
            pass.dispatchWorkgroups = function (...args) {
                if (invalidDispatch) args[0] = 1000000;
                dispatches++;
                return dispatch.apply(this, args);
            };
        } else {
            Object.defineProperty(navigator, "gpu", {value: undefined});
        }

        const {default: init, Session} = await import("./steelix_web.js");
        await init();
        const load = async name => new Uint8Array(await (await fetch(name)).arrayBuffer());
        const model = await load("linear.onnx");
        const session = await Session[backend](model);
        try {
            console.log("Steelix", session.device);
            if (backend === "cpu") {
                check(!Session.webgpu && session.device === "CPU", "expected CPU-only package");
            } else {
                check(session.device.includes("BrowserWebGpu"), session.device);
            }
            check(session.inputShape.join() === "1,2", "wrong input shape");
            check(session.outputNames.join() === "y", "wrong output name");
            check(session.outputShape(0).join() === "1,3", "wrong output shape");
            for (const index of [-1, 1, NaN, Infinity, 0.5, 2 ** 32]) {
                await rejects(() => session.outputShape(index), /invalid output index/);
            }
            const [first] = await session.infer(new Float32Array([2, -3]));
            await rejects(() => session.infer(new Float32Array([2])), /shape/);
            if (backend === "webgpu") {
                check(dispatches > 0, "missing WebGPU compute dispatch");
                // A failed submission must reject instead of returning stale values.
                invalidDispatch = true;
                await rejects(() => session.infer([1, 2]), /WebGPU validation/);
                invalidDispatch = false;
                dispatches = 0;
            }
            const [second] = await session.infer(new Float32Array([1, 2]));
            check(first instanceof Float32Array && first.join() === "-9,-11,-13", String(first));
            check(second.join() === "10,12,14", String(second));
            if (backend === "webgpu") check(dispatches > 0, "missing WebGPU compute dispatches");
        } finally {
            session.free();
        }
        // Relu then ReduceMean. The graph exports the scalar first so the
        // next result starts four bytes into the shared readback buffer.
        const pair = await Session[backend](await load("two_outputs.onnx"));
        try {
            const [average, positive] = await pair.infer(new Float32Array([-2, 1, 0, 4, 5]));
            check(pair.outputNames.join() === "average,positive", "wrong output order");
            check(average.join() === "2", String(average));
            check(positive.join() === "0,1,0,4,5", String(positive));
        } finally {
            pair.free();
        }
        const identity = await Session[backend](await load("identity.onnx"));
        try {
            const [out] = await identity.infer(new Float32Array([-3.5]));
            check(out[0] === -3.5, "identity readback failed");
        } finally {
            identity.free();
        }
        if (backend === "webgpu") {
            Object.defineProperty(navigator, "gpu", {value: undefined});
            await rejects(() => Session.webgpu(model), /adapter/);
            const cpu = Session.cpu(model);
            try {
                const [out] = await cpu.infer([2, -3]);
                check(out.join() === "-9,-11,-13", "CPU in combined package requires WebGPU");
            } finally {
                cpu.free();
            }
        }
    }

    test().then(() => window.result = "passed", error => window.result = String(error) + "\n" + error.stack);
}
