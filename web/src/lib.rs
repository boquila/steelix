//! JavaScript bindings built only for the browser.
#![cfg(target_family = "wasm")]

use js_sys::Float32Array;
use steelix::value::{ElementType, Outlet};
use wasm_bindgen::prelude::*;

enum Backend {
    Cpu(steelix::Session),
    #[cfg(feature = "webgpu")]
    WebGpu(steelix::gpu::WebGpuSession),
}

#[wasm_bindgen]
pub struct Session(Backend);

fn error(e: steelix::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

#[wasm_bindgen]
impl Session {
    /// Load standalone ONNX bytes on the current WebAssembly thread.
    pub fn cpu(model: &[u8]) -> Result<Session, JsError> {
        let session = steelix::Session::from_memory(model).map_err(error)?;
        if session.inputs().len() != 1
            || session.inputs()[0].element_type() != ElementType::Float32
            || session
                .outputs()
                .iter()
                .any(|o| o.element_type() != ElementType::Float32)
        {
            return Err(JsError::new("expected one FP32 input and FP32 outputs"));
        }
        Ok(Self(Backend::Cpu(session)))
    }

    /// Require browser WebGPU. Never fall back to CPU.
    #[cfg(feature = "webgpu")]
    pub async fn webgpu(model: Vec<u8>) -> Result<Session, JsError> {
        let session = steelix::gpu::WebGpuSession::from_memory(&model)
            .await
            .map_err(error)?;
        Ok(Self(Backend::WebGpu(session)))
    }

    #[wasm_bindgen(getter)]
    pub fn device(&self) -> String {
        match &self.0 {
            Backend::Cpu(s) => s.device_name(),
            #[cfg(feature = "webgpu")]
            Backend::WebGpu(s) => s.device_name(),
        }
        .to_owned()
    }

    #[wasm_bindgen(getter, js_name = inputShape)]
    pub fn input_shape(&self) -> Vec<usize> {
        match &self.0 {
            Backend::Cpu(s) => &s.inputs()[0],
            #[cfg(feature = "webgpu")]
            Backend::WebGpu(s) => s.input(),
        }
        .shape()
        .to_vec()
    }

    #[wasm_bindgen(getter, js_name = outputNames)]
    pub fn output_names(&self) -> Vec<String> {
        self.outputs().iter().map(|o| o.name().to_owned()).collect()
    }

    #[wasm_bindgen(js_name = outputShape)]
    pub fn output_shape(&self, index: f64) -> Result<Vec<usize>, JsError> {
        // A JS number passed directly as usize would wrap or truncate first.
        let outputs = self.outputs();
        if !index.is_finite()
            || index < 0.0
            || index.fract() != 0.0
            || index >= outputs.len() as f64
        {
            return Err(JsError::new("invalid output index"));
        }
        Ok(outputs[index as usize].shape().to_vec())
    }

    /// Return independent copies of every output in ONNX graph order.
    pub async fn infer(&mut self, input: Vec<f32>) -> Result<Vec<Float32Array>, JsError> {
        let copy = |t: &steelix::Tensor| Float32Array::from(t.as_slice());
        Ok(match &mut self.0 {
            Backend::Cpu(s) => s.infer(&input).map_err(error)?.values().map(copy).collect(),
            #[cfg(feature = "webgpu")]
            Backend::WebGpu(s) => s
                .infer(&input)
                .await
                .map_err(error)?
                .iter()
                .map(copy)
                .collect(),
        })
    }

    fn outputs(&self) -> &[Outlet] {
        match &self.0 {
            Backend::Cpu(s) => s.outputs(),
            #[cfg(feature = "webgpu")]
            Backend::WebGpu(s) => s.outputs(),
        }
    }
}
