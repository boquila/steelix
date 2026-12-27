#![doc = include_str!("../README.md")]
mod arena;
pub mod backend;
pub mod cpu;
mod dynamic;
#[cfg(feature = "wgpu")]
pub mod gpu;
mod import;
mod onnx;
pub mod session;
pub mod value;
pub use anyhow::{Error, Result};
pub use session::Session;
pub use value::{Tensor, TensorData, TensorRef};

#[macro_export]
macro_rules! inputs {
    ($name:expr => $input:expr $(,)?) => {
        (Some(($name).as_ref()), $input)
    };
    ($input:expr $(,)?) => {
        (None, $input)
    };
    ($($name:expr => $input:expr),+ $(,)?) => {
        [$( (Some(::core::convert::AsRef::<str>::as_ref(&$name)), $input) ),+]
    };
    ($($input:expr),+ $(,)?) => {
        [$( (None, $input) ),+]
    };
}

#[cfg(test)]
mod tests;
