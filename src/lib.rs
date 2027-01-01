#![doc = include_str!("../README.md")]
mod arena;
pub mod backend;
pub mod cpu;
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub mod cuda;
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

/// Build positional (`inputs![a, b]`) or named (`inputs!["x" => a]`) inputs for [Session::run].
/// Names are borrowed. Use a [TensorRef] for each input or a single owned or borrowed [Tensor].
#[macro_export]
macro_rules! inputs {
    ($name:expr => $input:expr $(,)?) => {
        (
            ::core::option::Option::Some(::core::convert::AsRef::<str>::as_ref(&$name)),
            $input,
        )
    };
    ($input:expr $(,)?) => {
        (::core::option::Option::None::<&str>, $input)
    };
    ($($name:expr => $input:expr),+ $(,)?) => {
        [$($crate::inputs!($name => $input)),+]
    };
    ($($input:expr),+ $(,)?) => {
        [$($crate::inputs!($input)),+]
    };
}

#[cfg(test)]
mod tests;
