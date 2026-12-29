use crate::Result;
use anyhow::ensure;
use ndarray::{ArrayView, ArrayViewD, Dimension};
use std::{ops::Range, sync::Arc};

/// A borrowed, row-major input with up to eight dimensions.
pub struct TensorRef<'a> {
    pub(crate) data: TensorData<'a>,
    shape: [usize; 8],
    rank: usize,
}

impl<'a> TensorRef<'a> {
    /// Borrow contiguous, row-major data without copying it.
    pub fn from_slice(dims: impl AsRef<[usize]>, data: &'a [f32]) -> Result<Self> {
        Self::new(dims.as_ref(), TensorData::Float32(data), data.len())
    }
    /// Borrow integer token IDs, attention masks or other INT64 inputs.
    pub fn from_i64_slice(dims: impl AsRef<[usize]>, data: &'a [i64]) -> Result<Self> {
        Self::new(dims.as_ref(), TensorData::Int64(data), data.len())
    }
    pub fn from_i32_slice(dims: impl AsRef<[usize]>, data: &'a [i32]) -> Result<Self> {
        Self::new(dims.as_ref(), TensorData::Int32(data), data.len())
    }
    pub fn from_bool_slice(dims: impl AsRef<[usize]>, data: &'a [bool]) -> Result<Self> {
        Self::new(dims.as_ref(), TensorData::Bool(data), data.len())
    }
    fn new(dims: &[usize], data: TensorData<'a>, len: usize) -> Result<Self> {
        ensure!(dims.len() <= 8, "expected at most eight dimensions");
        ensure!(
            dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(len),
            "shape {dims:?} does not match {len} values"
        );
        let mut shape = [0; 8];
        shape[..dims.len()].copy_from_slice(dims);
        Ok(Self {
            data,
            shape,
            rank: dims.len(),
        })
    }

    pub fn from_array_view<D: Dimension>(view: ArrayView<'a, f32, D>) -> Result<Self> {
        ensure!(
            view.is_standard_layout(),
            "expected contiguous row-major input"
        );
        Self::from_slice(view.shape(), view.to_slice().unwrap())
    }
    pub fn from_i64_array_view<D: Dimension>(view: ArrayView<'a, i64, D>) -> Result<Self> {
        ensure!(
            view.is_standard_layout(),
            "expected contiguous row-major input"
        );
        Self::from_i64_slice(view.shape(), view.to_slice().unwrap())
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.rank]
    }
}

/// Scalar types accepted at the ONNX session boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementType {
    Float32,
    UInt8,
    Int32,
    Int64,
    Bool,
}
impl TryFrom<i32> for ElementType {
    type Error = crate::Error;
    fn try_from(value: i32) -> Result<Self> {
        Ok(match value {
            1 => Self::Float32,
            2 => Self::UInt8,
            6 => Self::Int32,
            7 => Self::Int64,
            9 => Self::Bool,
            _ => anyhow::bail!("unsupported ONNX tensor element type {value}"),
        })
    }
}

// Backends write FP32. Only a session returning labels or masks needs a
// second, typed view. Allocate it once at the final output dimensions.
#[derive(Default)]
pub(crate) enum OutputData {
    #[default]
    Float,
    UInt8(Vec<u8>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Bool(Vec<bool>),
    Shared(
        Arc<dyn AsRef<[f32]> + Send + Sync + std::panic::RefUnwindSafe>,
        Range<usize>,
    ),
}

/// A tensor's contiguous values, borrowed in their declared ONNX type.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum TensorData<'a> {
    Float32(&'a [f32]),
    UInt8(&'a [u8]),
    Int32(&'a [i32]),
    Int64(&'a [i64]),
    Bool(&'a [bool]),
}

/// An owned input or a session output. Use [Self::data] to read its ONNX type.
pub struct Tensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Vec<f32>,
    pub(crate) typed: OutputData,
}
impl Tensor {
    /// Take ownership of contiguous, row-major FP32 values without copying.
    /// Use the tensor directly as a single input, or borrow it with [Self::view].
    pub fn from_array((shape, data): (impl Into<Vec<usize>>, Vec<f32>)) -> Result<Self> {
        let shape = shape.into();
        TensorRef::from_slice(&shape, &data)?;
        Ok(Self {
            shape,
            data,
            typed: OutputData::Float,
        })
    }

    /// Borrow a typed tensor as a session input.
    pub fn view(&self) -> Result<TensorRef<'_>> {
        match &self.typed {
            OutputData::Int64(values) => TensorRef::from_i64_slice(&self.shape, values),
            OutputData::Int32(values) => TensorRef::from_i32_slice(&self.shape, values),
            OutputData::Bool(values) => TensorRef::from_bool_slice(&self.shape, values),
            _ => TensorRef::from_slice(&self.shape, f32::view(self)?),
        }
    }

    pub(crate) fn buffer(outlet: &Outlet) -> Self {
        Self {
            shape: outlet.shape().to_vec(),
            data: vec![0.; outlet.shape().iter().product()],
            typed: OutputData::Float,
        }
    }

    // Only the owning backend constructs these tensors. Users can
    // borrow a view, never take ownership of its mapping.
    #[cfg_attr(
        not(all(feature = "wgpu", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    pub(crate) fn from_shared(
        shape: Vec<usize>,
        storage: Arc<dyn AsRef<[f32]> + Send + Sync + std::panic::RefUnwindSafe>,
        offset: usize,
    ) -> Result<Self> {
        let n = shape
            .iter()
            .try_fold(1usize, |x, &v| x.checked_mul(v))
            .and_then(|n| offset.checked_add(n))
            .filter(|&end| end <= storage.as_ref().as_ref().len())
            .ok_or_else(|| anyhow::anyhow!("invalid shared tensor range"))?;
        Ok(Self {
            shape,
            data: Vec::new(),
            typed: OutputData::Shared(storage, offset..n),
        })
    }

    pub(crate) fn prepare(&mut self, ty: ElementType) {
        let n = self.data.len();
        self.typed = match ty {
            ElementType::Float32 => OutputData::Float,
            ElementType::UInt8 => OutputData::UInt8(vec![0; n]),
            ElementType::Int32 => OutputData::Int32(vec![0; n]),
            ElementType::Int64 => OutputData::Int64(vec![0; n]),
            ElementType::Bool => OutputData::Bool(vec![false; n]),
        };
    }

    pub(crate) fn convert(&mut self) -> Result<()> {
        fn indices<T: From<i32>>(dst: &mut [T], src: &[f32]) -> Result<()> {
            for (out, &v) in dst.iter_mut().zip(src) {
                // Above 2^24, adjacent integers have the same FP32 value.
                // Reject the boundary too, since an out-of-range value may round to it.
                ensure!(
                    v.abs() < 16_777_216. && v.trunc() == v,
                    "integer output cannot be represented exactly"
                );
                *out = T::from(v as i32);
            }
            Ok(())
        }
        match &mut self.typed {
            OutputData::Int64(dst) => indices(dst, &self.data)?,
            OutputData::Int32(dst) => indices(dst, &self.data)?,
            OutputData::UInt8(dst) => {
                for (out, &v) in dst.iter_mut().zip(&self.data) {
                    let byte = v as u8;
                    ensure!(f32::from(byte) == v, "invalid UINT8 output");
                    *out = byte;
                }
            }
            OutputData::Bool(dst) => {
                for (out, &v) in dst.iter_mut().zip(&self.data) {
                    ensure!(v == 0. || v == 1., "invalid boolean output");
                    *out = v != 0.;
                }
            }
            OutputData::Float => {}
            OutputData::Shared(..) => unreachable!("session-owned scratch expected"),
        }
        Ok(())
    }

    // Only the optional padding adapter shortens outputs. Vec::resize
    // retains capacity, so restoring the compiled size cannot reallocate.
    pub(crate) fn resize_batch(&mut self, rows: usize) {
        let n = self.data.len() / self.shape[0] * rows;
        self.shape[0] = rows;
        self.data.resize(n, 0.);
        match &mut self.typed {
            OutputData::UInt8(v) => v.resize(n, 0),
            OutputData::Int32(v) => v.resize(n, 0),
            OutputData::Int64(v) => v.resize(n, 0),
            OutputData::Bool(v) => v.resize(n, false),
            OutputData::Float => {}
            OutputData::Shared(..) => unreachable!("session-owned scratch expected"),
        }
    }

    /// Borrow the typed values without copying, even when the type is known only at runtime.
    ///
    /// ```
    /// # use steelix::{Session, TensorData};
    /// # fn inspect(session: &mut Session, input: &[f32]) -> steelix::Result<()> {
    /// for (name, output) in session.infer(input)? {
    ///     match output.data() {
    ///         TensorData::Float32(values) => println!("{name} has {} floats", values.len()),
    ///         TensorData::Int64(ids) => println!("{name} has {} integers", ids.len()),
    ///         _ => {}
    ///     }
    /// }
    /// # Ok(()) }
    /// ```
    pub fn data(&self) -> TensorData<'_> {
        match &self.typed {
            OutputData::Float | OutputData::Shared(..) => TensorData::Float32(self.as_slice()),
            OutputData::UInt8(v) => TensorData::UInt8(v),
            OutputData::Int32(v) => TensorData::Int32(v),
            OutputData::Int64(v) => TensorData::Int64(v),
            OutputData::Bool(v) => TensorData::Bool(v),
        }
    }

    /// Backend FP32 values. For declared ONNX types, use [Self::data] or [Self::try_extract_tensor].
    pub fn as_slice(&self) -> &[f32] {
        match &self.typed {
            OutputData::Shared(storage, range) => &storage.as_ref().as_ref()[range.clone()],
            _ => &self.data,
        }
    }
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if matches!(&self.typed, OutputData::Shared(..)) {
            self.data = self.as_slice().to_vec();
            self.typed = OutputData::Float;
        }
        &mut self.data
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Borrow the shape and the typed, contiguous result until the next run.
    pub fn try_extract_tensor<T: Element>(&self) -> Result<(&[usize], &[T])> {
        Ok((self.shape(), T::view(self)?))
    }
    /// Borrow an ndarray view, returning an error if the element type differs.
    pub fn try_extract_array<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        let (shape, values) = self.try_extract_tensor::<T>()?;
        Ok(ArrayViewD::from_shape(shape, values)?)
    }
}
/// A scalar type that can be read from a [Tensor].
pub trait Element: Sized {
    #[doc(hidden)]
    fn view(tensor: &Tensor) -> Result<&[Self]>;
}
impl Element for f32 {
    fn view(tensor: &Tensor) -> Result<&[Self]> {
        ensure!(
            matches!(tensor.typed, OutputData::Float | OutputData::Shared(..)),
            "expected FP32 output"
        );
        Ok(tensor.as_slice())
    }
}
macro_rules! element {
    ($ty:ty,$kind:ident) => {
        impl Element for $ty {
            fn view(tensor: &Tensor) -> Result<&[Self]> {
                match &tensor.typed {
                    OutputData::$kind(values) => Ok(values),
                    _ => anyhow::bail!(concat!("expected ", stringify!($ty), " output")),
                }
            }
        }
    };
}
element!(u8, UInt8);
element!(i32, Int32);
element!(i64, Int64);
element!(bool, Bool);

/// An ONNX tensor type and its dimensions.
#[derive(Clone, Debug)]
pub enum ValueType {
    Tensor { shape: Vec<usize> },
    Int64Tensor { shape: Vec<usize> },
    UInt8Tensor { shape: Vec<usize> },
    Int32Tensor { shape: Vec<usize> },
    BoolTensor { shape: Vec<usize> },
}
/// A session input or output. For data-dependent dimensions, read [Tensor::shape] after running.
#[derive(Clone, Debug)]
pub struct Outlet {
    pub(crate) name: String,
    pub(crate) dtype: ValueType,
}
impl Outlet {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn dtype(&self) -> &ValueType {
        &self.dtype
    }
    pub fn shape(&self) -> &[usize] {
        match &self.dtype {
            ValueType::Tensor { shape }
            | ValueType::Int64Tensor { shape }
            | ValueType::UInt8Tensor { shape }
            | ValueType::Int32Tensor { shape }
            | ValueType::BoolTensor { shape } => shape,
        }
    }
    pub fn element_type(&self) -> ElementType {
        match self.dtype {
            ValueType::Tensor { .. } => ElementType::Float32,
            ValueType::Int64Tensor { .. } => ElementType::Int64,
            ValueType::UInt8Tensor { .. } => ElementType::UInt8,
            ValueType::Int32Tensor { .. } => ElementType::Int32,
            ValueType::BoolTensor { .. } => ElementType::Bool,
        }
    }
    pub fn is_i64(&self) -> bool {
        matches!(self.dtype, ValueType::Int64Tensor { .. })
    }
    pub(crate) fn typed(name: String, shape: Vec<usize>, element: ElementType) -> Self {
        Self {
            name,
            dtype: match element {
                ElementType::Float32 => ValueType::Tensor { shape },
                ElementType::Int64 => ValueType::Int64Tensor { shape },
                ElementType::UInt8 => ValueType::UInt8Tensor { shape },
                ElementType::Int32 => ValueType::Int32Tensor { shape },
                ElementType::Bool => ValueType::BoolTensor { shape },
            },
        }
    }
}
