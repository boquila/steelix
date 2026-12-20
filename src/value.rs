use crate::Result;
use anyhow::ensure;
use ndarray::{ArrayView, ArrayViewD, Dimension};

pub(crate) enum InputData<'a> {
    Float(&'a [f32]),
    Int64(&'a [i64]),
}

pub struct TensorRef<'a> {
    pub(crate) data: InputData<'a>,
    shape: [usize; 8],
    rank: usize,
}

impl<'a> TensorRef<'a> {
    /// Borrow contiguous, row-major data without copying it.
    pub fn from_slice(dims: impl AsRef<[usize]>, data: &'a [f32]) -> Result<Self> {
        Self::new(dims.as_ref(), InputData::Float(data), data.len())
    }
    /// Borrow integer token IDs, attention masks or other INT64 inputs.
    pub fn from_i64_slice(dims: impl AsRef<[usize]>, data: &'a [i64]) -> Result<Self> {
        Self::new(dims.as_ref(), InputData::Int64(data), data.len())
    }
    fn new(dims: &[usize], data: InputData<'a>, len: usize) -> Result<Self> {
        ensure!(dims.len() <= 8, "expected at most eight dimensions");
        ensure!(
            len != 0 && dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(len),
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

pub struct Tensor {
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Vec<f32>,
}
impl Tensor {
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn try_extract_array<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        Ok(ArrayViewD::from_shape(
            self.shape.as_slice(),
            T::view(&self.data),
        )?)
    }
}
pub trait Element: Sized {
    fn view(data: &[f32]) -> &[Self];
}
impl Element for f32 {
    fn view(data: &[f32]) -> &[Self] {
        data
    }
}

pub enum ValueType {
    Tensor { shape: Vec<usize> },
    Int64Tensor { shape: Vec<usize> },
}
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
            ValueType::Tensor { shape } | ValueType::Int64Tensor { shape } => shape,
        }
    }
    pub fn is_i64(&self) -> bool {
        matches!(self.dtype, ValueType::Int64Tensor { .. })
    }
    pub(crate) fn new_i64(name: String, shape: Vec<usize>) -> Self {
        Self {
            name,
            dtype: ValueType::Int64Tensor { shape },
        }
    }
    pub(crate) fn new(name: String, shape: Vec<usize>) -> Self {
        Self {
            name,
            dtype: ValueType::Tensor { shape },
        }
    }
}
