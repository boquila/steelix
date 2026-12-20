use crate::Result;
use anyhow::ensure;
use ndarray::{ArrayView, ArrayViewD, Dimension};

pub struct TensorRef<'a> {
    pub(crate) data: &'a [f32],
    shape: [usize; 8],
    rank: usize,
}
impl<'a> TensorRef<'a> {
    /// Borrow contiguous, row-major data without copying it.
    pub fn from_slice(dims: impl AsRef<[usize]>, data: &'a [f32]) -> Result<Self> {
        let dims = dims.as_ref();
        ensure!(dims.len() <= 8, "expected at most eight dimensions");
        ensure!(
            !data.is_empty()
                && dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(data.len()),
            "shape {dims:?} does not match {} values",
            data.len()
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
        let mut shape = [0; 8];
        let rank = view.ndim();
        ensure!(
            rank <= 8 && view.is_standard_layout(),
            "expected contiguous row-major input with rank <= 8"
        );
        shape[..rank].copy_from_slice(view.shape());
        Ok(Self {
            data: view.to_slice().unwrap(),
            shape,
            rank,
        })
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
        let ValueType::Tensor { shape } = &self.dtype;
        shape
    }
    pub(crate) fn new(name: String, shape: Vec<usize>) -> Self {
        Self {
            name,
            dtype: ValueType::Tensor { shape },
        }
    }
}
