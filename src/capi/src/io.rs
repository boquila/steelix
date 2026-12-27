//! C views of a compiled session. Only this crate knows the layout of C structs.
use crate::{Failure, Result, array};
use std::ffi::{CString, c_char, c_void};
use std::mem::MaybeUninit;
use steelix::{Session, TensorData, TensorRef, value::ElementType};

// Fixed ONNX TensorProto.DataType numbers. Never expose a Rust enum to C.
const F32: u32 = 1;
const U8: u32 = 2;
const I32: u32 = 6;
const I64: u32 = 7;
const BOOL: u32 = 9;

#[repr(C)]
pub struct Tensor {
    pub data: *const c_void,
    pub len: usize,
    pub dtype: u32,
}

#[repr(C)]
pub struct TensorInfo {
    pub name: *const c_char,
    pub shape: *const usize,
    pub rank: usize,
    pub len: usize,
    pub dtype: u32,
}

#[repr(C)]
pub struct ModelInfo {
    pub device: *const c_char,
    pub input_count: usize,
    pub inputs: *const TensorInfo,
    pub output_count: usize,
    pub outputs: *const TensorInfo,
}

// Keep the borrowed C descriptors independent of the mutable executor.
// Only pointers into owned heap allocations escape, never stack addresses.
pub(crate) struct Metadata {
    pub info: ModelInfo,
    _device: CString,
    _storage: Vec<(CString, Vec<usize>)>,
    _ports: Vec<TensorInfo>,
}

impl Metadata {
    pub fn new(session: &Session) -> Result<Self> {
        let cstring = |s: &str| {
            CString::new(s).map_err(|_| {
                Failure::Runtime(steelix::Error::msg("embedded NUL in model or device name"))
            })
        };
        let device = cstring(session.device_name())?;
        let count = session.inputs().len() + session.outputs().len();
        let mut storage = Vec::with_capacity(count);
        let mut ports = Vec::with_capacity(count);
        for port in session.inputs().iter().chain(session.outputs()) {
            let name = cstring(port.name())?;
            let shape = port.shape().to_vec();
            ports.push(TensorInfo {
                name: name.as_ptr(),
                shape: shape.as_ptr(),
                rank: shape.len(),
                len: shape.iter().product(),
                dtype: match port.element_type() {
                    ElementType::Float32 => F32,
                    ElementType::UInt8 => U8,
                    ElementType::Int32 => I32,
                    ElementType::Int64 => I64,
                    ElementType::Bool => BOOL,
                },
            });
            storage.push((name, shape));
        }
        let (inputs, outputs) = ports.split_at(session.inputs().len());
        Ok(Self {
            info: ModelInfo {
                device: device.as_ptr(),
                input_count: inputs.len(),
                inputs: inputs.as_ptr(),
                output_count: outputs.len(),
                outputs: outputs.as_ptr(),
            },
            _device: device,
            _storage: storage,
            _ports: ports,
        })
    }
}

impl Tensor {
    fn output(data: TensorData<'_>) -> Result<Self> {
        fn view<T>(values: &[T], dtype: u32) -> Tensor {
            Tensor {
                data: values.as_ptr().cast(),
                len: values.len(),
                dtype,
            }
        }
        Ok(match data {
            TensorData::Float32(v) => view(v, F32),
            TensorData::UInt8(v) => view(v, U8),
            TensorData::Int32(v) => view(v, I32),
            TensorData::Int64(v) => view(v, I64),
            TensorData::Bool(v) => view(v, BOOL),
            _ => {
                return Err(Failure::Runtime(steelix::Error::msg(
                    "unsupported output type",
                )));
            }
        })
    }
}

type Feed<'a> = (Option<&'a str>, TensorRef<'a>);

pub(crate) struct Runner {
    session: Session,
    // These are uninitialized slots between calls. No input borrow survives a run.
    scratch: Box<[MaybeUninit<Feed<'static>>]>,
    outputs: Vec<Tensor>,
    pub poisoned: bool,
}

impl Runner {
    pub fn new(session: Session) -> Self {
        Self {
            scratch: Box::new_uninit_slice(session.inputs().len()),
            outputs: Vec::with_capacity(session.outputs().len()),
            session,
            poisoned: false,
        }
    }

    // SAFETY: the C caller lends the input array and data for this call.
    pub unsafe fn run(&mut self, inputs: *const Tensor, count: usize) -> Result<*const Tensor> {
        if count != self.scratch.len() {
            return Err(Failure::Invalid(format!(
                "expected {} inputs, got {count}",
                self.scratch.len()
            )));
        }
        let inputs = unsafe { array(inputs, count)? };
        let feeds = unsafe { prepare(&mut self.scratch, inputs, self.session.inputs())? };
        let results = self.session.run(feeds)?;
        self.outputs.clear();
        for t in results.values() {
            self.outputs.push(Tensor::output(t.data())?);
        }
        Ok(self.outputs.as_ptr())
    }
}

// SAFETY: every input pointer must be readable for its declared element
// count for 'a. No pointer is retained by Steelix beyond that borrow.
unsafe fn prepare<'a>(
    scratch: &'a mut [MaybeUninit<Feed<'static>>],
    inputs: &'a [Tensor],
    ports: &[steelix::value::Outlet],
) -> Result<&'a [Feed<'a>]> {
    assert_eq!(scratch.len(), inputs.len());
    assert_eq!(ports.len(), inputs.len());
    // Reborrow the uninitialized slots with the current input lifetime.
    // Feed contains no owned data. A partial write on error needs no cleanup.
    const {
        assert!(!std::mem::needs_drop::<Feed<'static>>());
    }
    // SAFETY: replacing only the lifetime of an uninitialized slot preserves
    // its layout. No slot is ever read as a Feed<'static>.
    let slots: &mut [MaybeUninit<Feed<'a>>] =
        unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), scratch.len()) };
    for ((slot, tensor), port) in slots.iter_mut().zip(inputs).zip(ports) {
        let shape = port.shape();
        let expected = shape.iter().product::<usize>();
        if tensor.len != expected {
            return Err(Failure::Invalid(format!(
                "input {:?} expects {expected} elements, got {}",
                port.name(),
                tensor.len
            )));
        }
        let view = match (tensor.dtype, port.element_type()) {
            (F32, ElementType::Float32) => {
                TensorRef::from_slice(shape, unsafe { array(tensor.data.cast(), tensor.len)? })?
            }
            (I32, ElementType::Int32) => {
                TensorRef::from_i32_slice(shape, unsafe { array(tensor.data.cast(), tensor.len)? })?
            }
            (BOOL, ElementType::Bool) => {
                let bytes: &[u8] = unsafe { array(tensor.data.cast(), tensor.len)? };
                if bytes.iter().any(|&v| v > 1) {
                    return Err(Failure::Invalid("invalid BOOL input".into()));
                }
                // SAFETY: bool has byte alignment and every byte is 0 or 1.
                TensorRef::from_bool_slice(shape, unsafe {
                    array(tensor.data.cast(), tensor.len)?
                })?
            }
            (I64, ElementType::Int64) => {
                TensorRef::from_i64_slice(shape, unsafe { array(tensor.data.cast(), tensor.len)? })?
            }
            _ => {
                return Err(Failure::Invalid(format!(
                    "input {:?} expects {:?}, got ONNX type {}",
                    port.name(),
                    port.element_type(),
                    tensor.dtype
                )));
            }
        };
        slot.write((None, view));
    }
    // SAFETY: all slots have just been initialized. The borrow ties both
    // the storage and the source slices to the single synchronous run.
    Ok(unsafe { slots.assume_init_ref() })
}
