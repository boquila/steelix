//! mixed.onnx scales each row of integer IDs, then returns the scores,
//! truncated scores, positive mask, argmax and absolute scores as bytes.
use super::*;

// SAFETY: the caller supplies the Rust element type for the ONNX type code.
unsafe fn check<T: std::fmt::Debug + PartialEq>(result: &Tensor, dtype: u32, expected: &[T]) {
    assert_eq!((result.dtype, result.len), (dtype, expected.len()));
    assert!(!result.data.is_null());
    let values = unsafe { slice::from_raw_parts(result.data.cast::<T>(), result.len) };
    assert_eq!(values, expected);
}

#[test]
fn mixed_inputs_recover_after_second_input_fails() {
    let model = include_bytes!("../tests/mixed.onnx");
    let dims = [2, 3];
    let shape = Shape {
        name: c"ids".as_ptr(),
        dims: dims.as_ptr(),
        rank: dims.len(),
    };
    let options = Options {
        backend: 0,
        batch_size: 2,
        shapes: &shape,
        shape_count: 1,
    };
    let ids = [5_i64, -2, 7, -2, 1, -4];
    let scale = [0.5_f32, -3.0];
    let mut inputs = [
        Tensor {
            data: ids.as_ptr().cast(),
            len: ids.len(),
            dtype: 7,
        },
        Tensor {
            data: scale.as_ptr().cast(),
            len: scale.len(),
            dtype: 1,
        },
    ];

    // SAFETY: all buffers outlive their calls. We only keep raw addresses
    // across runs and read borrowed data before the next run or close.
    unsafe {
        let mut session = ptr::null_mut();
        let status = steelix_open_memory(model.as_ptr(), model.len(), &options, &mut session);
        assert_eq!(status, Status::Ok);
        let info = steelix_info(session).as_ref().unwrap();
        assert_eq!((info.input_count, info.output_count), (2, 5));
        let ports = slice::from_raw_parts(info.inputs, info.input_count);
        for (port, (name, width, dtype)) in ports.iter().zip([(c"ids", 3, 7), (c"scale", 1, 1)]) {
            assert_eq!(CStr::from_ptr(port.name), name);
            assert_eq!((port.dtype, port.rank, port.len), (dtype, 2, 2 * width));
            assert_eq!(slice::from_raw_parts(port.shape, 2), [2, width]);
        }

        let run = |feeds: &[Tensor], out: &mut *const Tensor| {
            steelix_run(session, feeds.as_ptr(), feeds.len(), out)
        };
        let mut out = ptr::null();
        assert_eq!(run(&inputs, &mut out), Status::Ok);
        let results = out.cast::<[Tensor; 5]>().as_ref().unwrap();
        let specs = slice::from_raw_parts(info.outputs, info.output_count);
        for (result, spec) in results.iter().zip(specs) {
            assert_eq!((result.dtype, result.len), (spec.dtype, spec.len));
        }
        check(&results[0], 1, &[2.5_f32, -1., 3.5, 6., -3., 12.]);
        check(&results[1], 6, &[2_i32, -1, 3, 6, -3, 12]);
        check(&results[2], 9, &[1_u8, 0, 1, 1, 0, 1]);
        check(&results[3], 7, &[2_i64, 2]);
        check(&results[4], 2, &[2_u8, 1, 3, 6, 3, 12]);
        let addresses = results.each_ref().map(|t| t.data);

        // The first feed has already been prepared when the second fails.
        inputs[1].len = 1;
        assert_eq!(run(&inputs, &mut out), Status::InvalidArgument);
        assert!(out.is_null());
        let error = CStr::from_ptr(steelix_last_error()).to_str().unwrap();
        assert!(error.contains("scale"), "{error}");

        let next_ids = [-5_i64, 2, -7, 2, -1, 4];
        let next_scale = [1_f32, -2.];
        inputs[0].data = next_ids.as_ptr().cast();
        inputs[1].data = next_scale.as_ptr().cast();
        inputs[1].len = next_scale.len();
        assert_eq!(run(&inputs, &mut out), Status::Ok);
        let results = out.cast::<[Tensor; 5]>().as_ref().unwrap();
        assert_eq!(results.each_ref().map(|t| t.data), addresses);
        check(&results[0], 1, &[-5_f32, 2., -7., -4., 2., -8.]);
        check(&results[1], 6, &[-5_i32, 2, -7, -4, 2, -8]);
        check(&results[2], 9, &[0_u8, 1, 0, 0, 1, 0]);
        check(&results[3], 7, &[1_i64, 1]);
        check(&results[4], 2, &[5_u8, 2, 7, 4, 2, 8]);
        steelix_close(session);
    }
}
