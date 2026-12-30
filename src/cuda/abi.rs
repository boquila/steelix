//! Check the bundled LLVM PTX once at graph construction. CUDA reads every
//! launch argument according to the device signature, without a host count.
use super::schedule::Launch;
use crate::Result;
use anyhow::{Context, bail, ensure};
use cudarc::driver::{CudaFunction, CudaStream, DriverError, SyncOnDrop, result, sys};
use std::collections::HashMap;

pub(super) fn verify(bundles: &[&str], launches: &[Launch]) -> Result<()> {
    let expected = launches.iter().map(|op| {
        let pointers = op.buffers.len()
            + usize::from(op.layout.is_some())
            + usize::from(op.needs_index_flag());
        (op.entry, pointers, op.params.len())
    });
    let expansion = launches
        .iter()
        .any(super::winograd::selected)
        .then_some(("wino_expand", 1, 1));
    let weights = launches
        .iter()
        .any(|op| op.entry == "matmul_panels_checked")
        .then_some(("pack_panel_weights", 1, 2));
    let expected = expected.chain(expansion).chain(weights);
    verify_signatures(bundles, expected)
}

pub(crate) fn verify_signatures(
    bundles: &[&str],
    expected: impl Iterator<Item = (&'static str, usize, usize)>,
) -> Result<()> {
    let mut signatures = HashMap::new();
    for ptx in bundles {
        for entry in ptx.split(".visible .entry ").skip(1) {
            let (name, body) = entry
                .split_once('(')
                .context("missing CUDA parameter list")?;
            let name = name.trim();
            let (args, _) = body
                .split_once(')')
                .with_context(|| format!("unterminated CUDA parameter list for {name}"))?;
            let (mut pointers, mut words) = (0usize, 0usize);
            for arg in args.split(',') {
                let mut fields = arg.split_ascii_whitespace();
                ensure!(
                    fields.next() == Some(".param") && !arg.contains('['),
                    "invalid CUDA parameter in {name}"
                );
                match (fields.next(), fields.next()) {
                    (Some(".u64"), Some(".ptr")) if words == 0 && fields.next().is_some() => {
                        pointers += 1;
                    }
                    (Some(".u32" | ".f32"), Some(_)) if fields.next().is_none() => words += 1,
                    _ => bail!("unexpected CUDA parameter in {name}: {}", arg.trim()),
                }
            }
            ensure!(
                signatures.insert(name, (pointers, words)).is_none(),
                "duplicate CUDA kernel {name}"
            );
        }
    }
    for (name, pointers, words) in expected {
        let actual = signatures
            .get(name)
            .with_context(|| format!("missing CUDA kernel {name}"))?;
        ensure!(
            *actual == (pointers, words),
            "CUDA signature mismatch for {name}: expected {pointers} pointers and {words} scalar words, found {actual:?}"
        );
    }
    Ok(())
}

/// Submit one kernel with inline space for the largest bundled signature.
///
/// # Safety
/// The caller must verify the pointer and scalar counts against the PTX,
/// bound all accesses, order conflicting accesses on this private stream,
/// and retain the module and device storage through the last replay.
pub(crate) unsafe fn launch_verified<'a>(
    stream: &CudaStream,
    function: &CudaFunction,
    blocks: u32,
    threads: u32,
    pointers: &[(sys::CUdeviceptr, SyncOnDrop<'_>)],
    words: impl IntoIterator<Item = &'a u32>,
) -> Result<(), DriverError> {
    let mut args = smallvec::SmallVec::<[*mut std::ffi::c_void; 19]>::new();
    for (address, _) in pointers {
        args.push(std::ptr::from_ref(address).cast_mut().cast());
    }
    for word in words {
        args.push(std::ptr::from_ref(word).cast_mut().cast());
    }
    stream.context().bind_to_thread()?;
    // SAFETY: cuLaunchKernel copies these words even during capture. The
    // address words, their stream guards and all scalars live through the
    // call. The caller guarantees the device-side invariants above.
    unsafe {
        result::launch_kernel(
            function.cu_function(),
            (blocks, 1, 1),
            (threads, 1, 1),
            0,
            stream.cu_stream(),
            &mut args,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_kernels_use_supported_parameter_types() {
        verify(
            &[include_str!("kernels.ptx"), include_str!("tensor.ptx")],
            &[],
        )
        .unwrap();
    }

    #[test]
    fn checks_each_launch_including_extra_pointers() {
        let ptx = ".visible .entry foo(.param .u64 .ptr .align 1 x,
            .param .u64 .ptr .align 1 extra, .param .f32 scale, .param .u32 len)";
        let gather = ptx.replace("foo", "gather");
        let mut op = Launch {
            entry: "foo",
            blocks: 1,
            threads: 1,
            buffers: vec![0],
            params: vec![0, 1],
            layout: Some(0),
        };
        let check = |op: &Launch| verify(&[ptx, &gather], std::slice::from_ref(op));
        check(&op).unwrap();
        op.layout = None;
        assert!(check(&op).is_err());
        op.entry = "gather";
        check(&op).unwrap();
        op.params.pop();
        assert!(check(&op).is_err());
        op.entry = "missing";
        assert!(check(&op).is_err());
    }

    #[test]
    fn rejects_ambiguous_or_malformed_signatures() {
        let ptx = ".visible .entry foo(.param .u32 n)";
        assert!(verify(&[ptx, ptx], &[]).is_err());
        for args in [
            ".u64 n",
            ".f64 n",
            ".u32 n[2]",
            ".u32 n, .param .u64 .ptr p",
        ] {
            assert!(verify(&[&ptx.replace(".u32 n", args)], &[]).is_err());
        }
    }
}
