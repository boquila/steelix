//! Convert private weights once on the upload stream. Every replay checks
//! the actual activations before choosing a two- or three-term product.
use super::{Storage, matrix::NO_BIAS, schedule::Launch};
use crate::backend::Plan;
use anyhow::Context;
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn eligible(plan: &Plan, op: &Launch) -> bool {
    if op.entry != "matmul_panels_wide" {
        return false;
    }
    let [m, k, n, post] = op.params[..] else {
        return false;
    };
    let weights = &plan.slots[op.buffers[1]];
    let len = k as usize / 2 * n as usize;
    m >= 128
        && (1024..=4096).contains(&k)
        && n >= 1024
        && weights.initial.as_ref().is_some_and(|w| {
            w.len() == len || (w.is_empty() && weights.size == len + n as usize / 32)
        })
        && (post == NO_BIAS
            || plan.slots[op.buffers[2]]
                .initial
                .as_deref()
                .is_some_and(|bias| bias.len() == n as usize && bias.iter().all(|v| v.abs() <= 8.)))
}

// Both panel selectors verify the layout. Each has one private immutable
// matrix, a multiple of 128 rows of weights, and 64 columns per tile.
// The row-error scan writes four words per tile into the existing workspace.
pub(super) fn prepare(plan: &mut Plan, ops: &mut Vec<Launch>) -> usize {
    let count = ops.iter().filter(|op| eligible(plan, op)).count();
    if count == 0 {
        return 0;
    }
    let scratch = plan.slots.len();
    let mut result = Vec::with_capacity(ops.len() + count);
    let mut words = 0;
    for mut op in ops.drain(..) {
        if eligible(plan, &op) {
            let (m, k, n) = (op.params[0], op.params[1], op.params[2]);
            let weights = &mut plan.slots[op.buffers[1]];
            let data = weights.initial.as_mut().expect("private packed weight");
            // The streamed layout already reserved its trailer.
            if !data.is_empty() {
                data.resize(data.len() + n as usize / 32, 0.);
                weights.size = data.len();
            }
            let blocks = 4 * m.div_ceil(16);
            words = words.max(blocks);
            result.push(Launch {
                entry: "panel_error",
                blocks,
                threads: 128,
                buffers: vec![op.buffers[0], scratch],
                params: vec![m, k],
                layout: None,
            });
            op.entry = "matmul_panels_checked";
            op.buffers.insert(4, scratch);
        }
        result.push(op);
    }
    *ops = result;
    words as usize
}

pub(super) fn upload(
    stream: &Arc<CudaStream>,
    pack: &CudaFunction,
    slots: &mut Storage,
    launches: &[Launch],
) -> crate::Result<()> {
    // All copies precede this launch on the same stream. The
    // packed constants are read-only when replay begins.
    for op in launches
        .iter()
        .filter(|op| op.entry == "matmul_panels_checked")
    {
        if slots.shared.contains_key(&op.buffers[1]) {
            continue;
        }
        let k = op.params[1];
        let n = op.params[2];
        let mut view = slots.input(op.buffers[1]);
        let mut kernel = stream.launch_builder(pack);
        kernel.arg(&mut view).arg(&k).arg(&n);
        let config = LaunchConfig {
            grid_dim: (n / 64, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: prepare reserves two trailer words per disjoint
        // 64-column tile. Each matrix is private to this operation.
        unsafe { kernel.launch(config) }.context("pack_panel_weights")?;
    }
    Ok(())
}
