//! Captured inference must contain exactly the scheduled GPU kernels.
//! Input uploads and output readback belong outside the replay graph.
use super::{CudaGraph, sys};
use crate::Result;
use anyhow::ensure;
use std::ptr;

pub(crate) fn verify(graph: &CudaGraph, expected: usize) -> Result<()> {
    let mut count = 0;
    // SAFETY: the freshly captured graph is live and exclusively accessed
    // on this thread. A null array queries the number of nodes.
    unsafe { sys::cuGraphGetNodes(graph.cu_graph(), ptr::null_mut(), &mut count) }.result()?;
    ensure!(
        count == expected,
        "captured {count} CUDA nodes for {expected} scheduled kernels"
    );
    let mut nodes = vec![ptr::null_mut(); count];
    // SAFETY: the array has space for count handles and the graph is unchanged.
    unsafe { sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut count) }.result()?;
    ensure!(count == expected, "CUDA node count changed after capture");
    for (i, node) in nodes.into_iter().enumerate() {
        ensure!(!node.is_null(), "missing CUDA graph node {i}");
        let mut kind = u32::MAX;
        // SAFETY: the graph owns this node. Read the repr(u32) tag as a
        // raw word so a newer driver can report an unknown node type.
        unsafe { sys::cuGraphNodeGetType(node, ptr::from_mut(&mut kind).cast()) }.result()?;
        ensure!(
            kind == sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL as u32,
            "CUDA graph node {i} has non-kernel type {kind}"
        );
    }
    Ok(())
}
