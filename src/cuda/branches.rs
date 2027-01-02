//! Order CUDA kernels by the memory they touch. At replay, the driver can
//! overlap independent branches without a host scheduler or extra streams.
use super::{CudaStream, Launch, Result, Storage, sys};
use anyhow::ensure;
use smallvec::SmallVec;
use std::{ops::Range, ptr};

type Parents = SmallVec<[usize; 4]>;

// Coordinate compression bounds the last-writer map by the number of
// endpoints rather than the number of bytes. Skip the extra planning
// pass on very long programs, just as the storage planner does.
const MAX_KERNELS: usize = 2048;

// The device ABI puts inputs before outputs. Layouts and the gather
// error flag are separate arguments after these buffers.
fn output_count(entry: &str) -> usize {
    match entry {
        "matmul_pair" | "rotary_pair" | "rotary_pair_packed" | "rms_norm_next" => 2,
        "matmul_three"
        | "matmul_three_bias"
        | "matmul_three_bias_tall"
        | "matmul_compact_three"
        | "matmul_panels_group"
        | "split_heads64"
        | "attention_inputs"
        | "attention_inputs_packed" => 3,
        _ => 1,
    }
}

fn dependencies(ops: &[Launch], ranges: &[Option<Range<usize>>]) -> Vec<Parents> {
    let mut ends: Vec<_> = ranges
        .iter()
        .flatten()
        .flat_map(|r| [r.start, r.end])
        .collect();
    ends.sort_unstable();
    ends.dedup();
    let mut edges = vec![Parents::new(); ops.len()];

    // Every access waits for the previous write (forward), and must
    // complete before the next write (backward). Separate readers of
    // the same tensor can run concurrently. A multipart write reserves
    // the whole slot so a later copy cannot race an earlier one.
    for backwards in [false, true] {
        let mut writer = vec![None; ends.len()];
        for step in 0..ops.len() {
            let i = if backwards {
                ops.len() - 1 - step
            } else {
                step
            };
            let op = &ops[i];
            let inputs = op.buffers.len() - output_count(op.entry);
            for (arg, &id) in op.buffers.iter().enumerate() {
                let Some(r) = &ranges[id] else { continue };
                let from = ends.binary_search(&r.start).unwrap();
                let to = ends.binary_search(&r.end).unwrap();
                for cell in &mut writer[from..to] {
                    if let Some(j) = *cell
                        && i != j
                    {
                        let parents = &mut edges[i.max(j)];
                        if parents.last() != Some(&i.min(j)) {
                            parents.push(i.min(j));
                        }
                    }
                    if arg >= inputs {
                        *cell = Some(i);
                    }
                }
            }
        }
    }
    let mut flag = None;
    for (i, op) in ops.iter().enumerate() {
        if op.needs_index_flag()
            && let Some(p) = flag.replace(i)
        {
            edges[i].push(p);
        }
    }
    reduce(&mut edges);
    edges
}

// Only send immediate dependencies to the driver. Visit the latest
// predecessors first, dropping any already covered by an earlier path.
fn reduce(edges: &mut [Parents]) {
    type Path = [u64; MAX_KERNELS / 64];
    let mut paths: Vec<Path> = Vec::with_capacity(edges.len());
    for parents in edges {
        parents.sort_unstable_by_key(|&p| std::cmp::Reverse(p));
        let mut seen: Path = [0; MAX_KERNELS / 64];
        parents.retain(|p| {
            let p = *p;
            let bit = 1u64 << (p % 64);
            if seen[p / 64] & bit != 0 {
                return false;
            }
            seen[p / 64] |= bit;
            for (word, &ancestor) in seen.iter_mut().zip(&paths[p]) {
                *word |= ancestor;
            }
            true
        });
        parents.reverse();
        paths.push(seen);
    }
}

pub(super) struct Branches {
    parents: Vec<Parents>,
    nodes: Vec<sys::CUgraphNode>,
}

impl Branches {
    pub(super) fn plan(ops: &[Launch], slots: &Storage) -> Option<Self> {
        // Bound planning work on unusually long programs. A chain already
        // has exactly the dependencies supplied by ordinary stream capture.
        if !(2..=MAX_KERNELS).contains(&ops.len()) {
            return None;
        }
        let parents = dependencies(ops, &slots.activation_ranges());
        if (1..parents.len()).all(|i| parents[i].last() == Some(&(i - 1))) {
            return None;
        }
        Some(Self {
            parents,
            nodes: Vec::with_capacity(ops.len()),
        })
    }

    /// Called between successive kernel launches on a single capturing stream.
    pub(super) fn advance(&mut self, stream: &CudaStream) -> Result<()> {
        let mut state = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let mut next = ptr::null();
        let mut len = 0;
        // SAFETY: this thread owns the live stream and its capture. Copy the
        // node handle before any stream operation invalidates the returned array.
        unsafe {
            sys::cuStreamGetCaptureInfo_v2(
                stream.cu_stream(),
                &mut state,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut next,
                &mut len,
            )
        }
        .result()?;
        ensure!(
            state == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
                && len == 1
                && !next.is_null(),
            "expected one CUDA kernel after each launch"
        );
        // SAFETY: the single element is valid until the next stream call.
        self.nodes.push(unsafe { *next });
        let i = self.nodes.len();
        let wait = &self.parents[i];
        if wait.as_slice() != [i - 1] {
            let mut nodes: SmallVec<[_; 4]> = wait.iter().map(|&p| self.nodes[p]).collect();
            // SAFETY: every handle is from an earlier launch in this capture.
            // SET replaces the implicit previous-kernel edge, including when
            // an independent branch has no predecessors.
            unsafe {
                sys::cuStreamUpdateCaptureDependencies(
                    stream.cu_stream(),
                    nodes.as_mut_ptr(),
                    nodes.len(),
                    sys::CUstreamUpdateCaptureDependencies_flags::CU_STREAM_SET_CAPTURE_DEPENDENCIES
                        as u32,
                )
            }
            .result()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(entry: &'static str, buffers: &[usize]) -> Launch {
        Launch {
            entry,
            buffers: buffers.to_vec(),
            blocks: 1,
            threads: 32,
            params: Vec::new(),
            layout: None,
        }
    }

    #[test]
    fn both_readers_finish_before_partial_storage_reuse() {
        // Two branches read slot 0. Slot 4 overlaps both 0 and 1, so it
        // must wait for the readers of both ranges, even at different offsets.
        let ranges = [
            Some(0..64),
            Some(64..128),
            Some(128..192),
            Some(192..256),
            Some(32..96),
            None,
        ];
        let ops = [
            kernel("activation", &[5, 0]),
            kernel("activation", &[0, 1]),
            kernel("activation", &[0, 2]),
            kernel("activation", &[1, 3]),
            kernel("copy_rows", &[5, 4]),
            kernel("copy_rows", &[5, 4]),
        ];
        let parents = dependencies(&ops, &ranges);
        assert!(parents[0].is_empty());
        assert_eq!(&parents[1][..], &[0]);
        assert_eq!(&parents[2][..], &[0]);
        assert_eq!(&parents[3][..], &[1]);
        assert_eq!(&parents[4][..], &[2, 3]);
        assert_eq!(&parents[5][..], &[4]);
    }

    #[test]
    fn all_attention_inputs_are_writers() {
        let ranges: Vec<_> = (0..10).map(|i| Some(i..i + 1)).collect();
        let split = &[0, 1, 2, 3, 4, 5, 6][..];
        let grouped = &[0, 1, 2, 3, 0, 1, 4, 5, 6][..];
        for (entry, buffers) in [
            ("attention_inputs", split),
            ("attention_inputs_packed", split),
            ("matmul_three_bias", grouped),
            ("matmul_three_bias_tall", grouped),
        ] {
            let ops = [
                kernel(entry, buffers),
                kernel("activation", &[4, 7]),
                kernel("activation", &[5, 8]),
                kernel("activation", &[6, 9]),
            ];
            let parents = dependencies(&ops, &ranges);
            for p in &parents[1..] {
                assert_eq!(p.as_slice(), &[0]);
            }
        }
    }

    #[test]
    fn both_outputs_are_writers() {
        let ranges: Vec<_> = (0..8).map(|i| Some(i..i + 1)).collect();
        for entry in ["rotary_pair", "rotary_pair_packed", "rms_norm_next"] {
            let ops = [
                kernel(entry, &[0, 1, 2, 3, 4, 5]),
                kernel("activation", &[4, 6]),
                kernel("activation", &[5, 7]),
            ];
            let parents = dependencies(&ops, &ranges);
            assert_eq!(&parents[1][..], &[0]);
            assert_eq!(&parents[2][..], &[0]);
        }
    }

    #[test]
    fn multiple_destinations_and_shared_error_flag_keep_their_order() {
        let mut ranges: Vec<_> = (0..8).map(|i| Some(i..i + 1)).collect();
        ranges.push(None);
        let ops = [
            kernel("matmul_pair", &[0, 8, 8, 1, 2]),
            kernel("matmul_three", &[1, 8, 8, 8, 3, 4, 5]),
            kernel("gather", &[2, 8, 6]),
            kernel("gather", &[3, 8, 7]),
            kernel("binary_rows", &[4, 5, 0]),
        ];
        let parents = dependencies(&ops, &ranges);
        assert_eq!(&parents[1][..], &[0]);
        assert_eq!(&parents[2][..], &[0]);
        assert_eq!(&parents[3][..], &[1, 2]);
        assert_eq!(&parents[4][..], &[1]);
    }

    #[test]
    fn reuse_waits_for_both_chains_across_word_boundaries() {
        // All 130 launches read the same input. Each one also depends on
        // the previous result in its own chain. When reusing the input,
        // the final two readers cover all 128 earlier dependencies.
        let ranges: Vec<_> = (0..=130).map(|i| Some(i..i + 1)).collect();
        let mut ops = vec![kernel("map_values", &[0, 1]), kernel("map_values", &[0, 2])];
        for i in 3..=130 {
            ops.push(kernel("binary_rows", &[0, i - 2, i]));
        }
        ops.push(kernel("map_values", &[1, 0]));
        let parents = dependencies(&ops, &ranges);
        assert_eq!(&parents[130][..], &[128, 129]);
        for (i, predecessors) in parents.iter().take(130).enumerate().skip(2) {
            assert_eq!(predecessors.as_slice(), &[i - 2]);
        }
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn captured_readers_finish_before_the_input_is_reused() -> Result<()> {
        use crate::{
            backend::{Map, Op, Plan, Slot, Step},
            cuda::{KERNELS, abi, capture, load, schedule, synchronized},
        };

        // Two roots read the input. The third kernel consumes only the first
        // result but overwrites the input, so it must wait for both readers.
        const N: usize = 3 * 32_769;
        let map = |kind, src, dst| Step {
            op: Op::Map(kind),
            src: vec![src],
            dst,
            len: N,
        };
        let plan = Plan {
            slots: vec![
                Slot {
                    size: N,
                    initial: None
                };
                4
            ],
            input: 0,
            input_shape: vec![3, N / 3],
            outputs: vec![2, 3],
            output_shapes: vec![vec![3, N / 3]; 2],
            steps: vec![
                map(Map::Abs, 0, 1),
                map(Map::Neg, 0, 2),
                map(Map::Neg, 1, 3),
            ],
        };
        let (_, lookups) = plan.direct_io()?;
        let (ops, _) = schedule::lower(&plan, &lookups)?;
        abi::verify(&[KERNELS], &ops)?;
        let bound = load()?;
        let stream = bound.device.ctx.new_stream()?;
        let mut staging = Vec::new();
        let mut slots = synchronized(&stream, || {
            Storage::upload(
                &stream,
                &plan,
                &ops,
                0,
                None,
                &mut staging,
                Default::default(),
            )
        })?;
        let ranges = slots.activation_ranges();
        assert_eq!(ranges[3], ranges[0]);
        let kernel = bound.device.module.load_function("map_values")?;
        let functions = std::collections::HashMap::from([("map_values", kernel)]);
        let graph = capture(&stream, &functions, &slots, None, None, &ops)?.unwrap();
        let (mut roots, mut edges) = (0, 0);
        // SAFETY: the live graph is idle. Null arrays request only the counts.
        unsafe {
            let raw = graph.0.cu_graph();
            sys::cuGraphGetRootNodes(raw, ptr::null_mut(), &mut roots).result()?;
            sys::cuGraphGetEdges(raw, ptr::null_mut(), ptr::null_mut(), &mut edges).result()?;
        }
        assert_eq!((roots, edges), (2, 2));
        let (mut neg, mut neg_abs) = (vec![0.; N], vec![0.; N]);
        for seed in 0..8 {
            let input: Vec<f32> = (0..N)
                .map(|i| ((i * 13 + seed * 31) % 251) as f32 - 125.)
                .collect();
            synchronized(&stream, || {
                stream.memcpy_htod(&input, &mut slots.input(0))?;
                graph.0.launch()?;
                stream.memcpy_dtoh(&slots.view(2), &mut neg)?;
                stream.memcpy_dtoh(&slots.view(3), &mut neg_abs)?;
                Ok(())
            })?;
            for (i, &x) in input.iter().enumerate() {
                assert_eq!(neg[i].to_bits(), (-x).to_bits());
                assert_eq!(neg_abs[i].to_bits(), (-x.abs()).to_bits());
            }
        }
        Ok(())
    }
}
