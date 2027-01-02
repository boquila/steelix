//! Precompute the sixteen filter planes of an F(2×2, 3×3) convolution.
use super::schedule::Launch;
use crate::backend::Plan;

// Bound the total size of transformed filters, including their original
// nine planes. At most 140 MiB of this is extra storage in a session.
const FILTER_BUDGET: usize = 320 * 1024 * 1024 / size_of::<f32>();

// The range check below limits the exponent spread of nonzero taps to
// 23 bits. FP64 can sum all nine FP32 terms exactly across both transforms.
// Round once when storing each scaled coefficient for the GPU.
#[cfg(test)]
fn transform([a, b, c]: [f64; 3]) -> [f64; 4] {
    [a, ((a + c) + b) * 0.5, ((a + c) - b) * 0.5, c]
}

fn valid(weights: &[f32], pairs: usize, k: u32) -> bool {
    #[cfg(target_arch = "x86_64")]
    if pairs >= 512 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: this CPU supports the vector instructions used in the scan.
        return unsafe { valid_avx2(weights, pairs, k) };
    }
    valid_taps(weights, pairs, k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn valid_avx2(weights: &[f32], pairs: usize, k: u32) -> bool {
    valid_taps(weights, pairs, k)
}

// Two transforms amplify a tap by at most 2.25. Limit coefficients to
// 1024/k so the nine-term inverse stays in range after scaling. Taps at
// least 2^-80 have spacing at least 2^-103. Two halvings and the 2^-14
// scale leave even a cancellation residue above the subnormal range.
#[inline(always)]
fn valid_taps(weights: &[f32], pairs: usize, k: u32) -> bool {
    // All nonnegative finite floats sort by their bits. Infinity and NaN
    // sort above the maximum. Ignore both signs of zero for the minimum.
    const MIN: u32 = (127 - 80) << 23;
    let max = (448. / k as f32).to_bits();
    let mut invalid = false;
    for i in 0..pairs {
        let mut smallest = u32::MAX;
        let mut largest = 0u32;
        for tap in 0..9 {
            let v = weights[tap * pairs + i].abs().to_bits();
            smallest = smallest.min(if v == 0 { u32::MAX } else { v });
            largest = largest.max(v);
        }
        // A tap no larger than the maximum times f32::EPSILON can
        // disappear in both sums. For all allowed magnitudes, applying
        // that factor is exactly an exponent decrement of 23.
        invalid |=
            (largest > max) | (smallest < MIN) | (smallest <= largest.saturating_sub(23 << 23));
    }
    !invalid
}

// A selected filter owns one private slot. No graph kernel modifies it.
pub(super) fn selected(op: &Launch) -> bool {
    op.entry.starts_with("wino_") && op.buffers.len() >= 4 && op.params.len() == 6
}

pub(super) fn owns(op: &Launch, slot: usize, size: usize) -> bool {
    selected(op)
        && op.buffers[1] == slot
        && op.params[3] as usize * op.params[4] as usize == size / 16
}

pub(super) fn upload(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    function: &cudarc::driver::CudaFunction,
    weights: &[f32],
    size: usize,
) -> crate::Result<cudarc::driver::CudaSlice<f32>> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let pairs = size / 16;
    anyhow::ensure!(
        pairs > 0
            && size <= crate::backend::MAX_ELEMENTS
            && size == 16 * pairs
            && weights.len() == 9 * pairs,
        "invalid CUDA filter capacity"
    );
    // SAFETY: only the following upload and transform access the uninitialized
    // storage. On either submission error the allocation is discarded.
    let mut buffer = unsafe { stream.alloc::<f32>(size)? };
    stream.memcpy_htod(weights, &mut buffer)?;
    let pairs = pairs as u32;
    let launch = LaunchConfig {
        grid_dim: (pairs.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: the checked ABI reads the nine uploaded planes and writes
    // all sixteen in place on the same stream before any use by the graph.
    unsafe {
        stream
            .launch_builder(function)
            .arg(&mut buffer)
            .arg(&pairs)
            .launch(launch)?;
    }
    Ok(buffer)
}

#[cfg(test)]
fn expand(weights: &mut Vec<f32>, pairs: usize, k: u32) -> bool {
    if !valid(weights, pairs, k) {
        return false;
    }

    // Read all nine taps of one channel pair before replacing them.
    // Each plane retains the original contiguous [input, output] order.
    weights.resize(16 * pairs, 0.);
    for i in 0..pairs {
        let rows: [[f64; 4]; 3] = std::array::from_fn(|r| {
            transform(std::array::from_fn(|c| {
                f64::from(weights[(r * 3 + c) * pairs + i])
            }))
        });
        for x in 0..4 {
            let column = transform([rows[0][x], rows[1][x], rows[2][x]]);
            for (y, value) in column.into_iter().enumerate() {
                weights[(y * 4 + x) * pairs + i] = (value / 16_384.) as f32;
            }
        }
    }
    true
}

// Only imported plans own their filters. Retained outputs count as uses.
#[cfg(test)]
pub(super) fn pack(uses: &[usize], plan: &mut Plan, launches: &mut [Launch]) {
    pack_limit(uses, plan, launches, FILTER_BUDGET, None);
}

pub(super) fn pack_batch(
    uses: &[usize],
    plan: &mut Plan,
    launches: &mut [Launch],
    batch: &super::batch::Compile<'_, '_>,
) {
    pack_limit(uses, plan, launches, FILTER_BUDGET, Some(batch));
}

fn candidate(op: &Launch) -> Option<[u32; 6]> {
    if !matches!(
        op.entry,
        "conv"
            | "conv_tiled"
            | "conv_pipeline"
            | "conv_pipeline_narrow"
            | "conv_fast3"
            | "conv_spatial_split"
    ) {
        return None;
    }
    let &[pixels, h, w, k, oh, ow, n, 3, 3, 1, 1, 1, 1, 1, kind] = op.params.as_slice() else {
        return None;
    };
    (h >= 2 && w >= 2 && (oh, ow) == (h, w) && k.is_multiple_of(8) && n.is_multiple_of(16))
        .then_some([pixels, h, w, k, n, kind])
}

fn pack_limit(
    uses: &[usize],
    plan: &mut Plan,
    launches: &mut [Launch],
    mut remaining: usize,
    batch: Option<&super::batch::Compile<'_, '_>>,
) {
    // This upper bound only inspects shapes. Read each filter at most once.
    let fits = launches
        .iter()
        .filter_map(candidate)
        .try_fold(remaining / 16, |free, [_, _, _, k, n, _]| {
            free.checked_sub(k as usize * n as usize)
        })
        .is_some();
    let mut assign = |op: &mut Launch| {
        let Some([pixels, h, w, k, n, kind]) = candidate(op) else {
            return;
        };
        let pairs = k as usize * n as usize;
        let id = op.buffers[1];
        if pairs > remaining / 16
            || uses[id] != 1
            || plan.slots[op.buffers[2]]
                .initial
                .as_deref()
                .is_none_or(|bias| {
                    bias.iter()
                        .any(|v| !v.is_finite() || v.to_bits() == (-0.0f32).to_bits())
                })
        {
            return;
        }
        let slot = &mut plan.slots[id];
        let Some(weights) = &slot.initial else {
            return;
        };
        if slot.size != 9 * pairs {
            return;
        }
        if weights.is_empty() {
            if !batch.is_some_and(|b| b.filter(id, k as usize, n as usize)) {
                return;
            }
        } else if weights.len() != slot.size || !valid(weights, pairs, k) {
            return;
        }
        // Device capacity only. The original host vector stays nine planes.
        slot.size = 16 * pairs;
        remaining -= slot.size;
        let tiles = pixels / (h * w) * h.div_ceil(2) * w.div_ceil(2);
        let (entry, width) = if k.is_multiple_of(32)
            && n.is_multiple_of(64)
            && tiles.div_ceil(8) * (n / 64) >= 128
        {
            ("wino_wide", 64)
        } else if k.is_multiple_of(16) && n.is_multiple_of(32) {
            ("wino_fused", 32)
        } else {
            ("wino_short", 16)
        };
        op.entry = entry;
        op.blocks = tiles.div_ceil(8) * (n / width);
        op.threads = 4 * width;
        op.params.clear();
        op.params.extend([tiles, h, w, k, n, kind]);
    };
    if fits {
        launches.iter_mut().for_each(assign);
    } else {
        // Each transformed pair costs sixteen words. Prefer the filters
        // reused by the most output pixels, in original order on ties.
        let mut order: Vec<_> = launches
            .iter_mut()
            .enumerate()
            .filter(|(_, op)| candidate(op).is_some())
            .collect();
        order.sort_unstable_by_key(|(i, op)| (std::cmp::Reverse(op.params[0]), *i));
        for (_, op) in order {
            assign(op);
        }
    }
}

// A four-tile block needs twice as many input channels per step. It
// exposes more parallel work on short grids, but reloads the filters
// twice as often. Keep eight tiles when a large grid can amortize those
// loads over a longer reduction.
pub(super) fn tune(op: &mut Launch, processors: u32) {
    let &[tiles, _, w, k, n, _] = op.params.as_slice() else {
        return;
    };
    // An expansion can reuse the same input across two filter panels
    // if at least eight blocks per processor remain.
    let dual = op.entry == "wino_fused"
        && n.is_multiple_of(64)
        && k <= n / 2
        && op.blocks / 16 >= processors;
    // Pair horizontal neighbors only on a full grid. Each pair must
    // stay on one scanline, including at the right edge of odd images.
    let wide = matches!(op.entry, "wino_wide" | "wino_wide_add");
    let rows = tiles.div_ceil(16);
    let blocks = rows * n.div_ceil(32);
    // A wide filter panel already reuses the input across 64 channels.
    // Keep it unless each panel spans at least three waves of blocks.
    let enough_work = if wide {
        k.min(n) >= 320 && rows / 3 >= processors
    } else {
        k.min(n) >= 80 || (dual && k >= 48)
    };
    if enough_work
        && k.is_multiple_of(16)
        && w.div_ceil(2).is_multiple_of(2)
        && blocks / 4 >= processors
    {
        op.entry = if op.entry.ends_with("_add") {
            "wino_pairs_add"
        } else {
            "wino_pairs"
        };
        op.blocks = blocks;
        op.threads = 128;
        return;
    }
    if dual {
        op.entry = "wino_dual";
        op.blocks /= 2;
        return;
    }
    // A final half block can be cheaper than repeating the input transform
    // for every 16 channels. Only widen when enough blocks remain.
    if matches!(op.entry, "wino_short" | "wino_short_add")
        && k >= 48
        && k.is_multiple_of(16)
        && n >= 80
    {
        let blocks = tiles.div_ceil(8) * n.div_ceil(32);
        if blocks >= 4 * processors {
            op.entry = if op.entry == "wino_short" {
                "wino_fused"
            } else {
                "wino_fused_add"
            };
            op.blocks = blocks;
            op.threads = 128;
            return;
        }
    }
    let add = op.entry.ends_with("_add");
    if add && k.max(n) > 64 {
        return;
    }
    let width = match op.entry {
        // A wide block reuses these large filter panels across twice as
        // many tiles. Keep it when the grid can occupy the whole device.
        "wino_wide" if k >= 512 && n >= 512 && op.blocks >= processors => return,
        "wino_fused" | "wino_wide" | "wino_fused_add" | "wino_wide_add"
            if k.is_multiple_of(32)
                && (k <= 32 || tiles.div_ceil(8) * (n / 32) <= 5 * processors) =>
        {
            op.entry = if add { "wino_small_add" } else { "wino_small" };
            32
        }
        "wino_short" | "wino_short_add"
            if k.is_multiple_of(16) && (k <= 32 || op.blocks <= 3 * processors) =>
        {
            op.entry = if add {
                "wino_small_short_add"
            } else {
                "wino_small_short"
            };
            16
        }
        _ => return,
    };
    op.blocks = tiles.div_ceil(4) * (n / width);
    op.threads = 4 * width;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Activation, Backend, Conv, ImportedPlan, Op, Slot, Step},
        cpu::Cpu,
        cuda::{Cuda, schedule, storage},
    };

    const INPUT: [usize; 4] = [3, 5, 9, 48];
    const NARROW: [usize; 4] = [3, 7, 9, 24];

    fn data(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 43 % 193) as f32 - 96.) / 512.)
            .collect()
    }

    fn convolution(input: [usize; 4], channels: usize) -> Plan {
        let [batch, h, w, k] = input;
        let output = [batch, h, w, channels];
        let len = output.iter().product();
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let constant = |size| Slot {
            size,
            initial: Some(data(size)),
        };
        Plan {
            slots: vec![
                empty(input.iter().product()),
                constant(9 * k * channels),
                constant(channels),
                empty(len),
            ],
            input: 0,
            input_shape: input.to_vec(),
            outputs: vec![3],
            output_shapes: vec![output.to_vec()],
            steps: vec![Step {
                op: Op::Conv(Conv {
                    input,
                    output,
                    kernel: [3, 3],
                    stride: [1, 1],
                    pad: [1, 1],
                    groups: 1,
                    activation: Activation::Silu,
                }),
                src: vec![0, 1, 2],
                dst: 3,
                len,
            }],
        }
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn resize_shares_transformed_filters() -> Result<()> {
        crate::cuda::batch::check_shared([1, 4, 2].map(|b| convolution([b, 5, 9, 48], 64)))
    }

    #[test]
    fn strided_convolution_keeps_untransformed_taps() -> Result<()> {
        let mut p = convolution(INPUT, 64);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.stride = [2, 2];
        c.input = [3, 9, 17, 48];
        p.slots[0].size = c.input.iter().product();
        p.input_shape = c.input.to_vec();
        let mut p = storage::prepare(ImportedPlan(p))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        let entry = ops[0].entry;
        pack(&p.uses(), &mut p, &mut ops);
        assert_eq!(ops[0].entry, entry);
        assert_eq!(p.slots[ops[0].buffers[1]].size, 9 * 48 * 64);
        Ok(())
    }

    #[test]
    fn filter_planes_are_row_major_and_tiles_cover_odd_edges() -> Result<()> {
        let mut p = convolution(INPUT, 64);
        let weights = p.slots[1].initial.as_mut().unwrap();
        weights.fill(0.);
        // A single tap at the top right distinguishes a transposed transform.
        let pairs = 48 * 64;
        weights[2 * pairs + 13] = 4.;
        let mut p = storage::prepare(ImportedPlan(p))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        pack(&p.uses(), &mut p, &mut ops);
        assert_eq!(ops[0].entry, "wino_fused");
        assert_eq!(ops[0].params, [45, 5, 9, 48, 64, 1]);
        assert_eq!((ops[0].blocks, ops[0].threads), (12, 128));
        let slot = &p.slots[ops[0].buffers[1]];
        let mut weights = slot.initial.clone().unwrap();
        assert_eq!(weights.len(), 9 * pairs);
        assert_eq!(weights[2 * pairs + 13], 4.);
        assert_eq!(slot.size, 16 * pairs);
        assert!(owns(&ops[0], 1, slot.size));
        assert!(!owns(&ops[0], 2, slot.size));
        assert!(!owns(&ops[0], 1, 9 * pairs));
        crate::cuda::abi::verify(&[crate::cuda::KERNELS], &ops)?;
        assert!(expand(&mut weights, pairs, 48));
        for (i, &v) in weights.iter().enumerate() {
            let plane = i / pairs;
            let expected = if i % pairs == 13 {
                [2., 1., 1., 0.][plane / 4] * [0., 1., 1., 2.][plane % 4]
            } else {
                0.
            };
            assert_eq!(v * 16_384., expected);
        }
        Ok(())
    }

    #[test]
    fn narrow_filter_launch_covers_a_partial_tile_group() -> Result<()> {
        let mut p = storage::prepare(ImportedPlan(convolution(NARROW, 16)))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        pack(&p.uses(), &mut p, &mut ops);
        assert_eq!(ops[0].entry, "wino_short");
        assert_eq!(ops[0].params, [60, 7, 9, 24, 16, 1]);
        assert_eq!((ops[0].blocks, ops[0].threads), (8, 64));
        Ok(())
    }

    #[test]
    fn large_grid_can_share_input_tiles_between_more_filters() -> Result<()> {
        for (height, k, n, entry, width) in [
            (39, 96, 64, "wino_wide", 64),
            (5, 96, 64, "wino_fused", 32),
            (39, 48, 64, "wino_fused", 32),
            (39, 96, 96, "wino_fused", 32),
            (39, 16, 32, "wino_fused", 32),
        ] {
            let mut p = convolution([3, height, 35, k], n);
            let (mut ops, _) = schedule::lower(&p, &[])?;
            if n == 32 {
                assert_eq!(ops[0].entry, "conv_pipeline_narrow");
            }
            pack(&p.uses(), &mut p, &mut ops);
            assert_eq!(ops[0].entry, entry);
            let tiles = 3 * height.div_ceil(2) * 18;
            assert_eq!(ops[0].blocks as usize, tiles.div_ceil(8) * (n / width));
            assert_eq!(ops[0].threads as usize, 4 * width);
        }
        Ok(())
    }

    #[test]
    fn filter_budget_prioritizes_reuse_without_reordering_launches() -> Result<()> {
        let cost = 16 * 16 * 16;
        for (height, invalid, limit, chosen) in [
            (9, false, cost, [false, true]),
            (9, true, cost, [true, false]),
            (5, false, cost, [true, false]),
            (9, false, 2 * cost, [true, true]),
            (9, false, cost - 1, [false, false]),
        ] {
            let mut first = convolution([1, 5, 7, 16], 16);
            let mut second = convolution([1, height, 7, 16], 16);
            if invalid {
                second.slots[1].initial.as_mut().unwrap()[0] = f32::NAN;
            }
            let (mut ops, _) = schedule::lower(&first, &[])?;
            let (mut extra, _) = schedule::lower(&second, &[])?;
            for id in &mut extra[0].buffers {
                *id += first.slots.len();
            }
            let mut uses = first.uses();
            uses.extend(second.uses());
            first.slots.extend(second.slots);
            ops.extend(extra);
            pack_limit(&uses, &mut first, &mut ops, limit, None);
            for (i, op) in ops.iter().enumerate() {
                let id = 4 * i + 1;
                assert_eq!(op.buffers[1], id);
                assert_eq!(selected(op), chosen[i]);
                let slot = &first.slots[id];
                assert_eq!(slot.size, if chosen[i] { cost } else { 9 * 16 * 16 });
                assert_eq!(slot.initial.as_ref().unwrap().len(), 9 * 16 * 16);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn adjacent_tiles_match_single_tiles_with_spatial_and_channel_tails() -> Result<()> {
        use crate::{
            backend::Executable,
            cuda::{Program, fuse, load},
        };

        // Both dimensions are odd. Five input stages, a half output panel,
        // a final partial group and an incomplete band all occur together.
        let shape = [3, 123, 91, 80];
        let input = data(shape.iter().product());
        for add in [false, true] {
            let run = |paired| -> Result<_> {
                let mut p = convolution(shape, 80);
                if add {
                    p = with_residual(p);
                }
                let (uses, counts) = fuse::consumers(&p);
                let (mut ops, words) = schedule::lower(&p, &[])?;
                pack(&uses, &mut p, &mut ops);
                let mut ops = fuse::fuse(&counts, ops);
                assert_eq!(ops.len(), 1);
                if paired {
                    tune(&mut ops[0], 80);
                    assert_eq!(
                        ops[0].entry,
                        if add { "wino_pairs_add" } else { "wino_pairs" }
                    );
                }
                let bound = load()?;
                let mut program = Program::upload(&p, bound.device, ops, words, 0)?;
                let mut out = [Tensor::from_array((shape, vec![f32::NAN; input.len()]))?];
                program.run(&input, &mut out)?;
                Ok(out)
            };
            let [ordinary] = run(false)?;
            let [paired] = run(true)?;
            for (&a, &b) in ordinary.as_slice().iter().zip(paired.as_slice()) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn large_filters_keep_wide_tiles_only_on_a_full_grid() {
        for (k, n, processors, expected) in [
            (512, 512, 160, "wino_wide"),
            (512, 512, 161, "wino_small"),
            (480, 512, 160, "wino_small"),
            (512, 448, 140, "wino_small"),
            (576, 576, 96, "wino_wide"),
        ] {
            let mut op = Launch {
                entry: "wino_wide",
                blocks: 20 * (n / 64),
                threads: 256,
                buffers: vec![0, 1, 2, 3],
                params: vec![160, 16, 40, k, n, 0],
                layout: None,
            };
            tune(&mut op, processors);
            assert_eq!(op.entry, expected);
            let (tiles, width) = if expected == "wino_wide" {
                (8, 64)
            } else {
                (4, 32)
            };
            assert_eq!(
                (op.blocks, op.threads),
                ((160 / tiles) * (n / width), 4 * width)
            );
        }
    }

    #[test]
    fn tile_launches_cover_tail_tiles_and_respect_grid_limits() -> Result<()> {
        for (shape, n, processors, entry, blocks, threads) in [
            ([3, 63, 61, 48], 128, 93, "wino_dual", 744, 128),
            ([3, 63, 61, 48], 128, 94, "wino_fused", 1488, 128),
            ([3, 63, 61, 80], 128, 93, "wino_fused", 1488, 128),
            ([3, 63, 61, 48], 96, 60, "wino_fused", 1116, 128),
            ([3, 5, 5, 96], 32, 1, "wino_small", 7, 128),
            ([2, 5, 5, 48], 16, 1, "wino_small_short", 5, 64),
            ([3, 5, 9, 64], 32, 1, "wino_fused", 6, 128),
            ([3, 5, 9, 32], 32, 1, "wino_small", 12, 128),
            ([3, 5, 9, 48], 48, 6, "wino_small_short", 36, 64),
            ([3, 5, 9, 48], 48, 5, "wino_short", 18, 64),
            ([3, 37, 37, 96], 64, 55, "wino_small", 542, 128),
            ([3, 37, 37, 96], 64, 54, "wino_wide", 136, 256),
            ([3, 5, 5, 112], 32, 8, "wino_fused", 4, 128),
            ([2, 5, 5, 56], 16, 8, "wino_short", 3, 64),
            ([3, 5, 9, 80], 80, 4, "wino_fused", 18, 128),
            ([3, 5, 9, 80], 80, 5, "wino_short", 30, 64),
            ([3, 5, 9, 88], 80, 4, "wino_short", 30, 64),
            // Width 87 ends with eight real tiles in a partial block.
            // Width 85 would let a pair cross a row boundary.
            ([3, 123, 87, 80], 80, 384, "wino_pairs", 1536, 128),
            ([3, 123, 87, 80], 80, 385, "wino_fused", 3069, 128),
            ([3, 123, 79, 80], 80, 80, "wino_pairs", 1395, 128),
            ([3, 123, 85, 96], 96, 80, "wino_fused", 3000, 128),
            ([3, 123, 87, 88], 80, 80, "wino_short", 5115, 64),
            ([3, 123, 87, 320], 320, 170, "wino_pairs", 5120, 128),
            ([3, 123, 87, 320], 320, 171, "wino_wide", 5115, 256),
            ([3, 123, 87, 256], 320, 80, "wino_wide", 5115, 256),
            ([3, 123, 87, 320], 256, 80, "wino_wide", 4092, 256),
            ([3, 123, 87, 80], 192, 80, "wino_pairs", 3072, 128),
            ([3, 123, 87, 48], 192, 383, "wino_pairs", 3072, 128),
            ([3, 123, 87, 48], 192, 384, "wino_fused", 6138, 128),
            ([3, 123, 85, 48], 192, 80, "wino_dual", 3000, 128),
            ([3, 123, 87, 16], 192, 80, "wino_dual", 3069, 128),
        ] {
            let mut p = convolution(shape, n);
            let (mut ops, _) = schedule::lower(&p, &[])?;
            pack(&p.uses(), &mut p, &mut ops);
            let (ops, scratch) = crate::cuda::matrix::split(ops, p.slots.len(), processors);
            crate::cuda::abi::verify(&[crate::cuda::KERNELS], &ops)?;
            let op = &ops[0];
            assert_eq!((op.entry, op.blocks, op.threads), (entry, blocks, threads));
            assert_eq!(scratch, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn dual_panels_match_single_panels_across_odd_image_edges() -> Result<()> {
        // A partial final block, 2,148 paired blocks, and three input stages.
        let shape = [3, 107, 105, 48];
        let input = data(shape.iter().product());
        let run = |channels| -> Result<_> {
            let mut p = convolution(shape, channels);
            let w = p.slots[1].initial.as_mut().unwrap();
            for (dst, src) in w
                .chunks_exact_mut(channels)
                .zip(data(9 * 48 * 128).as_chunks::<128>().0)
            {
                dst[..128].copy_from_slice(src);
            }
            let mut out = [Tensor::from_array((
                p.output_shapes[0].clone(),
                vec![f32::NAN; p.slots[3].size],
            ))?];
            Cuda.compile_imported(ImportedPlan(p))?
                .run(&input, &mut out)?;
            let [result] = out;
            Ok(result)
        };
        let actual = run(128)?;
        let control = run(160)?; // An extra panel forces the single-panel kernel.
        for (a, b) in actual
            .as_slice()
            .as_chunks::<128>()
            .0
            .iter()
            .zip(control.as_slice().as_chunks::<160>().0)
        {
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite());
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn changed_tile_widths_match_full_groups_bit_for_bit() -> Result<()> {
        fn padded(rows: usize, width: usize, pitch: usize) -> Vec<f32> {
            let mut out = vec![0.; rows * pitch];
            let source = data(rows * width);
            for (dst, src) in out.chunks_exact_mut(pitch).zip(source.chunks_exact(width)) {
                dst[..width].copy_from_slice(src);
            }
            out
        }

        // Odd images end mid-group. The larger case also compares a
        // partial 32-channel block with the 16-channel path.
        for (batch, side, k, n, extra) in
            [(3, 5, 96, 32, 16), (2, 5, 48, 16, 8), (3, 65, 80, 80, 8)]
        {
            let pixels = batch * side * side;
            let run = |channels| -> Result<_> {
                let mut p = convolution([batch, side, side, channels], n);
                p.slots[1].initial = Some(padded(9, k * n, channels * n));
                let input = padded(pixels, k, channels);
                let target = ([batch, side, side, n], vec![f32::NAN; pixels * n]);
                let mut out = [Tensor::from_array(target)?];
                Cuda.compile_imported(ImportedPlan(p))?
                    .run(&input, &mut out)?;
                let [output] = out;
                Ok(output)
            };
            // Zero channels force the original eight-tile kernel while
            // preserving the input terms of each convolution.
            let small = run(k)?;
            let large = run(k + extra)?;
            for (a, b) in small.as_slice().iter().zip(large.as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        Ok(())
    }

    // Odd dimensions, partial final tile group, and a skip using the
    // original live input. The identical pair of strides means no broadcast.
    fn residual_graph(channels: usize) -> Plan {
        with_residual(convolution([3, 53, 45, channels], channels))
    }

    fn with_residual(mut p: Plan) -> Plan {
        let len = p.slots[3].size;
        p.slots.push(p.slots[3].clone());
        p.steps.push(Step {
            op: Op::Binary {
                kind: crate::backend::Binary::Add,
                shape: vec![len],
                a: vec![1],
                b: vec![1],
            },
            src: vec![0, 3],
            dst: 4,
            len,
        });
        p.outputs[0] = 4;
        p
    }

    #[test]
    fn only_a_private_activated_map_can_feed_a_full_residual() -> Result<()> {
        use crate::cuda::{KERNELS, abi, fuse, matrix};
        let lower = |mut p: Plan| -> Result<_> {
            let (uses, counts) = fuse::consumers(&p);
            let (mut ops, _) = schedule::lower(&p, &[])?;
            pack(&uses, &mut p, &mut ops);
            let (ops, _) = matrix::split(fuse::fuse(&counts, ops), p.slots.len(), 80);
            abi::verify(&[KERNELS], &ops)?;
            Ok(ops)
        };
        for (c, entry) in [
            (48, "wino_short_add"),
            (80, "wino_fused_add"),
            (96, "wino_fused_add"),
            (192, "wino_wide_add"),
        ] {
            let ops = lower(residual_graph(c))?;
            assert_eq!(ops.len(), 1);
            assert_eq!((ops[0].entry, ops[0].blocks), (entry, 699));
            assert_eq!(ops[0].buffers, [0, 1, 2, 0, 4]);
        }
        // 1,863 tiles leave three live tiles in the final four-tile group.
        for (c, entry, blocks) in [
            (16, "wino_small_short_add", 466),
            (32, "wino_small_add", 466),
            (64, "wino_wide_add", 233),
        ] {
            let ops = lower(residual_graph(c))?;
            assert_eq!(ops.len(), 1);
            assert_eq!((ops[0].entry, ops[0].blocks), (entry, blocks));
            assert_eq!(ops[0].buffers, [0, 1, 2, 0, 4]);
        }
        let mut retained = residual_graph(32);
        retained.outputs.push(3);
        retained.output_shapes.push(retained.input_shape.clone());
        assert_eq!(lower(retained)?[1].entry, "binary_rows");
        let mut reversed = residual_graph(48);
        reversed.steps[1].src.reverse();
        assert_eq!(lower(reversed)?[1].entry, "binary_rows");
        let mut broadcast = residual_graph(48);
        let Op::Binary { a, .. } = &mut broadcast.steps[1].op else {
            unreachable!()
        };
        a[0] = 0;
        assert_eq!(lower(broadcast)?[1].entry, "binary_rows");
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn residual_replay_matches_a_retained_activation_bit_for_bit() -> Result<()> {
        for c in [16, 32, 48, 64, 80, 96, 192] {
            let mut p = residual_graph(c);
            let len = p.slots[0].size;
            let make = || Tensor::from_array(([3, 53, 45, c], vec![f32::NAN; len]));
            let (mut expected, mut actual) = ([make()?, make()?], [make()?]);
            let mut fused = Cuda.compile_imported(ImportedPlan(p.clone()))?;
            p.outputs.push(3);
            p.output_shapes.push(p.input_shape.clone());
            let mut separate = Cuda.compile_imported(ImportedPlan(p))?;
            let mut input = data(len);
            for _ in 0..2 {
                separate.run(&input, &mut expected)?;
                fused.run(&input, &mut actual)?;
                for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                input.reverse();
            }
        }
        Ok(())
    }

    #[test]
    fn filter_transform_preserves_cancellation_residue() {
        // In FP32 the outer taps sum to the negated center tap after rounding.
        for (stride, plane) in [(1, 1), (3, 4)] {
            let mut weights = vec![0.; 9];
            weights[0] = 1.;
            weights[stride] = -(1. + 2. * f32::EPSILON);
            weights[2 * stride] = 1.5 * f32::EPSILON;
            assert!(expand(&mut weights, 1, 8));
            assert_eq!(weights[plane] * 16_384., -0.25 * f32::EPSILON);
        }
    }

    #[test]
    fn filter_scan_checks_exact_boundaries_and_partial_vectors() {
        const PAIRS: usize = 521;
        let mut weights = vec![-0.; PAIRS * 9];
        let min = f32::from_bits((127 - 80) << 23);
        for k in [128, 320, 640] {
            let max = 448. / k as f32;
            let threshold = max * f32::EPSILON;
            for i in [0, 3, 511, PAIRS - 1] {
                for (a, b, good) in [
                    (0., -0., true),
                    (min, 0., true),
                    (-min.next_down(), 0., false),
                    (-max, 0., true),
                    (max.next_up(), 0., false),
                    (max, threshold.next_down(), false),
                    (max, -threshold, false),
                    (max, threshold.next_up(), true),
                    (f32::NEG_INFINITY, 0., false),
                    (0., f32::NAN, false),
                ] {
                    weights[i] = a;
                    weights[8 * PAIRS + i] = b;
                    assert_eq!(valid_taps(&weights, PAIRS, k), good);
                    assert_eq!(valid(&weights, PAIRS, k), good);
                }
                weights[i] = 0.;
                weights[8 * PAIRS + i] = 0.;
            }
        }
    }

    #[test]
    fn small_taps_must_survive_the_filter_transform() {
        let mut weights = vec![0.; 9 * 2];
        let tiny = 2.0_f32.powi(-30);
        weights[4 * 2] = tiny;
        weights[5 * 2] = 1.;
        let original = weights.clone();
        assert!(!expand(&mut weights, 2, 8));
        assert_eq!(weights, original);
        // Independent channel pairs can safely have different scales.
        weights[5 * 2] = 0.;
        weights[5 * 2 + 1] = 1.;
        assert!(expand(&mut weights, 2, 8));
    }

    #[test]
    fn unsafe_or_shared_filters_keep_the_original_launch() -> Result<()> {
        for (id, value) in [
            (1, f32::NAN),
            (1, f32::MAX),
            (1, f32::MIN_POSITIVE),
            (2, -0.),
            (0, 0.),
        ] {
            let mut p = convolution(INPUT, 64);
            if id == 0 {
                p.outputs.push(1);
                p.output_shapes.push(vec![3, 3, 48, 64]);
            } else {
                *p.slots[id].initial.as_mut().unwrap().last_mut().unwrap() = value;
            }
            let mut p = storage::prepare(ImportedPlan(p))?;
            let (mut ops, _) = schedule::lower(&p, &[])?;
            let entry = ops[0].entry;
            pack(&p.uses(), &mut p, &mut ops);
            assert_eq!(ops[0].entry, entry);
            assert!(!selected(&ops[0]));
            assert_eq!(p.slots[ops[0].buffers[1]].size, 9 * 48 * 64);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn odd_sizes_and_partial_tiles_match_cpu() -> Result<()> {
        for (shape, channels) in [
            (INPUT, 64),
            (NARROW, 16),
            ([3, 5, 11, 32], 48),
            ([3, 39, 35, 96], 64),
            ([3, 39, 35, 64], 256),
            ([2, 27, 25, 32], 192),
        ] {
            let plan = convolution(shape, channels);
            let output = plan.output_shapes[0].clone();
            let len = output.iter().product();
            let mut cpu = Cpu { threads: 1 }.compile(&plan)?;
            let mut cuda = Cuda.compile_imported(ImportedPlan(plan))?;
            let mut expected = [Tensor::from_array((output.clone(), vec![0.; len]))?];
            let mut actual = [Tensor::from_array((output, vec![f32::NAN; len]))?];
            let input = data(shape.iter().product());
            cpu.run(&input, &mut expected)?;
            cuda.run(&input, &mut actual)?;
            for (&x, &y) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                assert!(
                    (x - y).abs() <= 2e-5 * (1. + x.abs()),
                    "{shape:?} to {channels} channels, CPU {x}, CUDA {y}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn device_filter_expansion_matches_cpu_bits() -> Result<()> {
        use crate::cuda::{KERNELS, abi, load, synchronized};
        let mut p = convolution(NARROW, 16);
        let pairs = 24 * 16;
        // Partial final block and cancellation in each axis.
        let weights = p.slots[1].initial.as_mut().unwrap();
        for (i, stride) in [(0, 1), (1, 3)] {
            weights[i] = 1.;
            weights[i + stride * pairs] = -(1. + 2. * f32::EPSILON);
            weights[i + 2 * stride * pairs] = 1.5 * f32::EPSILON;
        }
        let mut expected = weights.clone();
        assert!(expand(&mut expected, pairs, 24));
        let (mut ops, _) = schedule::lower(&p, &[])?;
        pack(&p.uses(), &mut p, &mut ops);
        assert!(selected(&ops[0]));
        abi::verify(&[KERNELS], &ops)?;
        let bound = load()?;
        let kernel = bound.device.module.load_function("wino_expand")?;
        let stream = bound.device.ctx.new_stream()?;
        let mut actual = vec![0.; expected.len()];
        synchronized(&stream, || {
            let slot = &p.slots[1];
            let buffer = upload(
                &stream,
                &kernel,
                slot.initial.as_deref().unwrap(),
                slot.size,
            )?;
            stream.memcpy_dtoh(&buffer, &mut actual)?;
            Ok(())
        })?;
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    }
}
