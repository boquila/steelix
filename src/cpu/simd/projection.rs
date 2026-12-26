use super::*;
mod rows;
pub(in crate::cpu) use rows::{RowMap, gate_pair, retained, swiglu};

// The only packed formats have either 16 or 32 storage words per row
// of a 32-column panel. Check once before specializing the inner loops.
pub(super) fn compact(k: usize, n: usize, weights: &[f32]) -> bool {
    let full = n
        .checked_next_multiple_of(32)
        .and_then(|v| v.checked_mul(k))
        .unwrap();
    assert!(weights.len() == full || weights.len() == full / 2);
    weights.len() == full / 2
}

// SAFETY: p points to WORDS readable f32 values, where WORDS is 16 or 32.
vectorized! {
    #[inline]
    pub(super) unsafe fn load<const WORDS: usize>(p: *const f32) -> [Block; 2] {
        const { assert!(WORDS == 16 || WORDS == 32) };
        unsafe {
            if WORDS == 16 {
                v::unpack_bfloat(p)
            } else {
                [v::load(p), v::load(p.add(16))]
            }
        }
    }
}

// Four 16-column passes replace a register-heavy 6x64 tile on AVX2
// and NEON. Distribute pairs of columns together to keep writes on
// separate cache lines. Each pass retains the original reduction order.
vectorized! {
    pub(super) unsafe fn columns<const WORDS: usize>(
        [m, k, n]: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
        finish: impl Fn(Block, usize, usize) -> Block + Sync,
    ) {
        let out = Output(dst.as_mut_ptr());
        let panels = n / 32;
        let slab = if panels < rayon::current_num_threads() {
            48
        } else {
            m
        };
        tile_tasks(panels * m.div_ceil(slab), &|task| {
            let panel = task % panels;
            let first = task / panels * slab;
            let end = m.min(first + slab);
            for half in [0, 16] {
                let col = panel * 32 + half;
                // SAFETY: task owns rows first..end and columns col..col+16;
                // inactive rows repeat the last input and are never stored.
                unsafe {
                    let w = weights.as_ptr().add(panel * k * WORDS);
                    for i in (first..end).step_by(6) {
                        let input =
                            std::array::from_fn(|r| x.as_ptr().add((i + r).min(end - 1) * k));
                        let mut sums = [v::zero(); 6];
                        column(&mut sums, input, k, |t| {
                            let ptr = w.add(t * WORDS);
                            if WORDS == 16 {
                                v::unpack_bfloat(ptr)[half / 16]
                            } else {
                                v::load(ptr.add(half))
                            }
                        });
                        for (r, &sum) in sums.iter().take(end - i).enumerate() {
                            let offset = (i + r) * n + col;
                            v::store(out.ptr().add(offset), finish(sum, col, offset));
                        }
                    }
                }
            }
        });
    }
}

// Only complete 48- or 64-column bands are assigned to a worker.
// Six rows use 18 or 24 accumulators and at most four weight vectors.
// Keep the post-op outside the K loop and store each result once.
vectorized! {
    pub(super) unsafe fn whole<const V: usize>(
        [m, k, n]: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
        finish: impl Fn(Block, usize, usize) -> Block + Sync,
    ) {
        const { assert!(V == 3 || V == 4) };
        let width = V * 16;
        assert!(n.is_multiple_of(width));
        let out = Output(dst.as_mut_ptr());
        tile_tasks(n / width, &|band| {
            let col = band * width;
            // SAFETY: project verified complete FP32 panels and m rows of x and dst.
            // Each task writes just its own columns, including in the short
            // final tile. Only inactive accumulators repeat a source row.
            unsafe {
                // Every 16-lane vector is contained within one physical
                // 32-column panel, even when a 48-column band starts
                // mid-panel. Advancing by 32 visits its k rows in order.
                let ptr: [_; V] = std::array::from_fn(|v| {
                    let c = col + v * 16;
                    weights.as_ptr().add(c / 32 * k * 32 + c % 32)
                });
                for start in (0..m).step_by(6) {
                    let rows = (m - start).min(6);
                    let input: [_; 6] =
                        std::array::from_fn(|r| x.as_ptr().add((start + r.min(rows - 1)) * k));
                    let mut acc = [[v::zero(); V]; 6];
                    for t in 0..k {
                        let w: [_; V] = std::array::from_fn(|v| v::load(ptr[v].add(t * 32)));
                        for (r, row) in acc.iter_mut().enumerate() {
                            let scalar = v::splat(*input[r].add(t));
                            for j in 0..V {
                                row[j] = v::fmadd(scalar, w[j], row[j]);
                            }
                        }
                    }
                    for (r, row) in acc.iter().take(rows).enumerate() {
                        for (j, &z) in row.iter().enumerate() {
                            let column = col + j * 16;
                            let offset = (start + r) * n + column;
                            v::store(out.ptr().add(offset), finish(z, column, offset));
                        }
                    }
                }
            }
        });
    }
}

// For wide projections, a complete weight panel can exceed the private
// cache. Visit consecutive panels together in strips of up to 32 KiB and reuse the same
// input rows across all panels. Accumulate in output storage, in K order.
vectorized! {
    pub(super) unsafe fn blocked<const PANELS: usize, const WORDS: usize>(
        m: usize,
        k: usize,
        n: usize,
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
    ) {
        const STRIP: usize = 256;
        let out = Output(dst.as_mut_ptr());
        tile_tasks(n / (PANELS * 32), &|group| {
            let first = group * PANELS;
            for base in (0..k).step_by(STRIP) {
                let end = (base + STRIP).min(k);
                for panel in first..first + PANELS {
                    let b = &weights[panel * k * WORDS..(panel + 1) * k * WORDS];
                    let col = panel * 32;
                    // SAFETY: this worker owns these columns for all rows,
                    // including across strips. Each panel holds k full vectors
                    // of 32 weights and linear() checked both tensor lengths.
                    unsafe {
                        for i in (0..m).step_by(8) {
                            let rows = (m - i).min(8);
                            let a = x.as_ptr().add(i * k);
                            let d = out.ptr().add(i * n + col);
                            if rows <= 2 {
                                for j in 0..rows {
                                    strip::<1, WORDS>(
                                        a.add(j * k),
                                        b.as_ptr(),
                                        d.add(j * n),
                                        k,
                                        n,
                                        1,
                                        base..end,
                                    );
                                }
                            } else {
                                strip::<8, WORDS>(a, b.as_ptr(), d, k, n, rows, base..end);
                            }
                        }
                    }
                }
            }
        });
    }
}

vectorized! {
    #[inline]
    unsafe fn strip<const R: usize, const WORDS: usize>(
        x: *const f32,
        b: *const f32,
        dst: *mut f32,
        k: usize,
        n: usize,
        rows: usize,
        range: std::ops::Range<usize>,
    ) {
        let mut acc = [[v::zero(); 2]; R];
        // SAFETY: blocked() passes 1..=R valid rows and the strip never
        // crosses k. Replicate the last input for any unused accumulator.
        unsafe {
            if range.start != 0 {
                for (j, a) in acc.iter_mut().take(rows).enumerate() {
                    let p = dst.add(j * n);
                    a[0] = v::load(p);
                    a[1] = v::load(p.add(16));
                }
            }
            for t in range {
                let [w0, w1] = load::<WORDS>(b.add(t * WORDS));
                for (j, a) in acc.iter_mut().enumerate() {
                    let v = v::splat(*x.add(j.min(rows - 1) * k + t));
                    a[0] = v::fmadd(v, w0, a[0]);
                    a[1] = v::fmadd(v, w1, a[1]);
                }
            }
            for (j, a) in acc.iter().take(rows).enumerate() {
                let p = dst.add(j * n);
                v::store(p, a[0]);
                v::store(p.add(16), a[1]);
            }
        }
    }
}

// Split only when whole bands would leave workers idle.
// The cuts are multiples of six, so only the last slab has a row tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cpu) struct Slabs {
    count: u32,
    bounds: [u32; 5],
}

impl Slabs {
    // Each slab needs at least one 96-row block to amortize the split.
    pub(in crate::cpu) fn has_full_blocks(self) -> bool {
        self.bounds[self.count as usize] >= self.count * 96
    }

    pub(in crate::cpu) fn plan(m: usize, bands: usize, workers: usize) -> Option<Self> {
        let count = [1, 2, 4]
            .into_iter()
            .find(|&parts| (bands * parts).is_multiple_of(workers))?;
        // Keep the schedule compact. Every cut lies in 0..=m.
        let mut bounds = [u32::try_from(m).ok()?; 5];
        for (i, start) in bounds[..count].iter_mut().enumerate() {
            *start = ((m / 6 * i).div_ceil(count) * 6) as u32;
        }
        Some(Self {
            count: count as u32,
            bounds,
        })
    }
}

// A pair of existing 32-column panels forms one 64-column output band.
// Use six query rows so all 24 accumulators and four weight vectors can
// stay in registers. A depth of 128 touches at most 32 KiB of paired weights.
vectorized! {
    pub(super) unsafe fn paired<const WORDS: usize>(
        slabs: Slabs,
        [m, k, n]: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
        finish: impl Fn(Block, usize, usize) -> Block + Sync,
    ) {
        const DEPTH: usize = 128;
        let out = Output(dst.as_mut_ptr());
        let count = slabs.count as usize;
        assert_eq!(slabs.bounds[count] as usize, m);
        let bands = n / 64;
        tile_tasks(bands * count, &|task| {
            let index = task % bands;
            let slab = task / bands;
            let w = &weights[index * k * 2 * WORDS..(index + 1) * k * 2 * WORDS];
            let col = index * 64;
            let final_base = (k - 1) / DEPTH * DEPTH;
            let end = slabs.bounds[slab + 1] as usize;
            for start in (slabs.bounds[slab] as usize..end).step_by(96) {
                let last = (start + 96).min(end);
                // SAFETY: slabs partition 0..m without overlap. Each task
                // owns one slab of one band through the entire reduction.
                // Intermediate strips store unmodified partial sums.
                unsafe {
                    for base in (0..final_base).step_by(DEPTH) {
                        band::<WORDS>(
                            [k, n, col],
                            x,
                            w,
                            out.ptr(),
                            start..last,
                            base..base + DEPTH,
                            |z, _, _| z,
                        );
                    }
                    band::<WORDS>(
                        [k, n, col],
                        x,
                        w,
                        out.ptr(),
                        start..last,
                        final_base..k,
                        &finish,
                    );
                }
            }
        });
    }
}

vectorized! {
    #[inline]
    unsafe fn band<const WORDS: usize>(
        [k, n, col]: [usize; 3],
        x: &[f32],
        w: &[f32],
        dst: *mut f32,
        rows: std::ops::Range<usize>,
        depth: std::ops::Range<usize>,
        finish: impl Fn(Block, usize, usize) -> Block,
    ) {
        let full = rows.start + rows.len() / 6 * 6;
        // SAFETY: paired supplies complete rows, and the two panels cover
        // col..col+64. The short tail must not repeat a partial accumulation.
        unsafe {
            for i in (rows.start..full).step_by(6) {
                pair::<6, WORDS>(
                    x.as_ptr().add(i * k),
                    w.as_ptr(),
                    dst.add(i * n + col),
                    k,
                    n,
                    depth.clone(),
                    |z, r, j| finish(z, col + j, (i + r) * n + col + j),
                );
            }
            for i in full..rows.end {
                pair::<1, WORDS>(
                    x.as_ptr().add(i * k),
                    w.as_ptr(),
                    dst.add(i * n + col),
                    k,
                    n,
                    depth.clone(),
                    |z, _, j| finish(z, col + j, i * n + col + j),
                );
            }
        }
    }
}

vectorized! {
    #[inline]
    unsafe fn pair<const R: usize, const WORDS: usize>(
        x: *const f32,
        w: *const f32,
        dst: *mut f32,
        k: usize,
        n: usize,
        range: std::ops::Range<usize>,
        finish: impl Fn(Block, usize, usize) -> Block,
    ) {
        let mut acc = [[v::zero(); 4]; R];
        // SAFETY: paired supplies R full rows and two adjacent k-by-32 panels.
        unsafe {
            if range.start != 0 {
                for (r, row) in acc.iter_mut().enumerate() {
                    for (j, a) in row.iter_mut().enumerate() {
                        *a = v::load(dst.add(r * n + j * 16));
                    }
                }
            }
            let hi = w.add(k * WORDS);
            for t in range {
                let [a, b] = load::<WORDS>(w.add(t * WORDS));
                let [c, d] = load::<WORDS>(hi.add(t * WORDS));
                let values = [a, b, c, d];
                for (r, row) in acc.iter_mut().enumerate() {
                    let v = v::splat(*x.add(r * k + t));
                    for j in 0..4 {
                        row[j] = v::fmadd(v, values[j], row[j]);
                    }
                }
            }
            for (r, row) in acc.iter().enumerate() {
                for (j, &a) in row.iter().enumerate() {
                    v::store(dst.add(r * n + j * 16), finish(a, r, j * 16));
                }
            }
        }
    }
}

#[test]
fn strips_match_unblocked_panels_for_full_and_partial_rows() {
    if !v::enabled() {
        return;
    }
    let (k, n) = (531, 256);
    let values = |length| {
        (0..length)
            .map(|i| (i % 29) as f32 * 0.075 - 1.)
            .collect::<Vec<_>>()
    };
    let w = values(k * n);
    for m in 8..=16 {
        let x = values(k * m);
        let mut reference = vec![0.; m * n];
        let mut actual = vec![f32::NAN; m * n];
        // SAFETY: the feature check above covers all linear variants.
        unsafe {
            linear::<false>(Panels::Direct, [m, k, n], &x, &w, &mut reference);
            blocked::<1, 32>(m, k, n, &x, &w, &mut actual);
            assert_eq!(actual, reference);
            actual.fill(f32::NAN);
            blocked::<4, 32>(m, k, n, &x, &w, &mut actual);
        }
        assert_eq!(actual, reference);
    }
}

#[test]
fn paired_panels_keep_k_order_and_all_row_tails() {
    if !v::enabled() {
        return;
    }
    let values = |length: usize| {
        (0..length)
            .map(|i| (i % 107) as f32 * 0.017 - 0.86)
            .collect::<Vec<_>>()
    };
    for (m, k, n) in [
        (1, 127, 64),
        (6, 128, 64),
        (13, 129, 128),
        (20, 257, 192),
        (27, 411, 256),
        (100, 511, 128),
        (197, 257, 192),
        (401, 129, 768),
        (389, 129, 640),
    ] {
        let workers = if n < 512 { 1 } else { 8 };
        let x = values((m + 3) * k);
        let weights = values(k * n);
        let mut reference = vec![0.; m * n];
        let mut actual = vec![f32::NAN; m * n];
        // SAFETY: all rows and both halves of each weight pair are present.
        unsafe {
            blocked::<1, 32>(m, k, n, &x, &weights, &mut reference);
            let slabs = Slabs::plan(m, n / 64, workers).unwrap();
            paired::<32>(slabs, [m, k, n], &x, &weights, &mut actual, |z, _, _| z);
        }
        assert!(
            actual
                .iter()
                .zip(reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn whole_bands_only_refine_unmasked_f32_direct_projections() {
    use Panels::*;
    let choose = |m, k, n, workers| {
        let Kernel::Projection(layout) =
            packed_projection(Kernel::Generic, [m, k, n], workers, false, k * n)
        else {
            unreachable!()
        };
        layout
    };
    assert_eq!(choose(127, 384, 384, 8), Direct);
    assert_eq!(choose(128, 384, 384, 8), Whole48);
    assert_eq!(choose(128, 512, 512, 8), Whole64);
    assert_eq!(choose(201, 384, 384, 8), Whole48);
    assert_eq!(choose(402, 384, 384, 8), Whole48);
    assert_eq!(choose(804, 1536, 384, 8), Whole48);
    assert_eq!(choose(1608, 384, 1536, 8), Whole64);
    assert_eq!(choose(804, 384, 384, 5), Direct);
    assert_eq!(choose(804, 384, 385, 8), Direct);
    assert_eq!(choose(804, 2049, 384, 8), Direct);
    assert_eq!(choose(804, 512, 32768, 8), Direct);
    assert_eq!(choose(384, 768, 256, 2), Strip32);
    for n in [768, 1024] {
        let expected = panels(804, 768, n, 8);
        assert!(matches!(expected, Paired(_)));
        assert_eq!(choose(804, 768, n, 8), expected);
        let fused = Kernel::Projected(post::Finish::Residual(true), expected);
        for words in [768 * n, 768 * n / 2] {
            // The fused plan already owns its row cuts. Do not select them again.
            let chosen = packed_projection(fused, [804, 768, n], 3, false, words);
            assert!(matches!(chosen, Kernel::Projected(_, p) if p == expected));
        }
    }
    let choose =
        |kernel, masked, words| packed_projection(kernel, [384, 384, 384], 8, masked, words);
    let full = 384 * 384;
    let sibling = Kernel::Compact(gate::Part::Next, Direct);
    assert!(matches!(
        choose(sibling, false, full),
        Kernel::Compact(gate::Part::Next, Whole48)
    ));
    assert!(matches!(
        choose(sibling, false, full / 2),
        Kernel::Compact(gate::Part::Next, Direct)
    ));
    assert!(matches!(
        choose(Kernel::Generic, true, full),
        Kernel::Compact(gate::Part::First, Direct)
    ));
    let fused = Kernel::Projected(post::Finish::Gelu(Map::Gelu), Direct);
    assert!(matches!(
        choose(fused, false, full),
        Kernel::Projected(_, Whole48)
    ));
    assert!(matches!(
        choose(fused, false, full / 2),
        Kernel::Projected(_, Direct)
    ));
}

#[test]
fn whole_bands_keep_k_order_and_finish_every_row_tail() {
    if !v::enabled() {
        return;
    }
    let values = |length: usize| {
        (0..length)
            .map(|i| (i * 37 % 127) as f32 * 0.013 - 0.75)
            .collect::<Vec<_>>()
    };
    // 192 columns include several 48-column bands starting halfway through a panel.
    for m in 6..12 {
        let (k, n) = (37, 192);
        let input = [
            values((m + 1) * k),
            values(k * n),
            values(n),
            values(m * n),
            values(n),
        ];
        let src = |i: usize| input[i].as_slice();
        let mut reference = vec![0.; m * n];
        let mut actual = vec![f32::NAN; m * n];
        for op in [post::Finish::Gelu(Map::Gelu), post::Finish::Residual(true)] {
            // SAFETY: SIMD support was checked. All routes have complete FP32 panels.
            unsafe {
                projected(op, Panels::Direct, [m, k, n], src, &mut reference);
                for layout in [Panels::Whole48, Panels::Whole64] {
                    actual.fill(f32::NAN);
                    projected(op, layout, [m, k, n], src, &mut actual);
                    assert!(
                        actual
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }
}
#[test]
fn plan_splits_only_when_workers_need_more_bands() {
    for (n, expected) in [(1024, 1), (768, 2), (640, 4)] {
        let first = (96 * expected).max(128);
        assert!(!matches!(panels(first - 1, 768, n, 8), Panels::Paired(_)));
        for m in first..=first + 37 {
            let Panels::Paired(slabs) = panels(m, 768, n, 8) else {
                panic!("expected paired panels")
            };
            assert_eq!(slabs.count as usize, expected);
            assert_eq!(slabs.bounds[0], 0);
            assert_eq!(slabs.bounds[expected] as usize, m);
            assert!(slabs.bounds[..expected].iter().all(|i| i.is_multiple_of(6)));
            assert!(
                slabs.bounds[..=expected]
                    .windows(2)
                    .all(|pair| pair[1] - pair[0] >= 96)
            );
        }
    }
    for (m, k, n) in [
        (191, 768, 768),
        (401, 767, 768),
        (401, 1536, 384),
        (401, 768, 576),
    ] {
        assert!(!matches!(panels(m, k, n, 8), Panels::Paired(_)));
    }
}

#[test]
fn paired_projection_finishes_only_after_the_last_strip() {
    if !v::enabled() {
        return;
    }
    let values = |length: usize| {
        (0..length)
            .map(|i| (i % 107) as f32 * 0.017 - 0.86)
            .collect::<Vec<_>>()
    };
    for (m, k, n) in [
        (7, 128, 64),
        (13, 129, 128),
        (97, 257, 192),
        (401, 129, 768),
        (389, 129, 640),
    ] {
        let workers = if n < 512 { 1 } else { 8 };
        let layout = Panels::Paired(Slabs::plan(m, n / 64, workers).unwrap());
        let input = [
            values((m + 3) * k),
            values(k * n),
            values(n),
            values(m * n),
            values(n).into_iter().map(|s| s * -0.5).collect(),
        ];
        let src = |i: usize| input[i].as_slice();
        let mut raw = vec![0.; m * n];
        // SAFETY: the CPU supports SIMD and all matrices have whole panel pairs.
        unsafe {
            linear::<false>(Panels::Strip32, [m, k, n], src(0), src(1), &mut raw);
        }
        use post::Finish::{Bias, Gelu, Residual};
        for op in [
            Bias { first: true },
            Bias { first: false },
            Gelu(Map::Gelu),
            Gelu(Map::ErfGelu),
            Residual(true),
            Residual(false),
        ] {
            let mut expected = vec![0.; m * n];
            let mut actual = vec![f32::NAN; m * n];
            unsafe {
                match op {
                    Bias { .. } => {
                        for (i, y) in expected.iter_mut().enumerate() {
                            *y = raw[i] + src(2)[i % n];
                        }
                    }
                    Gelu(kind) => map_rows::<true>(kind, &raw, src(2), &mut expected),
                    Residual(scaled) => {
                        post::residual(&raw, src(2), src(3), scaled.then(|| src(4)), &mut expected)
                    }
                }
                projected(op, layout, [m, k, n], src, &mut actual);
            }
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
