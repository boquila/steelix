use super::*;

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
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn load<const WORDS: usize>(p: *const f32) -> [__m512; 2] {
    const { assert!(WORDS == 16 || WORDS == 32) };
    unsafe {
        if WORDS == 16 {
            let bits = _mm512_loadu_si512(p.cast());
            [
                _mm512_castsi512_ps(_mm512_slli_epi32::<16>(bits)),
                _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(-65536))),
            ]
        } else {
            [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16))]
        }
    }
}

// For wide projections, a complete weight panel can exceed the private
// cache. Visit consecutive panels together in strips of up to 32 KiB and reuse the same
// input rows across all panels. Accumulate in output storage, in K order.
#[target_feature(enable = "avx512f")]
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
    (0..n / (PANELS * 32)).into_par_iter().for_each(|group| {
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

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn strip<const R: usize, const WORDS: usize>(
    x: *const f32,
    b: *const f32,
    dst: *mut f32,
    k: usize,
    n: usize,
    rows: usize,
    range: std::ops::Range<usize>,
) {
    let mut acc = [[_mm512_setzero_ps(); 2]; R];
    // SAFETY: blocked() passes 1..=R valid rows and the strip never
    // crosses k. Replicate the last input for any unused accumulator.
    unsafe {
        if range.start != 0 {
            for (j, a) in acc.iter_mut().take(rows).enumerate() {
                let p = dst.add(j * n);
                a[0] = _mm512_loadu_ps(p);
                a[1] = _mm512_loadu_ps(p.add(16));
            }
        }
        for t in range {
            let [w0, w1] = load::<WORDS>(b.add(t * WORDS));
            for (j, a) in acc.iter_mut().enumerate() {
                let v = _mm512_set1_ps(*x.add(j.min(rows - 1) * k + t));
                a[0] = _mm512_fmadd_ps(v, w0, a[0]);
                a[1] = _mm512_fmadd_ps(v, w1, a[1]);
            }
        }
        for (j, a) in acc.iter().take(rows).enumerate() {
            let p = dst.add(j * n);
            _mm512_storeu_ps(p, a[0]);
            _mm512_storeu_ps(p.add(16), a[1]);
        }
    }
}

// Split only when whole bands would leave workers idle. At 384 or more
// rows, even four slabs retain at least one full 96-row cache block each.
// The cuts are multiples of six, so only the last slab has a row tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cpu) struct Slabs {
    count: u32,
    bounds: [u32; 5],
}

impl Slabs {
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
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn paired<const WORDS: usize>(
    slabs: Slabs,
    [m, k, n]: [usize; 3],
    x: &[f32],
    weights: &[f32],
    dst: &mut [f32],
    finish: impl Fn(__m512, usize, usize) -> __m512 + Sync,
) {
    const DEPTH: usize = 128;
    let out = Output(dst.as_mut_ptr());
    let count = slabs.count as usize;
    assert_eq!(slabs.bounds[count] as usize, m);
    let bands = n / 64;
    (0..bands * count).into_par_iter().for_each(|task| {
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

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn band<const WORDS: usize>(
    [k, n, col]: [usize; 3],
    x: &[f32],
    w: &[f32],
    dst: *mut f32,
    rows: std::ops::Range<usize>,
    depth: std::ops::Range<usize>,
    finish: impl Fn(__m512, usize, usize) -> __m512,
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

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn pair<const R: usize, const WORDS: usize>(
    x: *const f32,
    w: *const f32,
    dst: *mut f32,
    k: usize,
    n: usize,
    range: std::ops::Range<usize>,
    finish: impl Fn(__m512, usize, usize) -> __m512,
) {
    let mut acc = [[_mm512_setzero_ps(); 4]; R];
    // SAFETY: paired supplies R full rows and two adjacent k-by-32 panels.
    unsafe {
        if range.start != 0 {
            for (r, row) in acc.iter_mut().enumerate() {
                for (j, a) in row.iter_mut().enumerate() {
                    *a = _mm512_loadu_ps(dst.add(r * n + j * 16));
                }
            }
        }
        let hi = w.add(k * WORDS);
        for t in range {
            let [a, b] = load::<WORDS>(w.add(t * WORDS));
            let [c, d] = load::<WORDS>(hi.add(t * WORDS));
            let values = [a, b, c, d];
            for (r, row) in acc.iter_mut().enumerate() {
                let v = _mm512_set1_ps(*x.add(r * k + t));
                for j in 0..4 {
                    row[j] = _mm512_fmadd_ps(v, values[j], row[j]);
                }
            }
        }
        for (r, row) in acc.iter().enumerate() {
            for (j, &a) in row.iter().enumerate() {
                _mm512_storeu_ps(dst.add(r * n + j * 16), finish(a, r, j * 16));
            }
        }
    }
}

// A constant projection maps identical input rows to identical output rows.
// Compare each complete eight-row tile against itself shifted by one row.
// A match means all eight rows equal the preceding row, bit for bit.
fn representatives(x: &[f32], k: usize, active: &mut [u16]) -> usize {
    // SAFETY: initialized f32 values have no padding. Read bytes so that
    // signed zeros and NaN payloads stay distinct, without copying the data.
    let bytes =
        unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), std::mem::size_of_val(x)) };
    let row = k * size_of::<f32>();
    let mut count = 1;
    active[0] = 0;
    for i in (8..x.len() / k).step_by(8) {
        let start = i * row;
        if bytes[start..][..8 * row] != bytes[start - row..][..8 * row] {
            active[count] = i as u16;
            count += 1;
        }
    }
    active[count] = (x.len() / k) as u16;
    count
}

pub(in crate::cpu) struct Tiles {
    active: [u16; 4096 / 8 + 1],
    count: usize,
}

impl Tiles {
    pub(in crate::cpu) fn select(m: usize, k: usize, x: &[f32]) -> Option<Self> {
        assert!((64..=4096).contains(&m) && m.is_multiple_of(8) && k >= 128);
        let mut active = [0; 4096 / 8 + 1];
        let count = representatives(&x[..m.checked_mul(k).unwrap()], k, &mut active);
        // Keep the normal scheduler unless at least one eighth of the work disappears.
        (count * 8 <= m - m / 8).then_some(Self { active, count })
    }

    pub(in crate::cpu) fn rows(&self) -> usize {
        self.count * 8
    }
}

// Read or write compact rows only for private edges of a proven row-wise chain.
// The full row count is also the sentinel following the last retained tile.
#[target_feature(enable = "avx512f")]
pub(in crate::cpu) fn retained<const INPUT: bool, const OUTPUT: bool>(
    tiles: &Tiles,
    [m, k, n]: [usize; 3],
    x: &[f32],
    weights: &[f32],
    dst: &mut [f32],
) {
    let active = &tiles.active;
    let count = tiles.count;
    assert!(
        usize::from(active[count]) == m
            && k >= 128
            && n >= 256
            && n.is_multiple_of(32)
            && x.len() >= m.checked_mul(k).unwrap()
            && dst.len() == m.checked_mul(n).unwrap()
    );

    // SAFETY: the checked dimensions and storage length cover every tile.
    unsafe {
        if compact(k, n, weights) {
            retained_packed::<INPUT, OUTPUT, 16>(tiles, k, n, x, weights, dst);
        } else {
            retained_packed::<INPUT, OUTPUT, 32>(tiles, k, n, x, weights, dst);
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn retained_packed<const INPUT: bool, const OUTPUT: bool, const WORDS: usize>(
    tiles: &Tiles,
    k: usize,
    n: usize,
    x: &[f32],
    weights: &[f32],
    dst: &mut [f32],
) {
    let active = &tiles.active;
    let count = tiles.count;
    let output = Output(dst.as_mut_ptr());
    weights
        .par_chunks_exact(k * WORDS)
        .enumerate()
        .for_each(|(panel, w)| {
            // SAFETY: every worker owns its columns for all rows, and every
            // retained tile spans eight complete rows. Each skipped interval
            // copies from the last row of the previous retained tile.
            unsafe {
                let col = output.ptr().add(panel * 32);
                for (tile, &i) in active[..count].iter().enumerate() {
                    let input = if INPUT { tile * 8 } else { usize::from(i) };
                    let output = if OUTPUT { tile * 8 } else { usize::from(i) };
                    strip::<8, WORDS>(
                        x.as_ptr().add(input * k),
                        w.as_ptr(),
                        col.add(output * n),
                        k,
                        n,
                        8,
                        0..k,
                    );
                }
                if OUTPUT {
                    return;
                }
                for pair in active[..=count].windows(2) {
                    let start = usize::from(pair[0]) + 8;
                    let end = usize::from(pair[1]);
                    if start < end {
                        let src = col.add((start - 1) * n);
                        let lo = _mm512_loadu_ps(src);
                        let hi = _mm512_loadu_ps(src.add(16));
                        for row in start..end {
                            let ptr = col.add(row * n);
                            _mm512_storeu_ps(ptr, lo);
                            _mm512_storeu_ps(ptr.add(16), hi);
                        }
                    }
                }
            }
        });
}

#[test]
fn repeated_tiles_require_equal_bits_in_every_channel() {
    let mut x = [0.; 64 * 3];
    let mut rows = [0; 9];
    x[15 * 3 + 2] = -0.;
    x[33 * 3 + 1] = f32::from_bits(1);
    x[40 * 3..].fill(f32::from_bits(0x7fc00000));
    x[56 * 3] = f32::from_bits(0x7fc00001);
    let n = representatives(&x, 3, &mut rows);
    assert_eq!(&rows[..=n], &[0, 8, 16, 32, 40, 56, 64]);
}

#[test]
fn repeated_projection_matches_dense_after_uneven_runs_and_slot_reuse() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let [m, k, n] = [256, 192, 256];
    let values = |n: usize| {
        (0..n)
            .map(|i| (i % 101) as f32 * 0.013 - 0.6)
            .collect::<Vec<_>>()
    };
    let mut x = values((m + 16) * k);
    let weights = values(n * k);
    let mut expected = vec![0.; m * n];
    let mut actual = vec![f32::NAN; m * n];
    // SAFETY: AVX-512 detected. Each input and output covers the full
    // matrix and the weight buffer consists of complete packed panels.
    unsafe {
        assert!(Tiles::select(m, k, &x).is_none());
        for (start, end) in [(7, 41), (63, 128), (183, 256)] {
            for i in start + 1..end {
                x.copy_within(start * k..(start + 1) * k, i * k);
            }
        }
        blocked::<1, 32>(m, k, n, &x, &weights, &mut expected);
        let tiles = Tiles::select(m, k, &x).unwrap();
        retained::<false, false>(&tiles, [m, k, n], &x, &weights, &mut actual);
        assert_eq!(actual, expected);
    }
}

#[test]
fn strips_match_unblocked_panels_for_full_and_partial_rows() {
    if !is_x86_feature_detected!("avx512f") {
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
            linear::<false>(Panels::Strip32, [m, k, n], &x, &w, &mut actual);
            assert_eq!(actual, reference);
            actual.fill(f32::NAN);
            linear::<false>(Panels::Strip128, [m, k, n], &x, &w, &mut actual);
        }
        assert_eq!(actual, reference);
    }
}

#[test]
fn paired_panels_keep_k_order_and_all_row_tails() {
    if !is_x86_feature_detected!("avx512f") {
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
fn plan_splits_only_when_workers_need_more_bands() {
    for (n, expected) in [(1024, 1), (768, 2), (640, 4)] {
        for m in 384..=421 {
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
        (383, 768, 768),
        (401, 767, 768),
        (401, 1536, 384),
        (401, 768, 576),
    ] {
        assert!(!matches!(panels(m, k, n, 8), Panels::Paired(_)));
    }
}

#[test]
fn paired_projection_finishes_only_after_the_last_strip() {
    if !is_x86_feature_detected!("avx512f") {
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
        // SAFETY: the CPU supports AVX-512 and all matrices have whole panel pairs.
        unsafe {
            linear::<false>(Panels::Strip32, [m, k, n], src(0), src(1), &mut raw);
        }
        use post::Finish::{Gelu, Residual};
        for op in [
            Gelu(Map::Gelu),
            Gelu(Map::ErfGelu),
            Residual(true),
            Residual(false),
        ] {
            let mut expected = vec![0.; m * n];
            let mut actual = vec![f32::NAN; m * n];
            unsafe {
                match op {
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
