//! Reuse exact runs of identical rows across private matrix products.
use super::*;

// Compare consecutive rows bit for bit. Retain the first row of each
// run, including singletons, and concatenate them into full compute tiles.
fn representatives(x: &[f32], k: usize, active: &mut [u16]) -> usize {
    // Signed zeros and different NaN payloads must stay distinct.
    let bytes: &[u8] = bytemuck::cast_slice(x);
    let row = k * size_of::<f32>();
    let mut count = 1;
    active[0] = 0;
    for i in 1..x.len() / k {
        let start = i * row;
        if bytes[start..][..row] != bytes[start - row..start] {
            active[count] = i as u16;
            count += 1;
        }
    }
    active[count] = (x.len() / k) as u16;
    count
}

pub(in crate::cpu) struct RowMap {
    active: Vec<u16>,
    count: usize,
}

impl RowMap {
    // All candidate row maps share one bounded allocation, chosen at load.
    pub(in crate::cpu) fn new(m: usize) -> Self {
        let active = if m == 0 { Vec::new() } else { vec![0; m + 1] };
        Self { active, count: 0 }
    }

    pub(in crate::cpu) fn scan(&mut self, m: usize, k: usize, x: &[f32]) {
        assert!(
            (64..=4096).contains(&m) && m.is_multiple_of(8) && k >= 128 && self.active.len() > m
        );
        let count = representatives(&x[..m.checked_mul(k).unwrap()], k, &mut self.active);
        // Keep the normal scheduler unless at least one eighth of the work disappears.
        self.count = if count.next_multiple_of(8) <= m - m / 8 {
            count
        } else {
            0
        };
    }

    pub(in crate::cpu) fn prefix(&self, len: usize, width: usize) -> usize {
        if self.count == 0 {
            len
        } else {
            self.count * width
        }
    }

    pub(in crate::cpu) fn count(&self) -> usize {
        self.count
    }
}

// Read or write compact rows only for private edges of a proven row-wise chain.
// The full row count is also the sentinel following the last retained row.
#[target_feature(enable = "avx512f")]
pub(in crate::cpu) fn retained<const INPUT: bool, const OUTPUT: bool>(
    tiles: &RowMap,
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
    tiles: &RowMap,
    k: usize,
    n: usize,
    x: &[f32],
    weights: &[f32],
    dst: &mut [f32],
) {
    let active = &tiles.active;
    let count = tiles.count;
    let output = Output(dst.as_mut_ptr());
    let panels = n / 32;
    // Give workers a second strip when there are at least 16 full
    // tiles. This shares the last few panels across more workers.
    let parts = if count >= 128 { 2 } else { 1 };
    let groups = count.div_ceil(8);
    assert!(groups > 0);
    (0..panels * parts).into_par_iter().for_each(|index| {
        let panel = index % panels;
        let part = index / panels;
        let first = (part * groups / parts * 8).min(count);
        let last = ((part + 1) * groups / parts * 8).min(count);
        let pitch = k * WORDS;
        let w = &weights[panel * pitch..][..pitch];
        // SAFETY: each task owns complete columns for a disjoint range
        // of runs. A tail repeats one valid input only for unused lanes.
        unsafe {
            let col = output.ptr().add(panel * 32);
            for (chunk, rows) in active[first..last].chunks(8).enumerate() {
                let pos = first + chunk * 8;
                let start = usize::from(rows[0]);
                // Consecutive runs use the same microkernel as dense matrices.
                if rows.len() == 8 && start + 7 == usize::from(rows[7]) {
                    strip::<8, WORDS>(
                        x.as_ptr().add((if INPUT { pos } else { start }) * k),
                        w.as_ptr(),
                        col.add((if OUTPUT { pos } else { start }) * n),
                        k,
                        n,
                        8,
                        0..k,
                    );
                    continue;
                }
                let input: [_; 8] = std::array::from_fn(|r| {
                    let row = r.min(rows.len() - 1);
                    x.as_ptr().add(
                        (if INPUT {
                            pos + row
                        } else {
                            usize::from(rows[row])
                        }) * k,
                    )
                });
                let mut acc = [[_mm512_setzero_ps(); 2]; 8];
                for t in 0..k {
                    let [a, b] = load::<WORDS>(w.as_ptr().add(t * WORDS));
                    for r in 0..8 {
                        let f = _mm512_set1_ps(*input[r].add(t));
                        acc[r][0] = _mm512_fmadd_ps(f, a, acc[r][0]);
                        acc[r][1] = _mm512_fmadd_ps(f, b, acc[r][1]);
                    }
                }
                for (r, &i) in rows.iter().enumerate() {
                    let ptr = col.add((if OUTPUT { pos + r } else { usize::from(i) }) * n);
                    _mm512_storeu_ps(ptr, acc[r][0]);
                    _mm512_storeu_ps(ptr.add(16), acc[r][1]);
                }
            }
            if OUTPUT {
                return;
            }
            // The final sentinel of this task is the first row owned by
            // the next task. Expand only rows before that boundary.
            for pair in active[first..=last].windows(2) {
                let start = usize::from(pair[0]) + 1;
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

// The two projections consume the same rows, the same hidden width,
// and one 32-column panel from each packed weight matrix.
#[target_feature(enable = "avx512f")]
pub(in crate::cpu) fn gate_pair(
    selected: &mut RowMap,
    [m, k, n]: [usize; 3],
    [x, gate, up]: [&[f32]; 3],
    gate_first: bool,
    dst: &mut [f32],
) {
    selected.scan(m, k, x);
    let selected = (selected.count() != 0).then_some(&*selected);
    product::<4>(selected, [m, k, n], [x, gate, up], dst, |gate, up, _| {
        let lhs = map_vector(Map::TanhGelu, gate);
        if gate_first {
            _mm512_mul_ps(lhs, up)
        } else {
            _mm512_mul_ps(up, lhs)
        }
    });
}

#[target_feature(enable = "avx512f")]
pub(in crate::cpu) fn swiglu(
    dims @ [_, _, n]: [usize; 3],
    [x, gate, up, a, b]: [&[f32]; 5],
    dst: &mut [f32],
) {
    assert!(a.len() >= n && b.len() >= n);
    product::<1>(None, dims, [x, gate, up], dst, |gate, up, col| {
        // SAFETY: a and b cover all n columns. The product visits
        // complete 16-element vectors and requires AVX-512F.
        unsafe {
            let value = _mm512_add_ps(gate, _mm512_loadu_ps(a.as_ptr().add(col)));
            let other = _mm512_add_ps(up, _mm512_loadu_ps(b.as_ptr().add(col)));
            // Keep the explicit sigmoid rounding before the two products.
            let scaled = _mm512_mul_ps(value, finish(value, Activation::Sigmoid));
            _mm512_mul_ps(scaled, other)
        }
    });
}

#[target_feature(enable = "avx512f")]
fn product<const SLICES: usize>(
    selected: Option<&RowMap>,
    [m, k, n]: [usize; 3],
    [x, gate, up]: [&[f32]; 3],
    dst: &mut [f32],
    combine: impl Fn(__m512, __m512, usize) -> __m512 + Sync,
) {
    assert!(
        m > 0
            && k > 0
            && x.len() >= m.checked_mul(k).unwrap()
            && n >= 32
            && n.is_multiple_of(32)
            && dst.len() == m.checked_mul(n).unwrap()
    );
    let used = selected.map_or(m, RowMap::count);
    let slice = &mut dst[..used * n];
    // SAFETY: scan produced increasing row indices below m. The two
    // independent layout checks validate the complete weight buffers.
    unsafe {
        match (compact(k, n, gate), compact(k, n, up)) {
            (true, true) => {
                gate_panels::<16, 16, SLICES>(selected, [k, n], x, gate, up, slice, combine)
            }
            (false, false) => {
                gate_panels::<32, 32, SLICES>(selected, [k, n], x, gate, up, slice, combine)
            }
            (true, false) => {
                gate_panels::<16, 32, SLICES>(selected, [k, n], x, gate, up, slice, combine)
            }
            (false, true) => {
                gate_panels::<32, 16, SLICES>(selected, [k, n], x, gate, up, slice, combine)
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn gate_panels<const G: usize, const U: usize, const SLICES: usize>(
    selected: Option<&RowMap>,
    [k, n]: [usize; 2],
    x: &[f32],
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
    combine: impl Fn(__m512, __m512, usize) -> __m512 + Sync,
) {
    const R: usize = 6;
    let items = dst.len() / n;
    let height = items.div_ceil(SLICES).next_multiple_of(R);
    let panels = n / 32;
    let output = Output(dst.as_mut_ptr());
    (0..panels * SLICES).into_par_iter().for_each(|task| {
        let panel = task % panels;
        let begin = task / panels * height;
        let end = items.min(begin + height);
        // SAFETY: Each task owns a strip of up to height rows of its panel.
        // Tails duplicate only a valid source pointer and store just the
        // live rows. All G/U words in the current K step fit their panels.
        unsafe {
            let g = gate.as_ptr().add(panel * k * G);
            let u = up.as_ptr().add(panel * k * U);
            for start in (begin..end).step_by(R) {
                let rows = (end - start).min(R);
                let mut acc = [[_mm512_setzero_ps(); 4]; R];
                let p: [_; R] = std::array::from_fn(|r| {
                    let i = start + r.min(rows - 1);
                    let row = selected.map_or(i, |t| usize::from(t.active[i]));
                    x.as_ptr().add(row * k)
                });
                for j in 0..k {
                    let [g0, g1] = load::<G>(g.add(j * G));
                    let [u0, u1] = load::<U>(u.add(j * U));
                    for r in 0..R {
                        let a = _mm512_set1_ps(*p[r].add(j));
                        acc[r][0] = _mm512_fmadd_ps(a, g0, acc[r][0]);
                        acc[r][1] = _mm512_fmadd_ps(a, g1, acc[r][1]);
                        acc[r][2] = _mm512_fmadd_ps(a, u0, acc[r][2]);
                        acc[r][3] = _mm512_fmadd_ps(a, u1, acc[r][3]);
                    }
                }
                for (j, a) in acc.iter().take(rows).enumerate() {
                    let d = output.ptr().add((start + j) * n + panel * 32);
                    for i in 0..2 {
                        let z = combine(a[i], a[i + 2], panel * 32 + i * 16);
                        _mm512_storeu_ps(d.add(i * 16), z);
                    }
                }
            }
        }
    })
}

#[test]
fn representatives_require_equal_bits_in_every_channel() {
    let mut x = [0.; 64 * 3];
    let mut rows = [0; 65];
    x[15 * 3 + 2] = -0.;
    x[33 * 3 + 1] = f32::from_bits(1);
    x[40 * 3..].fill(f32::from_bits(0x7fc00000));
    x[56 * 3] = f32::from_bits(0x7fc00001);
    let n = representatives(&x, 3, &mut rows);
    assert_eq!(&rows[..=n], &[0, 15, 16, 33, 34, 40, 56, 57, 64]);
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
        let mut tiles = RowMap::new(m);
        tiles.scan(m, k, &x);
        assert_eq!(tiles.count(), 0);
        for (start, end) in [(7, 41), (63, 128), (183, 256)] {
            for i in start + 1..end {
                x.copy_within(start * k..(start + 1) * k, i * k);
            }
        }
        blocked::<1, 32>(m, k, n, &x, &weights, &mut expected);
        tiles.scan(m, k, &x);
        assert_eq!(tiles.count(), 256 - (41 - 8) - (128 - 64) - (256 - 184));
        retained::<false, false>(&tiles, [m, k, n], &x, &weights, &mut actual);
        assert_eq!(actual, expected);
    }
}

#[test]
fn split_row_ranges_share_no_expanded_outputs() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let [m, k, n] = [512, 159, 288];
    let mut x = (0..m * k)
        .map(|i| (i % 193) as f32 * 0.001)
        .collect::<Vec<_>>();
    // Consecutive runs straddle an eight-row tile and both worker strips.
    for (first, end) in [(7, 13), (156, 224), (289, 367), (459, 512)] {
        for row in first + 1..end {
            x.copy_within(first * k..(first + 1) * k, row * k);
        }
    }
    let mut map = RowMap::new(m);
    map.scan(m, k, &x);
    assert_eq!(map.count(), m - 5 - 67 - 77 - 52);
    let cut = map.count().div_ceil(8) / 2 * 8;
    assert_eq!(&map.active[cut - 1..=cut], &[156, 224]);
    let weights = (0..n * k)
        .map(|i| (i % 109) as f32 * 0.005 - 0.2)
        .collect::<Vec<_>>();
    let mut expected = vec![0.0; m * n];
    let mut actual = vec![f32::NAN; m * n];
    // SAFETY: AVX-512 detected. All rows and panels are complete.
    unsafe {
        blocked::<1, 32>(m, k, n, &x, &weights, &mut expected);
        retained::<false, false>(&map, [m, k, n], &x, &weights, &mut actual);
    }
    let same =
        |a: &[f32], b: &[f32]| assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    same(&actual, &expected);

    // Check both the compact input and the final scatter across the same
    // worker boundary with two private projections and a gate.
    let mut hidden = vec![f32::NAN; m * n];
    let mut packed = vec![f32::NAN; m * n];
    let down = vec![0.125; n * n];
    // SAFETY: AVX-512 detected. Each matrix has complete 32-column panels.
    unsafe {
        super::super::map(Map::TanhGelu, &expected, &mut hidden);
        for (lhs, rhs) in hidden.iter_mut().zip(&expected) {
            *lhs *= rhs;
        }
        blocked::<1, 32>(m, n, n, &hidden, &down, &mut expected);
        gate_pair(
            &mut map,
            [m, k, n],
            [&x, &weights, &weights],
            true,
            &mut packed,
        );
        assert!(packed[map.count() * n..].iter().all(|v| v.is_nan()));
        actual.fill(f32::NAN);
        retained::<true, false>(&map, [m, n, n], &packed, &down, &mut actual);
    }
    same(&actual, &expected);
}
