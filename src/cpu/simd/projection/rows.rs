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
vectorized! {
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
}

vectorized! {
    unsafe fn retained_packed<const INPUT: bool, const OUTPUT: bool, const WORDS: usize>(
        tiles: &RowMap,
        k: usize,
        n: usize,
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
    ) {
        // Six rows keep both weight panels and all 24 sums in registers.
        // Use a single panel on shorter ranges to expose more parallel work.
        // SAFETY: retained checked all spans. A second 32-column panel
        // is present in every band only if n is divisible by 64.
        unsafe {
            if v::NARROW {
                retained_tiles::<INPUT, OUTPUT, WORDS, 3, 2>(tiles, k, n, x, weights, dst);
            } else if tiles.count >= 256 && k >= 512 && n.is_multiple_of(64) {
                retained_tiles::<INPUT, OUTPUT, WORDS, 6, 4>(tiles, k, n, x, weights, dst);
            } else {
                retained_tiles::<INPUT, OUTPUT, WORDS, 8, 2>(tiles, k, n, x, weights, dst);
            }
        }
    }
}

vectorized! {
    #[inline]
    unsafe fn retained_tiles<
        const INPUT: bool,
        const OUTPUT: bool,
        const WORDS: usize,
        const R: usize,
        const C: usize,
    >(
        tiles: &RowMap,
        k: usize,
        n: usize,
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
    ) {
        const {
            assert!(C == 2 || C == 4);
        }
        let count = tiles.count;
        let active = &tiles.active;
        let output = Output(dst.as_mut_ptr());
        let bands = n / (C * 16);
        let groups = count.div_ceil(R);
        let parts = if count >= 128 { 2 } else { 1 };
        tile_tasks(bands * parts, &|task| {
            let band = task % bands;
            let part = task / bands;
            let first = (part * groups / parts * R).min(count);
            let last = ((part + 1) * groups / parts * R).min(count);
            // SAFETY: Each task owns disjoint columns of runs first..last.
            // The last expansion ends at active[last], exclusive. Compact
            // layouts read and write only the first count rows.
            unsafe {
                let lo = weights.as_ptr().add(band * (C / 2) * k * WORDS);
                let col = output.ptr().add(band * C * 16);
                let row = |i: usize| if OUTPUT { i } else { usize::from(active[i]) };
                for pos in (first..last).step_by(R) {
                    let live = (last - pos).min(R);
                    // Only unused tail vectors repeat the final input.
                    let rows: [_; R] = std::array::from_fn(|r| {
                        let i = pos + r.min(live - 1);
                        x.as_ptr()
                            .add((if INPUT { i } else { usize::from(active[i]) }) * k)
                    });

                    let mut acc = [[v::zero(); C]; R];
                    for t in 0..k {
                        let [a, b] = load::<WORDS>(lo.add(t * WORDS));
                        let [c, d] = if C == 4 {
                            load::<WORDS>(lo.add((k + t) * WORDS))
                        } else {
                            [a, b]
                        };
                        let w = [a, b, c, d];
                        for (r, values) in acc.iter_mut().enumerate() {
                            let f = v::splat(*rows[r].add(t));
                            for j in 0..C {
                                values[j] = v::fmadd(f, w[j], values[j]);
                            }
                        }
                    }
                    for (r, values) in acc.iter().take(live).enumerate() {
                        for i in row(pos + r)..row(pos + r + 1) {
                            let d = col.add(i * n);
                            for (j, &z) in values.iter().enumerate() {
                                v::store(d.add(j * 16), z);
                            }
                        }
                    }
                }
            }
        });
    }
}

// The two projections consume the same rows, the same hidden width,
// and one 32-column panel from each packed weight matrix.
vectorized! {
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
                v::mul(lhs, up)
            } else {
                v::mul(up, lhs)
            }
        });
    }
}

vectorized! {
    pub(in crate::cpu) fn swiglu(
        dims @ [_, _, n]: [usize; 3],
        [x, gate, up, a, b]: [&[f32]; 5],
        dst: &mut [f32],
    ) {
        assert!(a.len() >= n && b.len() >= n);
        product::<1>(None, dims, [x, gate, up], dst, |gate, up, col| {
            // SAFETY: a and b cover all n columns. The product visits
            // complete 16-element vectors and requires the required CPU features.
            unsafe {
                let value = v::add(gate, v::load(a.as_ptr().add(col)));
                let other = v::add(up, v::load(b.as_ptr().add(col)));
                // Keep the explicit sigmoid rounding before the two products.
                let scaled = v::mul(value, finish(value, Activation::Sigmoid));
                v::mul(scaled, other)
            }
        });
    }
}

vectorized! {
    fn product<const SLICES: usize>(
        selected: Option<&RowMap>,
        [m, k, n]: [usize; 3],
        [x, gate, up]: [&[f32]; 3],
        dst: &mut [f32],
        combine: impl Fn(Block, Block, usize) -> Block + Sync,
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
}

vectorized! {
    unsafe fn gate_panels<const G: usize, const U: usize, const SLICES: usize>(
        selected: Option<&RowMap>,
        [k, n]: [usize; 2],
        x: &[f32],
        gate: &[f32],
        up: &[f32],
        dst: &mut [f32],
        combine: impl Fn(Block, Block, usize) -> Block + Sync,
    ) {
        // Each row needs four accumulators plus the two pairs of weights.
        const R: usize = if v::NARROW { 2 } else { 6 };
        let items = dst.len() / n;
        let height = items.div_ceil(SLICES).next_multiple_of(R);
        let panels = n / 32;
        let output = Output(dst.as_mut_ptr());
        tile_tasks(panels * SLICES, &|task| {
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
                    let mut acc = [[v::zero(); 4]; R];
                    let p: [_; R] = std::array::from_fn(|r| {
                        let i = start + r.min(rows - 1);
                        let row = selected.map_or(i, |t| usize::from(t.active[i]));
                        x.as_ptr().add(row * k)
                    });
                    for j in 0..k {
                        let [g0, g1] = load::<G>(g.add(j * G));
                        let [u0, u1] = load::<U>(u.add(j * U));
                        for r in 0..R {
                            let a = v::splat(*p[r].add(j));
                            acc[r][0] = v::fmadd(a, g0, acc[r][0]);
                            acc[r][1] = v::fmadd(a, g1, acc[r][1]);
                            acc[r][2] = v::fmadd(a, u0, acc[r][2]);
                            acc[r][3] = v::fmadd(a, u1, acc[r][3]);
                        }
                    }
                    for (j, a) in acc.iter().take(rows).enumerate() {
                        let d = output.ptr().add((start + j) * n + panel * 32);
                        for i in 0..2 {
                            let z = combine(a[i], a[i + 2], panel * 32 + i * 16);
                            v::store(d.add(i * 16), z);
                        }
                    }
                }
            }
        })
    }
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
    if !v::enabled() {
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
    // SAFETY: SIMD detected. Each input and output covers the full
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
    if !v::enabled() {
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
    // SAFETY: SIMD detected. All rows and panels are complete.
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
    // SAFETY: SIMD detected. Each matrix has complete 32-column panels.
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

#[test]
fn paired_rows_cover_odd_depth_and_expand_to_the_next_worker_boundary() {
    if !v::enabled() {
        return;
    }
    for n in [256, 288] {
        check_packed_rows(n);
    }
}

#[cfg(test)]
fn check_packed_rows(n: usize) {
    let [m, k] = [384usize, 515];
    let mut x = (0..m * k)
        .map(|i| ((i * 37 + i / 7) % 131) as f32 * 0.017 - 1.)
        .collect::<Vec<_>>();
    for (first, end) in [(59, 95), (160, 199), (264, 319)] {
        for i in first + 1..end {
            x.copy_within(first * k..(first + 1) * k, i * k);
        }
    }
    let mut rows = RowMap::new(m);
    rows.scan(m, k, &x);
    assert_eq!(rows.count, 257);
    for (cut, boundary) in [(60, [59, 95]), (126, [160, 199]), (192, [264, 319])] {
        assert_eq!(&rows.active[cut - 1..=cut], &boundary);
    }
    let mut prefix = vec![f32::NAN; m * k];
    for (i, &id) in rows.active[..rows.count].iter().enumerate() {
        let src = usize::from(id) * k;
        prefix[i * k..(i + 1) * k].copy_from_slice(&x[src..src + k]);
    }
    for compact in [false, true] {
        let mut weights = (0..k * n)
            .map(|i| {
                let v = ((i * 19 + i / 11) % 71) as f32 * 0.013 - 0.4;
                if compact {
                    f32::from_bits(v.to_bits() & 0xffff0000)
                } else {
                    v
                }
            })
            .collect::<Vec<_>>();
        let range = pack::projection::<{ v::NARROW }>(&mut weights, k, n, k * n);
        let weights = &weights[range];
        assert_eq!(weights.len(), if compact { k * n / 2 } else { k * n });
        let mut reference = vec![f32::NAN; m * n];
        let mut actual = reference.clone();
        let same = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter()
                    .zip(b)
                    .all(|(&x, &y)| x.is_finite() && x.to_bits() == y.to_bits())
            );
        };
        // SAFETY: SIMD support was checked. The maps and both physical layouts
        // are built by the regular scanner and packer for these dimensions.
        unsafe {
            linear::<false>(Panels::Direct, [m, k, n], &x, weights, &mut reference);
            retained::<false, false>(&rows, [m, k, n], &x, weights, &mut actual);
            same(&actual, &reference);
            actual.fill(f32::NAN);
            retained::<true, false>(&rows, [m, k, n], &prefix, weights, &mut actual);
            same(&actual, &reference);
            for input_packed in [false, true] {
                actual.fill(f32::NAN);
                if input_packed {
                    retained::<true, true>(&rows, [m, k, n], &prefix, weights, &mut actual);
                } else {
                    retained::<false, true>(&rows, [m, k, n], &x, weights, &mut actual);
                }
                for (i, &id) in rows.active[..rows.count].iter().enumerate() {
                    let start = usize::from(id) * n;
                    same(&actual[i * n..(i + 1) * n], &reference[start..start + n]);
                }
                assert!(actual[rows.count * n..].iter().all(|v| v.is_nan()));
            }
        }
    }
}
