//! Pack projection and convolution weights once at session creation.
use rayon::prelude::*;
use std::{mem::MaybeUninit, ops::Range};

const ROWS: usize = 32;
const WIDTH: usize = 32;
const TILE: usize = ROWS * WIDTH;

// Pair channels j and j+16. Each f32 is opaque storage for two upper
// halves, so the kernel recovers both vectors with one shift and one mask.
fn pair(row: &[f32]) -> [f32; 16] {
    let v = &row[..WIDTH];
    std::array::from_fn(|j| f32::from_bits((v[j].to_bits() >> 16) | v[j + 16].to_bits()))
}

fn compress_in_place(weights: &mut Vec<f32>) {
    // Compress towards the front so no write clobbers a future row.
    for i in 0..weights.len() / WIDTH {
        let v = pair(&weights[i * WIDTH..]);
        weights[i * 16..][..16].copy_from_slice(&v);
    }
    weights.truncate(weights.len() / 2);
    weights.shrink_to_fit();
}

pub(super) fn projection<const NARROW: bool>(
    weights: &mut Vec<f32>,
    k: usize,
    n: usize,
    capacity: usize,
) -> Range<usize> {
    // A single nonzero discarded bit requires the entire FP32 layout.
    // Reject ordinary weights before allocating a compact panel.
    let candidate = weights
        .iter()
        .take(WIDTH)
        .all(|x| x.to_bits() & 0xffff == 0);

    // Reuse the importer's alignment slack for medium-size FP32 panels.
    // Packing each filter into a fresh allocation can retain a second
    // copy of the weights across allocator arenas on threaded loaders.
    if NARROW
        && !candidate
        && (128 * 1024..crate::arena::LARGE_MATRIX).contains(&weights.len())
        && (128..=16 * 1024).contains(&n)
        && k >= 4 * ROWS
        && k.is_multiple_of(ROWS)
    {
        let start = weights.as_ptr().align_offset(64);
        if weights.capacity() >= capacity + start {
            in_place(weights, k, n, start);
            return start..start + capacity;
        }
    }

    // Limit temporary storage to a stripe of at most 32 MiB for large weights.
    // Reallocation would briefly require another complete matrix.
    if weights.len() >= crate::arena::LARGE_MATRIX
        && (1024..=256 * 1024).contains(&n)
        && k >= 4 * ROWS
        && k.is_multiple_of(ROWS)
        && weights.capacity() >= capacity
    {
        in_place(weights, k, n, 0);
        if candidate
            && weights
                .par_chunks(32 * 1024)
                .all(|c| c.iter().fold(0u32, |bits, x| bits | x.to_bits()) & 0xffff == 0)
        {
            compress_in_place(weights);
        }
        return 0..weights.len();
    }

    // Each worker checks the low bits while it packs its own columns.
    // The original weights remain intact if any column needs full precision.
    if candidate {
        let mut panels = vec![0.; capacity / 2];
        let exact = panels
            .par_chunks_exact_mut(16 * k)
            .with_min_len(2)
            .enumerate()
            .all(|(i, panel)| {
                let width = (n - i * WIDTH).min(WIDTH);
                let mut bits = [0u32; WIDTH];
                for (row, v) in panel.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let source = &weights[row * n + i * WIDTH..];
                    let mut padded = [0.; WIDTH];
                    let x = if width == WIDTH {
                        &source[..WIDTH]
                    } else {
                        padded[..width].copy_from_slice(&source[..width]);
                        &padded
                    };
                    for (seen, x) in bits.iter_mut().zip(x) {
                        *seen |= x.to_bits();
                    }
                    *v = pair(x);
                }
                bits.iter().all(|w| w & 0xffff == 0)
            });
        if exact {
            *weights = panels;
            return 0..weights.len();
        }
    }
    let (panels, range) = dense::<WIDTH>(weights, n);
    *weights = panels;
    range
}

// The input is row-major. Group each worker's columns together and pad
// the last panel so every repeated scan can load complete vectors.
pub(super) fn dense<const WIDTH: usize>(weights: &[f32], n: usize) -> (Vec<f32>, Range<usize>) {
    let panel_len = WIDTH.checked_mul(weights.len() / n).unwrap();
    let capacity = panel_len.checked_mul(n.div_ceil(WIDTH)).unwrap();
    // Align the first row so each 16-float load fits in one cache line.
    let mut panels = Vec::<f32>::with_capacity(capacity + crate::arena::WEIGHT_PADDING);
    let start = panels.as_ptr().align_offset(64);
    panels.resize(start, 0.);
    let dest = &mut panels.spare_capacity_mut()[..capacity];
    // Avoid splitting small filters into tiny tasks.
    dest.par_chunks_exact_mut(panel_len)
        .with_min_len((16384 / panel_len).max(2))
        .enumerate()
        .for_each(|(i, panel)| {
            let width = (n - i * WIDTH).min(WIDTH);
            for (row, v) in panel.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let start = row * n + i * WIDTH;
                if width == WIDTH {
                    v.write_copy_of_slice(&weights[start..start + WIDTH]);
                } else {
                    v[..width].write_copy_of_slice(&weights[start..start + width]);
                    v[width..].fill(MaybeUninit::new(0.));
                }
            }
        });
    // SAFETY: resize initialized the prefix. The remaining length is an
    // exact multiple of panel_len, and every row includes its tail padding.
    unsafe { panels.set_len(start + capacity) }
    (panels, start..start + capacity)
}

// Work in stripes so the second pass moves contiguous tiles instead of scalars.
fn in_place(weights: &mut Vec<f32>, k: usize, n: usize, offset: usize) {
    assert_eq!(weights.len(), k * n);
    assert!(k.is_multiple_of(ROWS));
    let panels = n.div_ceil(WIDTH);
    let groups = k / ROWS;
    let stripe = panels * TILE;
    weights.resize(offset + groups * stripe, 0.);
    let mut buffer = vec![0.; stripe];

    // Start at the end so padding a row cannot overwrite unread values.
    for group in (0..groups).rev() {
        let start = group * ROWS * n;
        buffer
            .par_chunks_exact_mut(TILE)
            .with_min_len(40)
            .enumerate()
            .for_each(|(i, panel)| {
                let count = WIDTH.min(n - i * WIDTH);
                for (r, columns) in panel.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                    let from = start + r * n + i * WIDTH;
                    columns[..count].copy_from_slice(&weights[from..from + count]);
                }
            });
        let first = offset + group * stripe;
        let dst = &mut weights[first..first + stripe];
        if stripe >= 256 * 1024 {
            super::copy(dst, &buffer);
        } else {
            dst.copy_from_slice(&buffer);
        }
    }

    // Transpose [groups, panels] to [panels, groups] by following each
    // permutation cycle once. Only the first tile needs temporary storage.
    let weights = &mut weights[offset..];
    let saved = &mut buffer[..TILE];
    let mut visited = vec![false; groups * panels];
    for start in 0..visited.len() {
        if visited[start] {
            continue;
        }
        let mut dest = start;
        saved.copy_from_slice(&weights[start * TILE..(start + 1) * TILE]);
        loop {
            visited[dest] = true;
            let source = (dest % groups) * panels + dest / groups;
            if source == start {
                break;
            }
            weights.copy_within(source * TILE..(source + 1) * TILE, dest * TILE);
            dest = source;
        }
        weights[dest * TILE..(dest + 1) * TILE].copy_from_slice(saved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_panels_are_aligned_and_pad_only_missing_channels() {
        fn check<const W: usize>() {
            let rows = 97;
            for n in [W + 1, 2 * W, 33 * W - 1] {
                let input: Vec<_> = (1..=rows * n).map(|i| i as f32).collect();
                let (data, range) = dense::<W>(&input, n);
                let packed = &data[range];
                assert_eq!(packed.as_ptr().align_offset(64), 0);
                assert_eq!(packed.len(), rows * n.next_multiple_of(W));
                for (i, panel) in packed.chunks_exact(W * rows).enumerate() {
                    for (src, dst) in input.chunks_exact(n).zip(panel.as_chunks::<W>().0) {
                        let live = &src[i * W..n.min((i + 1) * W)];
                        assert_eq!(&dst[..live.len()], live);
                        assert!(dst[live.len()..].iter().all(|v| v.to_bits() == 0));
                    }
                }
            }
        }
        check::<8>();
        check::<16>();
        check::<32>();
    }

    #[test]
    fn in_place_compression_keeps_padded_panels_bit_exact() {
        // Exercise the large-matrix path with a small stripe and partial
        // panels ending on either side of the 16-channel split.
        let k = 4 * ROWS;
        for n in [65usize, 81] {
            let padded = n.next_multiple_of(WIDTH);
            let mut weights = Vec::with_capacity(k * padded);
            weights.extend((0..k * n).map(|i| f32::from_bits((i as u32 * 40503) << 16)));
            let mut direct = weights.clone();
            assert_eq!(
                projection::<false>(&mut direct, k, n, k * padded),
                0..k * padded / 2
            );
            in_place(&mut weights, k, n, 0);
            compress_in_place(&mut weights);
            assert_eq!(weights.len(), k * padded / 2);
            assert_eq!(weights.len(), direct.len());
            for (a, b) in weights.iter().zip(direct) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn narrow_panels_keep_the_imported_allocation() {
        for (k, n) in [(512usize, 256usize), (320, 511), (1024, 257), (160, 8193)] {
            let capacity = k * n.next_multiple_of(WIDTH);
            let mut weights = Vec::with_capacity(crate::arena::weight_capacity(capacity));
            weights.extend((0..k * n).map(|i| i as f32 * 0.0031));
            let original = weights.as_ptr();
            let (expected, range) = dense::<WIDTH>(&weights, n);
            let packed = projection::<true>(&mut weights, k, n, capacity);
            assert_eq!(weights.as_ptr(), original);
            assert_eq!(weights[packed.clone()].as_ptr().align_offset(64), 0);
            assert_eq!(weights[packed], expected[range]);
        }
    }

    #[test]
    fn in_place_matches_direct_pack_and_preserves_partial_panels() {
        for groups in [1, 2, 3, 7, 16, 48] {
            for n in [32usize, 33, 63, 64, 96, 123, 128, 256, 269, 513] {
                let k = ROWS * groups;
                let padded = n.next_multiple_of(WIDTH);
                let mut weights = Vec::with_capacity(k * padded);
                weights.extend((0..k * n).map(|v| v as f32 + 1.));
                let base = weights.as_ptr();
                in_place(&mut weights, k, n, 0);
                assert_eq!(weights.as_ptr(), base);
                assert_eq!(weights.len(), k * padded);
                for i in 0..k {
                    for j in 0..padded {
                        let spot = (j / WIDTH * k + i) * WIDTH + j % WIDTH;
                        let expected = if j < n { (i * n + j) as f32 + 1. } else { 0. };
                        assert_eq!(
                            weights[spot], expected,
                            "rows={k}, cols={n}, row={i}, col={j}"
                        );
                    }
                }
            }
        }
    }
}
