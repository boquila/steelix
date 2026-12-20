//! Pack projection weights once at session creation.
use rayon::prelude::*;

const ROWS: usize = 32;
const WIDTH: usize = 32;
const TILE: usize = ROWS * WIDTH;

pub(super) fn projection(weights: &mut Vec<f32>, k: usize, n: usize, capacity: usize) {
    // Limit temporary storage to a stripe of at most 32 MiB for large weights.
    // Reallocation would briefly require another complete matrix.
    if weights.len() >= 16 * 1024 * 1024
        && (1024..=256 * 1024).contains(&n)
        && k >= 4 * ROWS
        && k.is_multiple_of(ROWS)
        && weights.capacity() >= capacity
    {
        in_place(weights, k, n);
        return;
    }
    let mut panels = vec![0.; capacity];
    panels
        .par_chunks_exact_mut(WIDTH * k)
        .with_min_len(8)
        .enumerate()
        .for_each(|(i, panel)| {
            let width = (n - i * WIDTH).min(WIDTH);
            for (row, v) in panel.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let start = row * n + i * WIDTH;
                v[..width].copy_from_slice(&weights[start..start + width]);
            }
        });
    *weights = panels;
}

// Work in stripes so the second pass moves contiguous tiles instead of scalars.
fn in_place(weights: &mut Vec<f32>, k: usize, n: usize) {
    assert_eq!(weights.len(), k * n);
    assert!(k.is_multiple_of(ROWS));
    let panels = n.div_ceil(WIDTH);
    let groups = k / ROWS;
    let stripe = panels * TILE;
    weights.resize(groups * stripe, 0.);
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
        weights[group * stripe..(group + 1) * stripe].copy_from_slice(&buffer);
    }

    // Transpose [groups, panels] to [panels, groups] by following each
    // permutation cycle once. Only the first tile needs temporary storage.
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
    fn in_place_matches_direct_pack_and_preserves_partial_panels() {
        for groups in [1, 2, 3, 7, 16, 48] {
            for n in [32usize, 33, 63, 64, 96, 123, 128, 256, 269, 513] {
                let k = ROWS * groups;
                let padded = n.next_multiple_of(WIDTH);
                let mut weights = Vec::with_capacity(k * padded);
                weights.extend((0..k * n).map(|v| v as f32 + 1.));
                let base = weights.as_ptr();
                in_place(&mut weights, k, n);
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
