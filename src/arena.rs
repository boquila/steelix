//! Plan weight and temporary storage for the CPU and Vulkan backends.
use std::cmp::Reverse;

pub(super) const WEIGHT_PADDING: usize = 64 / size_of::<f32>() - 1;
pub(super) const LARGE_MATRIX: usize = 16 * 1024 * 1024;

// Request the same capacity before and after aligning a CPU panel so
// the allocator can reuse each released matrix for the next one. Skip
// buffers under 4 KiB and large matrices eligible for in-place packing.
pub(super) fn weight_capacity(words: usize) -> usize {
    if (1024..LARGE_MATRIX).contains(&words) {
        words + WEIGHT_PADDING
    } else {
        words
    }
}

#[derive(Clone, Copy)]
pub(super) struct Lifetime {
    /// Inclusive commands. A last read cannot alias a write in that command.
    pub(super) first: usize,
    pub(super) last: usize,
    pub(super) bytes: u64,
}

/// Return offsets in input order and total padded bytes. Keep the unpadded
/// lengths for descriptors. Constants need separate, permanent storage.
pub(super) fn place(lives: &[Lifetime], alignment: u64) -> Option<(Vec<u64>, u64)> {
    if alignment == 0 || lives.iter().any(|v| v.bytes == 0 || v.first > v.last) {
        return None;
    }
    // Size order fills holes well. Above two million pair tests per pass,
    // use time order so long chains only scan their still-live values.
    let chronological = lives.len() > 2048;
    let mut order: Vec<_> = (0..lives.len()).collect();
    if chronological {
        order.sort_unstable_by_key(|&i| (lives[i].first, i));
    } else {
        order.sort_unstable_by_key(|&i| {
            let v = lives[i];
            (Reverse(v.bytes.div_ceil(alignment)), v.first, i)
        });
    }
    let mut placed = Vec::<(u64, u64, usize)>::with_capacity(lives.len());
    let mut best = None;
    for _ in 0..2 {
        placed.clear();
        let mut offsets = vec![0; lives.len()];
        let mut total = 0;
        let mut peak = None;
        for (rank, &i) in order.iter().enumerate() {
            let v = lives[i];
            let size = v.bytes.checked_next_multiple_of(alignment)?;
            if chronological {
                placed.retain(|&(_, _, rank)| lives[order[rank]].last >= v.first);
            }
            let mut start = 0;
            let mut blocker = None;
            // Take the first gap among ranges that overlap in time. Those
            // ranges may overlap each other if they live at different times.
            for &(lo, hi, prev) in &placed {
                if lo.saturating_sub(start) >= size {
                    break;
                }
                let w = lives[order[prev]];
                if hi > start && w.last >= v.first && v.last >= w.first {
                    start = hi;
                    blocker = Some(prev);
                }
            }
            let Some(end) = start.checked_add(size) else {
                return best;
            };
            if best.as_ref().is_some_and(|&(_, cap)| end >= cap) {
                return best;
            }
            let at = placed.partition_point(|&(lo, _, _)| lo < start);
            placed.insert(at, (start, end, rank));
            offsets[i] = start;
            if end > total {
                total = end;
                peak = blocker.map(|prev| prev..=rank);
            }
        }
        best = Some((offsets, total));
        if chronological {
            break;
        }
        // Retry once with the high-water value just ahead of the range
        // that pushed it up. Abandon the retry as soon as it cannot win.
        let Some(range) = peak else { break };
        order[range].rotate_right(1);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn life(first: usize, last: usize, bytes: u64) -> Lifetime {
        Lifetime { first, last, bytes }
    }

    #[test]
    fn split_expired_tensor_but_keep_same_command_reads_disjoint() {
        let values = [
            life(0, 1, 16),
            life(2, 3, 8),
            life(2, 2, 8),
            life(1, 2, 4),
            life(3, usize::MAX, 8),
        ];
        assert_eq!(place(&values, 4), Some((vec![0, 0, 8, 16, 8], 20)));
    }

    #[test]
    fn retain_outputs_and_align_reused_ranges() {
        let values = [
            life(0, usize::MAX, 5),
            life(1, 1, 12),
            life(2, usize::MAX, 7),
        ];
        assert_eq!(place(&values, 16), Some((vec![0, 16, 16], 32)));
    }

    #[test]
    fn retry_recovers_a_gap_smaller_than_the_next_tensor() {
        let values = [life(0, 5, 5), life(6, 6, 4), life(5, 6, 3), life(6, 6, 2)];
        // Pure size order leaves a one-byte gap before the third value.
        assert_eq!(place(&values, 1), Some((vec![0, 0, 6, 4], 9)));
    }

    #[test]
    fn reject_invalid_or_overflowing_ranges() {
        assert!(place(&[], 0).is_none());
        assert!(place(&[life(1, 0, 4)], 4).is_none());
        assert!(place(&[life(0, 0, 0)], 4).is_none());
        assert!(place(&[life(0, 0, u64::MAX)], 4).is_none());
        assert!(place(&[life(0, 0, u64::MAX - 3), life(0, 1, 4)], 4).is_none());
    }

    #[test]
    fn simultaneously_live_tensors_never_share_bytes() {
        let mut state = 17u32;
        let mut sample = |modulus| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as usize % modulus
        };
        for alignment in [4, 64, 256] {
            for _ in 0..96 {
                let lives: Vec<_> = (0..1 + sample(48))
                    .map(|_| {
                        let start = sample(64);
                        life(start, start + sample(10), 1 + sample(4096) as u64)
                    })
                    .collect();
                let (offsets, total) = place(&lives, alignment).unwrap();
                for (i, &v) in lives.iter().enumerate() {
                    let start = offsets[i];
                    assert!(start.is_multiple_of(alignment));
                    assert!(start + v.bytes <= total);
                    for (j, &other) in lives[..i].iter().enumerate() {
                        if v.last >= other.first && other.last >= v.first {
                            assert!(
                                start + v.bytes <= offsets[j] || offsets[j] + other.bytes <= start
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn long_chains_release_previous_intermediates() {
        let values: Vec<_> = (0..50_000).rev().map(|i| life(i, i + 1, 60)).collect();
        let (offsets, total) = place(&values, 64).unwrap();
        assert_eq!(total, 128);
        assert!(offsets.windows(2).all(|pair| pair[0] != pair[1]));
    }
}
