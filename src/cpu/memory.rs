//! Resolve temporary storage and read locations once at load time.
use super::{Kernel, pipeline};
use crate::backend::{MAX_ELEMENTS, Op, Plan, Slot};
use crate::{Result, arena};
use anyhow::{Context, ensure};
use std::ops::Range;

// A packed input is immutable. A whole, contiguous split can simply read
// its own range until the last consumer, with no copy or extra dispatch.
pub(super) fn input_views(p: &mut Plan) -> Vec<(usize, Range<usize>)> {
    if p.input_shape.len() != 1 || p.outputs.contains(&p.input) {
        return Vec::new();
    }
    let mut views = Vec::new();
    let mut written = vec![false; p.slots.len()];
    for step in &p.steps {
        if std::mem::replace(&mut written[step.dst], true) {
            views.retain(|&(id, _)| id != step.dst);
        } else if let Op::Copy {
            rows: 1,
            from,
            to: 0,
            width,
            ..
        } = step.op
            && step.src == [p.input]
            && step.len == width
            && p.slots[step.dst].size == width
            && !p.outputs.contains(&step.dst)
        {
            views.push((step.dst, from..from + width));
        }
    }
    if p.steps
        .iter()
        .any(|s| s.src.contains(&p.input) && !views.iter().any(|&(id, _)| id == s.dst))
    {
        return Vec::new();
    }
    if !views.is_empty() {
        p.steps
            .retain(|s| s.src != [p.input] || !views.iter().any(|&(id, _)| id == s.dst));
    }
    views
}

// An empty mapping preserves every physical slot of a caller-authored plan.
#[derive(Default)]
pub(super) struct Layout {
    arena: usize,
    pipeline: pipeline::Schedule,
    ranges: Vec<Option<Range<usize>>>,
    feeds: Vec<(usize, Range<usize>)>,
}

impl Layout {
    pub(super) fn imported(
        p: &mut Plan,
        kernels: &[Kernel],
        inputs: Vec<(usize, Range<usize>)>,
    ) -> Result<Self> {
        let mut spans = vec![(usize::MAX, 0); p.slots.len()];
        spans[p.input].0 = 0;
        // All writes of a multipart concat belong to one lifetime.
        for (i, s) in p.steps.iter().enumerate() {
            for &id in s.src.iter().chain([&s.dst]) {
                spans[id].0 = spans[id].0.min(i);
                spans[id].1 = i;
            }
        }
        for &id in &p.outputs {
            spans[id].0 = spans[id].0.min(p.steps.len());
            spans[id].1 = usize::MAX;
        }
        // A flat feed buffer has no leading batch axis.
        let pipeline = if inputs.is_empty() {
            pipeline::Schedule::plan(p, kernels, &mut spans)
        } else {
            pipeline::Schedule::default()
        };
        for &(id, _) in &inputs {
            spans[p.input] = (usize::MAX, 0);
            spans[id] = (usize::MAX, 0);
        }
        let mut ids = Vec::new();
        let mut lives = Vec::new();
        for (id, (slot, (first, last))) in p.slots.iter_mut().zip(spans).enumerate() {
            if first == usize::MAX {
                slot.initial = None;
                slot.size = 0;
                continue;
            }
            ensure!(slot.size <= MAX_ELEMENTS, "tensor exceeds storage limit");
            // Constants may be repacked. Outputs retain their own Vec so the
            // runner can swap in the caller's storage, including on unwind.
            if slot.initial.is_none() && last != usize::MAX {
                ids.push(id);
                lives.push(arena::Lifetime {
                    first,
                    last,
                    bytes: slot.size as u64 * 4,
                });
            }
        }
        let (offsets, bytes) = arena::place(&lives, 64).context("invalid activation layout")?;
        ensure!(bytes <= isize::MAX as u64, "activation storage overflow");
        let arena = p.slots.len();
        let mut ranges = vec![None; arena];
        for (id, offset) in ids.into_iter().zip(offsets) {
            let start = offset as usize / 4;
            let len = std::mem::take(&mut p.slots[id].size);
            ranges[id] = Some(start..start + len);
        }
        p.slots.push(Slot {
            size: bytes as usize / 4,
            initial: None,
        });
        Ok(Self {
            arena,
            ranges,
            feeds: inputs,
            pipeline,
        })
    }

    // A packed constant still lives in its own Vec. Resolve any alignment
    // padding here so inference reads the exact panel slice without a branch.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(super) fn packed(&mut self, id: usize, range: Range<usize>) {
        if range.start != 0 {
            if self.ranges.len() <= id {
                self.ranges.resize(id + 1, None);
            }
            self.ranges[id] = Some(range);
        }
    }

    // The Vec will move from the previous runner only after compilation.
    pub(super) fn retained(&mut self, slot: usize, range: Range<usize>) {
        self.ranges[slot] = Some(range);
    }

    // Called after packing, when new constants and padded lengths are final.
    pub(super) fn lower(
        self,
        p: &mut Plan,
        kernels: &mut Vec<Kernel>,
    ) -> Result<(Target, Vec<Command>)> {
        let locate = |id: usize| -> Result<Target> {
            let slot = p.slots.get(id).context("invalid CPU slot")?;
            if let Some(Some(range)) = self.ranges.get(id) {
                return Ok(Target {
                    owner: if slot.initial.is_some() {
                        id
                    } else {
                        self.arena
                    },
                    range: range.clone(),
                });
            }
            Ok(Target {
                owner: id,
                range: 0..slot.initial.as_ref().map_or(slot.size, Vec::len),
            })
        };
        let parts = self.pipeline.expand(&mut p.steps, kernels);
        let mut commands = Vec::with_capacity(p.steps.len());
        for (i, s) in std::mem::take(&mut p.steps).into_iter().enumerate() {
            // A computed index can only be checked when its table is read.
            if s.op.gather_width().is_some() {
                kernels[i] = Kernel::Gather;
            }
            let locate = |id: usize| -> Result<Target> {
                let mut target = locate(id)?;
                if let Some(&Some(part)) = parts.get(i)
                    && p.slots[id].initial.is_none()
                {
                    self.pipeline.slice(id, part, &mut target.range);
                }
                Ok(target)
            };
            let mut dst = locate(s.dst)?;
            ensure!(s.len <= dst.range.len(), "short CPU destination");
            dst.range.end = dst.range.start + s.len;
            let mut src = Vec::with_capacity(s.src.len());
            for id in s.src {
                if let Some((_, range)) = self.feeds.iter().find(|(slot, _)| *slot == id) {
                    src.push(Read {
                        right: false,
                        index: Some(FEED),
                        range: range.clone(),
                    });
                    continue;
                }
                let Target { owner, mut range } = locate(id)?;
                let (right, index) = if owner < dst.owner {
                    (false, Some(owner))
                } else if owner > dst.owner {
                    (true, Some(owner - dst.owner - 1))
                } else if range.end <= dst.range.start {
                    (false, None)
                } else {
                    ensure!(
                        range.start >= dst.range.end,
                        "CPU source overlaps destination"
                    );
                    range = range.start - dst.range.end..range.end - dst.range.end;
                    (true, None)
                };
                src.push(Read {
                    right,
                    index,
                    range,
                });
            }
            commands.push(Command {
                src,
                dst,
                op: s.op,
                len: s.len,
            });
        }
        Ok((locate(p.input)?, commands))
    }
}

pub(super) struct Target {
    pub(super) owner: usize,
    pub(super) range: Range<usize>,
}

const FEED: usize = usize::MAX;

pub(super) struct Read {
    right: bool,
    index: Option<usize>,
    range: Range<usize>,
}

impl Read {
    // The usual slot bounds check also routes borrowed inputs.
    #[inline(never)]
    fn feed<'a>(&self, input: &'a [f32], views: &[(usize, &'a [f32])]) -> &'a [f32] {
        assert_eq!(self.index, Some(FEED));
        match views.binary_search_by_key(&self.range.start, |v| v.0) {
            Ok(i) => &views[i].1[..self.range.len()],
            Err(_) => &input[self.range.clone()],
        }
    }
}

pub(super) struct Command {
    pub(super) op: Op,
    pub(super) src: Vec<Read>,
    pub(super) len: usize,
    dst: Target,
}

impl Command {
    // Only the destination is mutable. A source lives in another Vec on
    // either side or in the prefix/suffix of this Vec outside the write.
    #[inline]
    pub(super) fn split<'a>(
        &'a self,
        slots: &'a mut [Vec<f32>],
        input: &'a [f32],
        views: &'a [(usize, &'a [f32])],
    ) -> (&'a mut [f32], impl Fn(usize) -> &'a [f32] + 'a) {
        let (before, tail) = slots.split_at_mut(self.dst.owner);
        let (owner, after) = tail.split_first_mut().unwrap();
        let (left, tail) = owner.split_at_mut(self.dst.range.start);
        let (dst, right) = tail.split_at_mut(self.len);
        let sides = [(&*before, &*left), (&*after, &*right)];
        (
            dst,
            #[inline(always)]
            move |i: usize| -> &'a [f32] {
                let read = &self.src[i];
                let (others, part) = sides[usize::from(read.right)];
                let data = match read.index {
                    Some(j) => match others.get(j) {
                        Some(slot) => slot.as_slice(),
                        None => return read.feed(input, views),
                    },
                    None => part,
                };
                &data[read.range.clone()]
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        backend::{Backend, Binary, ImportedPlan, Map, Step},
        cpu::Cpu,
        value::Tensor,
    };

    fn graph() -> Plan {
        let sub = || Op::Binary {
            kind: Binary::Sub,
            shape: vec![16],
            a: vec![1],
            b: vec![1],
        };
        let step = |op, src, dst| Step {
            op,
            src,
            dst,
            len: 16,
        };
        let mut slots = vec![
            Slot {
                size: 16,
                initial: None
            };
            7
        ];
        slots[6].initial = Some(vec![2.; 16]);
        Plan {
            slots,
            input: 0,
            input_shape: vec![16],
            outputs: vec![4, 5, 5],
            output_shapes: vec![vec![16]; 3],
            steps: vec![
                step(Op::Map(Map::Neg), vec![0], 1),
                step(Op::Map(Map::Abs), vec![0], 2),
                step(sub(), vec![1, 2], 3),
                step(sub(), vec![3, 6], 4),
                step(Op::Map(Map::Neg), vec![4], 5),
            ],
        }
    }

    #[test]
    fn packed_feeds_can_borrow_a_mixture_of_contiguous_and_separate_storage() -> Result<()> {
        let mut p = graph();
        p.slots[0].size = 32;
        p.input_shape = vec![32];
        for (i, step) in p.steps[..2].iter_mut().enumerate() {
            step.op = Op::Copy {
                rows: 1,
                from: i * 16,
                to: 0,
                width: 16,
                src_pitch: 32,
                dst_pitch: 16,
            };
        }
        let views = input_views(&mut p);
        let layout = Layout::imported(&mut p, &[], views)?;
        let (input, steps) = layout.lower(&mut p, &mut vec![])?;
        assert_eq!(steps.len(), 3);
        let mut slots: Vec<_> = p.slots.iter().map(|s| vec![0.; s.size]).collect();
        assert!(input.range.is_empty());
        let x = [0.; 32];
        let views = [(16, &[5.; 16][..])];
        let (_, src) = steps[0].split(&mut slots, &x, &views);
        assert_eq!(src(0), [0.; 16]);
        assert_eq!(src(1), [5.; 16]);
        Ok(())
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn aligned_constants_skip_padding_in_imported_and_direct_plans() {
        for imported in [false, true] {
            let mut p = graph();
            let mut layout = if imported {
                Layout::imported(&mut p, &[], vec![]).unwrap()
            } else {
                Layout::default()
            };
            let mut padded = vec![-7.; 3];
            padded.extend_from_slice(&[2.; 16]);
            p.slots[6].initial = Some(padded);
            layout.packed(6, 3..19);
            let (_, steps) = layout.lower(&mut p, &mut vec![]).unwrap();
            let mut slots: Vec<_> = p
                .slots
                .into_iter()
                .map(|s| s.initial.unwrap_or_else(|| vec![0.; s.size]))
                .collect();
            let (_, src) = steps[3].split(&mut slots, &[], &[]);
            assert_eq!(src(1), [2.; 16]);
        }
    }

    #[test]
    fn arena_splits_keep_output_swaps_and_direct_plans_intact() {
        let cpu = Cpu { threads: 2 };
        let mut p = graph();
        let imported = cpu.compile_imported(ImportedPlan(p.clone())).unwrap();
        // A caller can supply physical IDs that are already reused.
        p.reuse();
        for mut exec in [imported, cpu.compile_owned(p).unwrap()] {
            let mut out: [Tensor; 3] = std::array::from_fn(|_| Tensor {
                typed: Default::default(),
                shape: vec![16],
                data: vec![f32::NAN; 16],
            });
            let original = out[0].data.as_ptr();
            for x in [3f32, -5., 8.] {
                exec.run(&[x; 16], &mut out).unwrap();
                let expected = x + x.abs() + 2.;
                assert_eq!(original, out[0].data.as_ptr());
                assert_eq!(out[0].as_slice(), [-expected; 16]);
                assert_eq!(out[1].as_slice(), [expected; 16]);
                assert_eq!(out[2].as_slice(), out[1].as_slice());
            }
        }
    }

    #[test]
    fn reject_overlap_and_discard_unused_values() {
        let mut p = graph();
        p.slots.push(Slot {
            size: usize::MAX,
            initial: None,
        });
        let mut layout = Layout::imported(&mut p, &[], vec![]).unwrap();
        assert_eq!(p.slots[7].size, 0);
        assert_eq!(p.slots[layout.arena].size, 48);
        assert_eq!(layout.ranges[0], layout.ranges[3]);
        assert!(layout.ranges[4..7].iter().all(Option::is_none));
        layout.ranges[1] = layout.ranges[0].clone();
        assert!(layout.lower(&mut p, &mut Vec::new()).is_err());
    }

    #[test]
    fn retain_all_writes_of_a_concat_and_full_packed_weights() {
        let mut p = graph();
        p.steps[0] = Step {
            op: Op::Copy {
                rows: 1,
                width: 8,
                from: 0,
                to: 0,
                src_pitch: 16,
                dst_pitch: 16,
            },
            src: vec![0],
            dst: 1,
            len: 16,
        };
        let mut second = p.steps[0].clone();
        if let Op::Copy { to, .. } = &mut second.op {
            *to = 8;
        }
        second.src = vec![2];
        p.steps.insert(2, second);
        let layout = Layout::imported(&mut p, &[], vec![]).unwrap();
        // The first write is simultaneous with the read of the input.
        assert_ne!(layout.ranges[0], layout.ranges[1]);
        p.slots[6].initial.as_mut().unwrap().resize(32, 0.);
        let (_, steps) = layout.lower(&mut p, &mut Vec::new()).unwrap();
        assert_eq!(steps[4].src[1].range.len(), 32);
    }

    #[test]
    fn shared_projection_and_multipart_concat_survive_repeated_calls() -> Result<()> {
        use crate::backend::{Activation, Conv};
        // Full single panels, a padded tail and multiple panels.
        for channels in [8, 16, 17, 32, 64] {
            let pitch = channels * 2;
            let len = 8 * channels;
            let joined = 8 * pitch;
            let weights: Vec<f32> = (0..len)
                .map(|i| f32::from(i / channels == i % channels % 8))
                .collect();
            let mut slots: Vec<_> = [64, len, channels, len, joined, 64, len, joined]
                .into_iter()
                .map(|size| Slot {
                    size,
                    initial: None,
                })
                .collect();
            slots[1].initial = Some(weights.clone());
            slots[2].initial = Some(vec![0.; channels]);
            let conv = |input, dst| Step {
                op: Op::Conv(Conv {
                    input: [1, 2, 4, 8],
                    output: [1, 2, 4, channels],
                    kernel: [1, 1],
                    stride: [1, 1],
                    pad: [0, 0],
                    groups: 1,
                    activation: Activation::Identity,
                }),
                src: vec![input, 1, 2],
                dst,
                len,
            };
            let copy = |src, to| Step {
                op: Op::Copy {
                    rows: 8,
                    width: channels,
                    from: 0,
                    to,
                    src_pitch: channels,
                    dst_pitch: pitch,
                },
                src: vec![src],
                dst: 4,
                len: joined,
            };
            let neg = |src, dst, len| Step {
                op: Op::Map(Map::Neg),
                src: vec![src],
                dst,
                len,
            };
            let p = Plan {
                slots,
                input: 0,
                input_shape: vec![1, 2, 4, 8],
                outputs: vec![7, 1],
                output_shapes: vec![vec![joined], vec![len]],
                steps: vec![
                    conv(0, 3),
                    copy(3, 0),
                    neg(0, 5, 64),
                    conv(5, 6),
                    copy(6, channels),
                    neg(4, 7, joined),
                ],
            };
            let cpu = Cpu { threads: 2 };
            for mut exec in [cpu.compile(&p)?, cpu.compile_imported(ImportedPlan(p))?] {
                let mut out = [
                    Tensor::from_array(([joined], vec![0.; joined]))?,
                    Tensor::from_array(([len], vec![0.; len]))?,
                ];
                for shift in [4., -7., 2.] {
                    let input: Vec<_> = (0..64).map(|i| i as f32 + shift).collect();
                    exec.run(&input, &mut out)?;
                    assert_eq!(out[1].as_slice(), weights);
                    for (i, &value) in out[0].as_slice().iter().enumerate() {
                        let x = input[i / pitch * 8 + i % channels % 8];
                        assert_eq!(value, if i % pitch < channels { -x } else { x });
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tiled_groups_keep_skip_and_packed_filter_live() -> Result<()> {
        use crate::backend::{Activation, Conv};
        let shape = [8, 64, 128, 65];
        let len = shape.iter().product();
        let constant = |size| Slot {
            size,
            initial: Some(vec![0.; size]),
        };
        let mut slots = vec![
            Slot {
                size: len,
                initial: None
            };
            10
        ];
        slots[1] = constant(65 * 65);
        slots[2] = constant(65);
        let conv = |src, dst| Step {
            op: Op::Conv(Conv {
                input: shape,
                output: shape,
                kernel: [1, 1],
                stride: [1, 1],
                pad: [0, 0],
                groups: 1,
                activation: Activation::Identity,
            }),
            src: vec![src, 1, 2],
            dst,
            len,
        };
        // Slot 5 crosses the untiled map, then feeds the first residual.
        let mut p = Plan {
            slots,
            input: 0,
            input_shape: shape.to_vec(),
            outputs: vec![9],
            output_shapes: vec![shape.to_vec()],
            steps: vec![
                conv(0, 3),
                conv(3, 4),
                conv(4, 5),
                Step {
                    op: Op::Map(Map::Neg),
                    src: vec![5],
                    dst: 6,
                    len,
                },
                conv(6, 7),
                conv(7, 8),
                conv(8, 9),
            ],
        };
        p.steps[4].src.push(5);
        let mut kernels = vec![Kernel::Generic; p.steps.len()];
        let layout = Layout::imported(&mut p, &kernels, vec![])?;
        let tile = p.steps[0].len;
        assert!(tile < len);
        let parts = len / tile;
        let skip = layout.ranges[5].clone().unwrap();
        assert_eq!(skip.len(), len);
        for id in [0, 3, 4, 6, 7, 8] {
            let other = layout.ranges[id].as_ref().unwrap();
            assert!(other.end <= skip.start || other.start >= skip.end);
        }

        // Simulate the shared 32-channel packer appending a padded constant
        // after arena placement. Only metadata and the filter need storage.
        let packed = p.slots.len();
        p.slots.push(constant(65 * 96));
        for step in &mut p.steps {
            if matches!(step.op, Op::Conv(_)) {
                step.src[1] = packed;
            }
        }
        let (_, commands) = layout.lower(&mut p, &mut kernels)?;
        assert_eq!(commands.len(), 6 * parts + 1);
        assert_eq!(commands[3 * parts].len, len);
        for cmd in &commands {
            if matches!(cmd.op, Op::Conv(_)) {
                let filter = &cmd.src[1];
                assert_eq!(filter.range, 0..65 * 96);
                assert!(filter.right);
                assert_eq!(filter.index, Some(packed - cmd.dst.owner - 1));
            }
        }
        for i in 0..parts {
            let written = &commands[3 * i + 2].dst.range;
            let start = skip.start + i * tile;
            assert_eq!(written, &(start..start + tile));
            let residual = &commands[3 * parts + 1 + 3 * i];
            let read = &residual.src[3];
            assert_eq!(read.index, None);
            // Same-arena reads to the right are relative to the write end.
            let base = if read.right {
                residual.dst.range.end
            } else {
                0
            };
            assert_eq!(base + read.range.start..base + read.range.end, *written);
        }
        Ok(())
    }
}
