//! Indexing keeps data-dependent shapes and integer positions exact.
use super::*;
use ndarray::{ArrayViewD, Axis, IxDyn, Slice};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::mem::MaybeUninit;

// A scatter into a fresh fill can write the final buffer directly. Keep
// both shapes as inputs so changing extents are checked on every call.
pub(super) fn fuse(steps: &mut Vec<Step>, uses: &HashMap<usize, usize>, slots: &Slots) {
    let mut i = 2;
    while i < steps.len() {
        let expand = &steps[i - 1];
        let scatter = &steps[i];
        if scatter.node.op == "ScatterElements"
            && let &[base, indices, updates] = scatter.inputs.as_slice()
            && matches!(reduction(&scatter.node), b"min" | b"max")
            && attr(&scatter.node, "axis", 0) == 0
            && uses.get(&base) == Some(&1)
            && uses.get(&indices) == Some(&1)
            && expand.node.op == "Expand"
            && expand.outputs == [indices]
            && let &[column, target] = expand.inputs.as_slice()
            && let Some(j) = steps[..i - 1].iter().rposition(|s| s.outputs == [base])
            && steps[j].node.op == "ConstantOfShape"
            && let &[shape, fill] = steps[j].inputs.as_slice()
        {
            steps[i].inputs = vec![fill, column, updates, shape, target];
            steps.remove(i - 1);
            steps.remove(j);
            i -= 2;
        }
        i += 1;
    }
    fuse_rows(steps, uses, slots);
}

// Concat(left, Gather(right, ids)) can walk the source rows directly.
// Only combine vector indices, which preserve the source rank.
fn fuse_rows(steps: &mut Vec<Step>, uses: &HashMap<usize, usize>, slots: &Slots) {
    let private = |id| uses.get(&id) == Some(&1);
    let mut i = 0;
    while i + 1 < steps.len() {
        let g = &steps[i];
        let c = &steps[i + 1];
        if g.node.op == "Gather"
            && attr(&g.node, "axis", 0) == 0
            && let &[right, ids] = g.inputs.as_slice()
            && c.node.op == "Concat"
            && attr(&c.node, "axis", 0) == 1
            && let &[left, gathered] = c.inputs.as_slice()
            && g.outputs == [gathered]
            && private(gathered)
            && ((slots.constants[ids] && slots.values[ids].shape.len() == 1)
                || steps[..i]
                    .iter()
                    .any(|s| s.node.op == "Unique" && s.outputs.get(2) == Some(&ids)))
        {
            let mut inputs = vec![left, ids];
            if i > 0
                && steps[i - 1].node.op == "GatherConcat"
                && steps[i - 1].inputs.len() > steps[i - 1].node.input.len()
                && steps[i - 1].outputs == [right]
                && private(right)
            {
                i -= 1;
                inputs.append(&mut steps.remove(i).inputs);
            } else {
                inputs.push(right);
            }
            steps.remove(i);
            steps[i].inputs = inputs;
            steps[i].node.op = "GatherConcat".into();
            if let Some(mean) = steps.get(i + 1)
                && mean.node.op == "ReduceMean"
                && attr(&mean.node, "keepdims", 1) != 0
                && let &[source, axes] = mean.inputs.as_slice()
                && steps[i].outputs == [source]
                && private(source)
                && slots.constants[axes]
                && slots.values[axes].ints().is_ok_and(|v| v == [0])
            {
                steps[i].outputs = steps.remove(i + 1).outputs;
                steps[i].node.op = "GatherConcatMean".into();
            }
        }
        i += 1;
    }
}

pub(super) fn eval(node: &Node, x: &[&Value]) -> Result<Results> {
    with_scratch(node, x, &mut Scratch::default())
}
pub(super) fn with_scratch(node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Results> {
    let v = x.first().context("missing input")?;
    let count = match node.op.as_str() {
        "Range" | "ScatterElements" | "ScatterND" | "Slice" => 3,
        "Gather" | "GatherElements" | "TopK" | "Expand" | "Tile" | "Pad" => 2,
        _ => 1,
    };
    ensure!(x.len() >= count, "missing inputs");
    if node.op == "Range" {
        return range(x, scratch).map(|v| smallvec![v]);
    }
    macro_rules! typed {
        ($tag:ident, $ty:ty, $src:expr, $add:expr, $mul:expr, $div:expr) => {{
            fn read(v: &Value) -> Result<&[$ty]> {
                match &v.data {
                    Data::$tag(a) => Ok(a.as_slice()),
                    _ => bail!("incompatible tensor types"),
                }
            }
            if matches!(node.op.as_str(), "GatherConcat" | "GatherConcatMean")
                && node.input.len() < x.len()
            {
                let value =
                    gather_concat(x, node.op == "GatherConcatMean", read, $add, $div, scratch)?;
                return Ok(smallvec![value]);
            }
            apply(node, x, $src.as_slice(), read, $add, $mul, scratch)
        }};
    }
    match &v.data {
        Data::I(a) => typed!(I, i64, a, i64::wrapping_add, i64::wrapping_mul, |a, n| a
            / n as i64),
        Data::F(a) => typed!(F, f32, a, |a, b| a + b, |a, b| a * b, |a, n| a / n as f32),
        Data::D(a) => typed!(D, f64, a, |a, b| a + b, |a, b| a * b, |a, n| a / n as f64),
        Data::B(a) => {
            ensure!(
                node.op != "GatherConcatMean"
                    && (!matches!(node.op.as_str(), "ScatterElements" | "ScatterND")
                        || reduction(node) == b"none"),
                "invalid boolean reduction"
            );
            typed!(
                B,
                bool,
                a,
                |a, b| a || b,
                |a, b| a && b,
                |_, _| unreachable!()
            )
        }
        Data::Missing => bail!("missing input"),
    }
}

// Inputs alternate data and row maps, outermost first. Validate even
// unreferenced inner rows. The mean adds rows in the original order.
fn gather_concat<'a, T: Element>(
    x: &[&'a Value],
    mean: bool,
    read: impl Fn(&'a Value) -> Result<&'a [T]>,
    add: impl Fn(T, T) -> T,
    div: impl Fn(T, usize) -> T,
    scratch: &mut Scratch,
) -> Result<Value> {
    let mut shape = x[0].shape.clone();
    ensure!(
        shape.len() >= 2 && x.len() % 2 == 1,
        "invalid row concatenation"
    );
    let rows = shape[0];
    shape[1] = 0;
    let mut parts = SmallVec::<[_; 8]>::new();
    for (i, &v) in x.iter().step_by(2).enumerate() {
        let s = &v.shape;
        ensure!(
            s.len() == shape.len() && s[2..] == shape[2..],
            "incompatible Concat"
        );
        shape[1] = shape[1].checked_add(s[1]).context("Concat overflow")?;
        let map = if let Some(index) = x.get(i * 2 + 1) {
            let next = x[i * 2 + 2]
                .shape
                .first()
                .copied()
                .context("missing row axis")?;
            let ids = index.ints()?;
            ensure!(ids.len() == s[0], "incompatible Gather rows");
            for &id in ids {
                axis(id, next)?;
            }
            Some((ids, next))
        } else {
            None
        };
        parts.push((read(v)?, size(&s[1..])?, map));
    }
    let len = size(&shape)?;
    let mut out = if mean {
        ensure!(rows > 0, "mean of empty axis");
        shape[0] = 1;
        scratch.buffer(len / rows)
    } else {
        scratch.take(len)
    };
    for mut row in 0..rows {
        let mut start = 0;
        for &(data, width, map) in &parts {
            let values = &data[row * width..][..width];
            if mean {
                for (sum, &v) in out[start..start + width].iter_mut().zip(values) {
                    *sum = add(*sum, v);
                }
                start += width;
            } else {
                out.extend_from_slice(values);
            }
            if let Some((ids, next)) = map {
                row = axis(ids[row], next)?;
            }
        }
    }
    if mean {
        for v in &mut out {
            *v = div(*v, rows);
        }
    }
    Ok(scratch.value(shape, out))
}

fn range(x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    fn integer(a: i64, b: i64, step: i64, scratch: &mut Scratch) -> Result<Value> {
        ensure!(step != 0, "zero Range step");
        let delta = if step > 0 {
            b as i128 - a as i128
        } else {
            a as i128 - b as i128
        };
        let n = usize::try_from((delta.max(0) as u128).div_ceil(step.unsigned_abs() as u128))?;
        size(&[n])?;
        let mut data = scratch.take::<i64>(n);
        data.extend((0..n).map(|i| (a as i128 + step as i128 * i as i128) as i64));
        Ok(scratch.value(Shape::from_slice(&[n]), data))
    }
    macro_rules! floats {
        ($a:expr, $b:expr, $step:expr, $ty:ty) => {{
            let (a, b, step) = ($a[0], $b[0], $step[0]);
            ensure!(
                step != 0. && a.is_finite() && b.is_finite() && step.is_finite(),
                "invalid Range"
            );
            let n = ((b - a) / step).ceil() as usize;
            size(&[n])?;
            let mut data = scratch.take::<$ty>(n);
            data.extend((0..n).map(|i| a + i as $ty * step));
            Ok(scratch.value(Shape::from_slice(&[n]), data))
        }};
    }
    ensure!(
        x[..3].iter().all(|v| v.len() == 1),
        "expected scalar range inputs"
    );
    match (&x[0].data, &x[1].data, &x[2].data) {
        (Data::I(a), Data::I(b), Data::I(c)) => integer(a[0], b[0], c[0], scratch),
        (Data::F(a), Data::F(b), Data::F(c)) => floats!(a, b, c, f32),
        (Data::D(a), Data::D(b), Data::D(c)) => floats!(a, b, c, f64),
        _ => bail!("incompatible Range inputs"),
    }
}

fn expand_shape(s: &[usize], dims: &[i64]) -> Result<Shape> {
    let rank = s.len();
    ensure!(dims.len() <= 8, "rank exceeds eight");
    let mut target = Shape::from_elem(1, rank.max(dims.len()));
    for (d, &n) in target.iter_mut().rev().zip(dims.iter().rev()) {
        *d = usize::try_from(n)?;
    }
    for (d, &n) in target.iter_mut().rev().zip(s.iter().rev()) {
        ensure!(*d == n || *d == 1 || n == 1, "invalid Expand shape");
        if *d == 1 {
            *d = n
        }
    }
    Ok(target)
}

fn compare<T: PartialOrd>(a: T, b: T) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| {
        a.partial_cmp(&a)
            .is_none()
            .cmp(&b.partial_cmp(&b).is_none())
    })
}

fn unique<T: Element + PartialOrd>(
    node: &Node,
    src: &[T],
    scratch: &mut Scratch,
) -> Result<Results> {
    let outputs = node.output.len();
    ensure!((1..=4).contains(&outputs), "invalid Unique outputs");
    let sorted = attr(node, "sorted", 1);
    ensure!(matches!(sorted, 0 | 1), "invalid Unique sorted attribute");
    // Sort offsets so the source stays in place. Number equal values once.
    let mut order = scratch.indices(src.len());
    order.extend(0..src.len());
    let cmp = |&a: &usize, &b: &usize| compare(src[a], src[b]);
    if order.len() >= 65536 {
        order.par_sort_unstable_by(cmp);
    } else {
        order.sort_unstable_by(cmp);
    }
    let mut inverse = scratch.buffer::<i64>(src.len());
    let mut n = 0;
    let mut prev = None;
    for &i in &order {
        if prev != Some(src[i]) {
            prev = Some(src[i]);
            n += 1;
        }
        inverse[i] = (n - 1) as i64;
    }
    if sorted == 0 {
        // Remap sorted groups to first-seen order using the same workspace.
        order[..n].fill(usize::MAX);
        let mut next = 0;
        for id in &mut inverse {
            let at = &mut order[*id as usize];
            if *at == usize::MAX {
                *at = next;
                next += 1;
            }
            *id = *at as i64;
        }
    }
    scratch.recycle_indices(order);
    let mut values = scratch.buffer::<T>(n);
    let mut first = scratch.buffer::<i64>(if outputs >= 2 { n } else { 0 });
    let mut counts = scratch.buffer::<i64>(if outputs == 4 { n } else { 0 });
    // Traverse backwards to keep the first occurrence, including signed zero.
    for (i, &id) in inverse.iter().enumerate().rev() {
        let k = id as usize;
        values[k] = src[i];
        if outputs >= 2 {
            first[k] = i as i64;
        }
        if outputs == 4 {
            counts[k] += 1;
        }
    }
    let dims = Shape::from_slice(&[n]);
    let mut out = Results::new();
    out.push(scratch.value(dims.clone(), values));
    if outputs >= 2 {
        out.push(scratch.value(dims.clone(), first));
    }
    if outputs >= 3 {
        out.push(scratch.value(Shape::from_slice(&[src.len()]), inverse));
    } else {
        scratch.recycle(inverse);
    }
    if outputs == 4 {
        out.push(scratch.value(dims, counts));
    }
    Ok(out)
}

// Swapping two adjacent runs of dimensions is a batched matrix transpose
// whose cells may themselves be contiguous vectors.
fn transpose_layout(s: &[usize], perm: &[usize]) -> Option<[usize; 3]> {
    let first = (0..s.len()).find(|&i| perm[i] != i)?;
    let end = (0..s.len()).rfind(|&i| perm[i] != i)? + 1;
    let split = perm[first];
    if !perm[first..end]
        .iter()
        .copied()
        .eq((split..end).chain(first..split))
    {
        return None;
    }
    Some([
        s[first..split].iter().product(),
        s[split..end].iter().product(),
        s[end..].iter().product(),
    ])
}

pub(super) fn transpose<T: Copy + Send + Sync>(
    src: &[T],
    [rows, cols, lanes]: [usize; 3],
    mut out: Vec<T>,
    parallel: bool,
) -> Vec<T> {
    if src.is_empty() {
        return out;
    }
    let matrix = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(lanes))
        .unwrap();
    assert!(matrix > 0 && src.len().is_multiple_of(matrix));

    let dst = &mut out.spare_capacity_mut()[..src.len()];
    let pitch = rows * lanes;
    // Keep adjacent scalar columns together to reuse the same cache lines.
    // A wide cell is already contiguous and needs only a single copy.
    let block = if lanes == 1 { 8 } else { 1 };
    let copy = |(i, tile): (usize, &mut [MaybeUninit<T>])| {
        for (c, col) in tile.chunks_exact_mut(pitch).enumerate() {
            let j = i * block + c;
            let start = (j / cols * rows * cols + j % cols) * lanes;
            let data = &src[start..];
            if lanes == 1 {
                for (r, cell) in col.iter_mut().enumerate() {
                    cell.write(data[r * cols]);
                }
            } else {
                for (r, cell) in col.chunks_exact_mut(lanes).enumerate() {
                    let pos = r * cols * lanes;
                    cell.write_copy_of_slice(&data[pos..pos + lanes]);
                }
            }
        }
    };
    if parallel && src.len() >= 65536 {
        dst.par_chunks_mut(pitch * block)
            .enumerate()
            .with_min_len((4096 / (pitch * block)).max(1))
            .for_each(copy);
    } else {
        dst.chunks_mut(pitch * block).enumerate().for_each(copy);
    }
    // SAFETY: the source is a complete stack of rows x cols x lanes
    // matrices. Each tile covers whole columns, including the final tile.
    unsafe { out.set_len(src.len()) };
    out
}

fn slice_rows<T: Element>(
    src: &[T],
    pitch: usize,
    offset: usize,
    width: usize,
    scratch: &mut Scratch,
) -> Vec<T> {
    if width == 0 || src.is_empty() {
        return Vec::new();
    }
    let len = src.len() / pitch * width;
    let mut out = scratch.take(len);
    if len >= 65536 && width >= 8 {
        let dst = &mut out.spare_capacity_mut()[..len];
        dst.par_chunks_exact_mut(width)
            .enumerate()
            .with_min_len((4096 / width).max(1))
            .for_each(|(i, row)| {
                let p = i * pitch + offset;
                row.write_copy_of_slice(&src[p..p + width]);
            });
        // SAFETY: len is a multiple of width and all complete rows were copied.
        unsafe { out.set_len(len) };
    } else {
        for row in src.chunks_exact(pitch) {
            out.extend_from_slice(&row[offset..offset + width]);
        }
    }
    out
}

fn apply<'a, T: Element + PartialOrd>(
    node: &Node,
    x: &[&'a Value],
    src: &[T],
    read: impl Fn(&'a Value) -> Result<&'a [T]>,
    add: fn(T, T) -> T,
    mul: fn(T, T) -> T,
    scratch: &mut Scratch,
) -> Result<Results> {
    let filled = node.op == "ScatterElements" && node.input.len() == 3 && x.len() == 5;
    let base;
    let s = if filled {
        ensure!(
            src.len() == 1 && matches!(x[0].data, Data::F(_) | Data::I(_)),
            "invalid scatter fill"
        );
        base = dimensions(x[3].ints()?)?;
        &base
    } else {
        &x[0].shape
    };
    let rank = s.len();
    let mut shape = s.clone();
    let axis_of = |d| axis(attr(node, "axis", d), rank);
    let span = |a: usize| -> Result<_> { Ok((size(&s[..a])?, s[a], size(&s[a + 1..])?)) };
    let mut out: Vec<T>;
    match node.op.as_str() {
        "Unique" => {
            ensure!(
                !node.attrs.iter().any(|a| a.name == "axis") || (rank == 1 && axis_of(0)? == 0),
                "expected flattened Unique"
            );
            return unique(node, src, scratch);
        }
        "Gather" => {
            let a = axis_of(0)?;
            let (outer, width, inner) = span(a)?;
            let idx = x[1].ints()?;
            shape.remove(a);
            shape.insert_from_slice(a, &x[1].shape);
            let len = size(&shape)?;
            out = scratch.take(len);
            if len >= 1 << 20 && outer == 1 && inner >= 8 {
                // Disjoint rows can be copied independently. Keep each job
                // large enough to amortize the parallel dispatch.
                out.spare_capacity_mut()[..len]
                    .par_chunks_exact_mut(inner)
                    .enumerate()
                    .with_min_len((16384 / inner).max(1))
                    .try_for_each(|(i, row)| -> Result<()> {
                        let j = axis(idx[i], width)? * inner;
                        row.write_copy_of_slice(&src[j..j + inner]);
                        Ok(())
                    })?;
                // SAFETY: len is a multiple of inner and all rows succeeded.
                unsafe { out.set_len(len) };
            } else if len > 0 {
                for block in 0..outer {
                    let row = &src[block * width * inner..];
                    for &index in idx {
                        let j = axis(index, width)? * inner;
                        if inner == 1 {
                            out.push(row[j]);
                        } else {
                            out.extend_from_slice(&row[j..j + inner]);
                        }
                    }
                }
            }
        }
        "GatherElements" | "ScatterElements" | "ScatterND" => {
            let mode = reduction(node);
            let combine: fn(T, T) -> T = match mode {
                b"none" => |_, b| b,
                b"add" => add,
                b"mul" => mul,
                b"min" => |a, b| if a < b { a } else { b },
                b"max" => |a, b| if a > b { a } else { b },
                _ => bail!("unsupported reduction"),
            };
            if node.op == "ScatterND" {
                let (&k, prefix) = x[1].shape.split_last().context("missing index tuple")?;
                ensure!(
                    k > 0 && k <= rank && x[2].shape.strip_prefix(prefix) == Some(&s[k..]),
                    "invalid ScatterND shapes"
                );
                let inner = size(&s[k..])?;
                let updates = read(x[2])?;
                out = scratch.copy(src);
                for (i, tuple) in x[1].ints()?.chunks_exact(k).enumerate() {
                    let mut row = 0;
                    for (&j, &width) in tuple.iter().zip(s) {
                        row = row * width + axis(j, width)?;
                    }
                    for (dst, &v) in out[row * inner..][..inner]
                        .iter_mut()
                        .zip(&updates[i * inner..])
                    {
                        *dst = combine(*dst, v);
                    }
                }
                return Ok(smallvec![scratch.value(shape, out)]);
            }
            let scatter = node.op == "ScatterElements";
            let a = axis_of(0)?;
            let indices = x[1].ints()?;
            let dims = if filled {
                let expanded = expand_shape(&x[1].shape, x[4].ints()?)?;
                ensure!(x[2].shape == expanded, "incompatible expanded indices");
                &x[2].shape
            } else {
                &x[1].shape
            };
            ensure!(
                dims.len() == rank && (0..rank).all(|i| i == a || dims[i] <= s[i]),
                "incompatible index dimensions"
            );
            let (outer, width, inner) = span(a)?;
            let count = dims[a];
            let updates = if scatter {
                ensure!(x[2].shape == *dims, "incompatible updates");
                if filled {
                    let len = size(s)?;
                    out = scratch.take(len);
                    out.resize(len, src[0]);
                } else {
                    out = scratch.copy(src);
                }
                read(x[2])?
            } else {
                shape = dims.clone();
                out = scratch.take(indices.len());
                &[][..]
            };
            // A broadcast column selects a whole row without storing an
            // integer for every channel. Other layouts use the general loop.
            let broadcast = filled && x[1].shape != *dims;
            let column = broadcast
                && x[1].shape.len() == rank
                && indices.len() == count
                && x[1].shape[0] == count;
            if scatter
                && a == 0
                && inner > 0
                && (column || !broadcast && inner >= 8)
                && dims[1..] == s[1..]
                && matches!(mode, b"max" | b"min")
            {
                let stride = if column { 1 } else { inner };
                for (idx, values) in indices
                    .chunks_exact(stride)
                    .zip(updates.chunks_exact(inner))
                {
                    if column || idx.iter().all(|&i| i == idx[0]) {
                        let start = axis(idx[0], width)? * inner;
                        let row = &mut out[start..start + inner];
                        if mode == b"max" {
                            for (a, &b) in row.iter_mut().zip(values) {
                                *a = if *a > b { *a } else { b };
                            }
                        } else {
                            for (a, &b) in row.iter_mut().zip(values) {
                                *a = if *a < b { *a } else { b };
                            }
                        }
                    } else {
                        for (c, &index) in idx.iter().enumerate() {
                            let p = axis(index, width)? * inner + c;
                            out[p] = combine(out[p], values[c]);
                        }
                    }
                }
                return Ok(smallvec![scratch.value(shape, out)]);
            }
            let mut visit = |i: usize, j: usize| {
                if scatter {
                    out[j] = combine(out[j], updates[i]);
                } else {
                    out.push(src[j]);
                }
            };
            if !broadcast
                && !indices.is_empty()
                && dims[..a] == s[..a]
                && dims[a + 1..] == s[a + 1..]
            {
                for b in 0..outer {
                    for r in 0..count {
                        let start = (b * count + r) * inner;
                        for (c, &index) in indices[start..start + inner].iter().enumerate() {
                            let j = (b * width + axis(index, width)?) * inner + c;
                            visit(start + c, j);
                        }
                    }
                }
            } else {
                let visit_strided = |(i, &index): (usize, &i64)| -> Result<()> {
                    let row = axis(index, width)?;
                    let (mut rem, mut stride, mut j) = (i, 1, 0);
                    for d in (0..rank).rev() {
                        j += stride * if d == a { row } else { rem % dims[d] };
                        rem /= dims[d];
                        stride *= s[d];
                    }
                    visit(i, j);
                    Ok(())
                };
                if broadcast {
                    let view = ArrayViewD::from_shape(IxDyn(&x[1].shape), indices)?;
                    let expanded = view.broadcast(IxDyn(dims)).context("invalid broadcast")?;
                    expanded.iter().enumerate().try_for_each(visit_strided)?;
                } else {
                    indices.iter().enumerate().try_for_each(visit_strided)?;
                }
            }
        }
        "TopK" => {
            let a = axis_of(-1)?;
            let (outer, width, inner) = span(a)?;
            let k = usize::try_from(x[1].int()?)?;
            let largest = attr(node, "largest", 1);
            ensure!(
                k <= width && matches!(largest, 0 | 1) && node.output.len() == 2,
                "invalid TopK"
            );
            shape[a] = k;
            let len = size(&shape)?;
            out = scratch.buffer::<T>(len);
            let mut indices = scratch.buffer::<i64>(len);
            if len > 0 {
                let mut order = scratch.indices(width);
                order.extend(0..width);
                for b in 0..outer {
                    for c in 0..inner {
                        let row = &src[b * width * inner + c..];
                        let cmp = |&i: &usize, &j: &usize| {
                            let v = compare(row[i * inner], row[j * inner]);
                            (if largest == 1 { v.reverse() } else { v }).then_with(|| i.cmp(&j))
                        };
                        if k < width {
                            order.select_nth_unstable_by(k, cmp);
                        }
                        order[..k].sort_unstable_by(cmp);
                        for (j, &i) in order[..k].iter().enumerate() {
                            let pos = (b * k + j) * inner + c;
                            out[pos] = row[i * inner];
                            indices[pos] = i as i64;
                        }
                    }
                }
                scratch.recycle_indices(order);
            }
            return Ok(smallvec![
                scratch.value(shape.clone(), out),
                scratch.value(shape, indices),
            ]);
        }
        "NonZero" => {
            let count = src.iter().filter(|&&v| v != T::default()).count();
            let shape = Shape::from_slice(&[rank, count]);
            let mut out = scratch.buffer::<i64>(size(&shape)?);
            let mut c = 0;
            for (mut i, &v) in src.iter().enumerate() {
                if v == T::default() {
                    continue;
                }
                for d in (0..rank).rev() {
                    out[d * count + c] = (i % s[d]) as i64;
                    i /= s[d];
                }
                c += 1;
            }
            return Ok(smallvec![scratch.value(shape, out)]);
        }
        "Trilu" => {
            ensure!(rank >= 2, "expected matrices");
            let k = optional(x, 1).map(|v| v.int()).transpose()?.unwrap_or(0);
            let upper = attr(node, "upper", 1) != 0;
            let (h, w) = (s[rank - 2], s[rank - 1]);
            out = scratch.copy(src);
            if !out.is_empty() {
                for (i, row) in out.chunks_exact_mut(w).enumerate() {
                    let edge = ((i % h) as i64)
                        .saturating_add(k)
                        .saturating_add(i64::from(!upper))
                        .clamp(0, w as i64) as usize;
                    if upper {
                        row[..edge].fill(T::default());
                    } else {
                        row[edge..].fill(T::default());
                    }
                }
            }
        }
        "Concat" => {
            let a = axis_of(0)?;
            let (outer, _, inner) = span(a)?;
            shape[a] = 0;
            let mut rows = SmallVec::<[(&[T], usize); 32]>::with_capacity(x.len());
            for v in x {
                let t = &v.shape;
                ensure!(
                    t.len() == rank && s[..a] == t[..a] && s[a + 1..] == t[a + 1..],
                    "incompatible Concat"
                );
                shape[a] = shape[a].checked_add(t[a]).context("Concat overflow")?;
                rows.push((
                    read(v)?,
                    t[a].checked_mul(inner).context("Concat overflow")?,
                ));
            }
            let len = size(&shape)?;
            out = scratch.take(len);
            if len > 0 {
                for b in 0..outer {
                    for &(data, n) in &rows {
                        out.extend_from_slice(&data[b * n..(b + 1) * n]);
                    }
                }
            }
        }
        "Split" => {
            let a = axis_of(0)?;
            let (outer, width, inner) = span(a)?;
            let count = node.output.len();
            ensure!(count > 0, "empty Split");
            let parts = if let Some(parts) = optional(x, 1) {
                parts
                    .ints()?
                    .iter()
                    .copied()
                    .map(usize::try_from)
                    .collect::<std::result::Result<Shape, _>>()?
            } else {
                let n = width.div_ceil(count);
                ensure!(n * (count - 1) <= width, "invalid Split");
                let mut sizes = Shape::from_elem(n, count);
                sizes[count - 1] = width - n * (count - 1);
                sizes
            };
            ensure!(
                parts.len() == count
                    && parts.iter().try_fold(0usize, |x, &y| x.checked_add(y)) == Some(width),
                "invalid Split lengths"
            );
            let mut results = Results::with_capacity(count);
            let mut offset = 0;
            for n in parts {
                shape[a] = n;
                let len = size(&shape)?;
                let mut data = scratch.take(len);
                if len > 0 {
                    for r in 0..outer {
                        let j = (r * width + offset) * inner;
                        data.extend_from_slice(&src[j..j + n * inner]);
                    }
                }
                results.push(scratch.value(shape.clone(), data));
                offset += n;
            }
            return Ok(results);
        }
        "Slice" | "Transpose" | "Expand" => {
            let mut view = ArrayViewD::from_shape(IxDyn(s), src)?;
            if node.op == "Transpose" {
                let perm = if let Some(p) = node.attrs.iter().find(|a| a.name == "perm") {
                    p.ints
                        .iter()
                        .copied()
                        .map(usize::try_from)
                        .collect::<std::result::Result<Shape, _>>()?
                } else {
                    (0..rank).rev().collect()
                };
                ensure!(
                    perm.len() == rank && (0..rank).all(|d| perm.contains(&d)),
                    "invalid permutation"
                );
                view = view.permuted_axes(IxDyn(&perm));
                if !src.is_empty()
                    && !view.is_standard_layout()
                    && let Some(layout) = transpose_layout(s, &perm)
                {
                    let data = transpose(src, layout, scratch.take(src.len()), true);
                    return Ok(smallvec![
                        scratch.value(Shape::from_slice(view.shape()), data)
                    ]);
                }
            } else if node.op == "Slice" {
                let starts = x[1].ints()?;
                let ends = x[2].ints()?;
                let axes = optional(x, 3).map(|v| v.ints()).transpose()?;
                let steps = optional(x, 4).map(|v| v.ints()).transpose()?;
                let n = starts.len();
                ensure!(
                    n == ends.len()
                        && axes.is_none_or(|a| a.len() == n)
                        && steps.is_none_or(|a| a.len() == n),
                    "invalid Slice parameters"
                );
                let mut used = [false; 8];
                for j in 0..n {
                    let a = axis(axes.map_or(j as i64, |v| v[j]), rank)?;
                    let step = steps.map_or(1, |v| v[j]);
                    ensure!(!used[a] && step != 0, "invalid Slice axis or step");
                    used[a] = true;
                    let w = s[a] as i64;
                    if w == 0 {
                        continue;
                    }
                    let adjust = |i: i64| if i < 0 { i + w } else { i };
                    let start = adjust(starts[j]).clamp(0, w - i64::from(step < 0));
                    let end = adjust(ends[j]).clamp(-i64::from(step < 0), w);
                    if n == 1 && step == 1 && a > 0 && (start != 0 || end != w) {
                        let (_, width, inner) = span(a)?;
                        let count = (end - start).max(0) as usize;
                        shape[a] = count;
                        let data = slice_rows(
                            src,
                            width * inner,
                            start as usize * inner,
                            count * inner,
                            scratch,
                        );
                        return Ok(smallvec![scratch.value(shape, data)]);
                    }
                    let (lo, hi) = if step < 0 {
                        (end + 1, start + 1)
                    } else {
                        (start, end)
                    };
                    let (lo, hi) = if hi <= lo { (0, 0) } else { (lo, hi) };
                    let stride = step.clamp(-w, w) as isize;
                    view.slice_axis_inplace(
                        Axis(a),
                        Slice::new(lo as isize, Some(hi as isize), stride),
                    );
                }
            } else {
                let target = expand_shape(s, x[1].ints()?)?;
                let len = size(&target)?;
                if target == *s {
                    return Ok(smallvec![x[0].clone()]);
                }
                // Broadcast a column of indices across the last dimension.
                // The normal iterator retains general strided broadcasts.
                if rank > 0
                    && target.len() == rank
                    && s[rank - 1] == 1
                    && s[..rank - 1] == target[..rank - 1]
                {
                    let width = target[rank - 1];
                    out = scratch.take(len);
                    for &value in src {
                        out.resize(out.len() + width, value);
                    }
                    return Ok(smallvec![scratch.value(target, out)]);
                }
                let expanded = view
                    .broadcast(IxDyn(&target))
                    .context("invalid broadcast")?;
                out = scratch.take(len);
                out.extend(expanded.iter().copied());
                return Ok(smallvec![scratch.value(target, out)]);
            }
            shape = Shape::from_slice(view.shape());
            if let Some(data) = view.as_slice() {
                if data.len() == src.len() {
                    return Ok(smallvec![Value::new(shape, x[0].data.clone())]);
                }
                out = scratch.copy(data);
            } else {
                out = scratch.take(view.len());
                out.extend(view.iter().copied());
            }
        }
        "Tile" | "Pad" => {
            let pad = node.op == "Pad";
            let spec = x[1].ints()?;
            let mut before = [0i64; 8];
            let mut fill = T::default();
            let mode = node.string("mode", b"constant");
            let reflect = mode == b"reflect";
            if pad {
                ensure!(reflect || mode == b"constant", "unsupported padding mode");
                ensure!(!reflect || !s.contains(&0), "cannot reflect empty axis");
                let axes = optional(x, 3).map(|v| v.ints()).transpose()?;
                let n = axes.map_or(rank, |v| v.len());
                ensure!(spec.len() == 2 * n, "invalid padding");
                let mut used = [false; 8];
                for j in 0..n {
                    let a = axis(axes.map_or(j as i64, |v| v[j]), rank)?;
                    ensure!(!used[a], "repeated axis");
                    used[a] = true;
                    before[a] = spec[j];
                    shape[a] =
                        usize::try_from(s[a] as i128 + spec[j] as i128 + spec[n + j] as i128)?;
                }
                if let Some(v) = optional(x, 2) {
                    ensure!(v.len() == 1, "invalid pad value");
                    fill = read(v)?[0];
                }
            } else {
                ensure!(spec.len() == rank, "invalid repeats");
                for j in 0..rank {
                    shape[j] = s[j]
                        .checked_mul(usize::try_from(spec[j])?)
                        .context("Tile overflow")?;
                }
            }
            let len = size(&shape)?;
            out = scratch.take(len);
            if pad
                && let Some((&width, prefix)) = s.split_last()
                && width > 0
                && shape[..rank - 1] == *prefix
                && before[..rank - 1].iter().all(|&n| n == 0)
                && let Ok(left) = usize::try_from(before[rank - 1])
                && let Some(right) = shape[rank - 1]
                    .checked_sub(width)
                    .and_then(|n| n.checked_sub(left))
            {
                for row in src.chunks_exact(width) {
                    let border = |i| {
                        if reflect {
                            row[crate::backend::reflect(i, width)]
                        } else {
                            fill
                        }
                    };
                    out.extend((-(left as i64)..0).map(border));
                    out.extend_from_slice(row);
                    out.extend((width..width + right).map(|p| border(p as i64)));
                }
                return Ok(smallvec![scratch.value(shape, out)]);
            }
            'write: for i in 0..len {
                let (mut rem, mut stride, mut j) = (i, 1, 0);
                for d in (0..rank).rev() {
                    let p = rem % shape[d];
                    let pos = if pad {
                        let q = p as i128 - before[d] as i128;
                        if (0..s[d] as i128).contains(&q) {
                            q as usize
                        } else if reflect {
                            crate::backend::reflect(i64::try_from(q)?, s[d])
                        } else {
                            out.push(fill);
                            continue 'write;
                        }
                    } else {
                        p % s[d]
                    };
                    j += pos * stride;
                    rem /= shape[d];
                    stride *= s[d];
                }
                out.push(src[j]);
            }
        }
        _ => bail!("unsupported dynamic operation {}", node.op),
    }
    Ok(smallvec![scratch.value(shape, out)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::Attr;
    fn node(op: &str, axis: i64, count: usize) -> Node {
        Node {
            op: op.into(),
            output: vec![String::new(); count],
            attrs: vec![Attr {
                name: "axis".into(),
                i: axis,
                ..Default::default()
            }],
            ..Default::default()
        }
    }
    fn ints(v: &[i64]) -> Value {
        Value::new(vec![v.len()], v.to_vec())
    }

    #[test]
    fn adjacent_axis_groups_copy_complete_and_partial_tiles() -> Result<()> {
        let dims = [3, 137, 19, 11];
        let elements = dims.iter().product::<usize>();
        let data = (0..elements as i64).collect::<Vec<_>>();
        let x = Value::new(dims.to_vec(), data.clone());
        let view = ArrayViewD::from_shape(IxDyn(&dims), &data)?;
        for perm in [
            [0, 2, 1, 3],
            [0, 2, 3, 1],
            [1, 2, 0, 3],
            [3, 0, 1, 2],
            [3, 2, 0, 1],
        ] {
            let mut op = node("Transpose", 0, 1);
            op.attrs = vec![Attr {
                name: "perm".into(),
                ints: perm.map(|p| p as i64).to_vec(),
                ..Default::default()
            }];
            let y = eval(&op, &[&x])?;
            let expected = view.clone().permuted_axes(IxDyn(&perm));
            assert_eq!(y[0].shape.as_slice(), expected.shape());
            assert!(y[0].ints()?.iter().eq(expected.iter()));
        }
        let y = eval(
            &node("Slice", 0, 1),
            &[&x, &ints(&[1]), &ints(&[-1]), &ints(&[2])],
        )?;
        assert_eq!(y[0].shape.as_slice(), [3, 137, 17, 11]);
        let expected = data
            .as_chunks::<{ 19 * 11 }>()
            .0
            .iter()
            .flat_map(|row| &row[11..18 * 11]);
        assert!(y[0].ints()?.iter().eq(expected));
        Ok(())
    }

    fn step(name: &str, inputs: Vec<usize>, output: usize) -> Step {
        let mut n = node(name, i64::from(name == "Concat"), 1);
        n.input.resize(inputs.len(), String::new());
        Step {
            node: n,
            inputs,
            outputs: vec![output],
            release: vec![],
            body: None,
            kernel: Default::default(),
        }
    }

    #[test]
    fn row_chain_preserves_repetition_order_and_checks_unused_rows() -> Result<()> {
        let values = vec![
            Value::new(vec![2, 1], vec![7f32, 13.]),
            ints(&[-1, 0, 1]),
            Value::new(vec![3, 2], vec![0f32, 1., 2., 3., 4., 5.]),
            ints(&[0, -1, 0]),
            Value::new(vec![3, 1], vec![1e20f32, -1e20, 1.]),
            ints(&[0]),
        ];
        let slots = Slots {
            values,
            constants: vec![true; 6],
            ..Default::default()
        };
        let uses = (6..10).map(|id| (id, 1)).collect();
        for mean in [false, true] {
            let mut steps = vec![
                step("Gather", vec![0, 1], 6),
                step("Concat", vec![2, 6], 7),
                step("Gather", vec![7, 3], 8),
                step("Concat", vec![4, 8], 9),
            ];
            if mean {
                steps.push(step("ReduceMean", vec![9, 5], 10));
            }
            fuse(&mut steps, &uses, &slots);
            assert_eq!(steps.len(), 1);
            let mut args: Vec<_> = steps[0]
                .inputs
                .iter()
                .map(|&id| &slots.values[id])
                .collect();
            let y = eval(&steps[0].node, &args)?;
            if mean {
                assert_eq!(y[0].shape.as_slice(), [1, 4]);
                assert_eq!(y[0].floats()?, &[1. / 3., 4. / 3., 7. / 3., 13.]);
            } else {
                assert_eq!(y[0].shape.as_slice(), [3, 4]);
                assert_eq!(
                    y[0].floats()?,
                    &[1e20, 0., 1., 13., -1e20, 4., 5., 13., 1., 0., 1., 13.]
                );
            }
            let bad = ints(&[1, 2, 1]);
            args[3] = &bad;
            assert!(eval(&steps[0].node, &args).is_err());
        }
        Ok(())
    }

    #[test]
    fn private_fill_and_expanded_indices_match_materialized_scatter() -> Result<()> {
        let mut steps = vec![
            step("ConstantOfShape", vec![0, 1], 5),
            step("Expand", vec![2, 3], 6),
            step("ScatterElements", vec![5, 6, 4], 7),
        ];
        steps[2].node.attrs.push(Attr {
            name: "reduction".into(),
            s: b"max".to_vec(),
            ..Default::default()
        });
        let slots = Slots::default();
        fuse(&mut steps, &HashMap::from([(5, 1), (6, 2)]), &slots);
        assert_eq!(steps.len(), 3);
        fuse(&mut steps, &HashMap::from([(5, 1), (6, 1)]), &slots);
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].inputs, [1, 2, 4, 0, 3]);
        let op = &steps[0].node;
        let base = Value::new(vec![2, 3], vec![-4i64; 6]);
        let updates = Value::new(vec![3, 3], (0i64..9).collect::<Vec<_>>());
        let target = ints(&[3, 3]);
        for shape in [vec![3, 1], vec![1, 3]] {
            let ids = Value::new(shape, vec![-1i64, 0, 0]);
            let rows = eval(&node("Expand", 0, 1), &[&ids, &target])?;
            let reference = eval(op, &[&base, &rows[0], &updates])?;
            let result = eval(op, &[&ints(&[-4]), &ids, &updates, &ints(&[2, 3]), &target])?;
            assert_eq!(result[0].ints()?, reference[0].ints()?);
        }
        Ok(())
    }

    #[test]
    fn scatter_mixed_rows_and_expanded_indices() -> Result<()> {
        let x = Value::new(vec![2, 9], vec![0i64; 18]);
        let i = Value::new(
            vec![3, 9],
            [vec![1i64; 9], vec![-1; 9], vec![0, 1, 0, 1, 0, 1, 0, 1, 0]].concat(),
        );
        let updates = Value::new(vec![3, 9], (1i64..=27).collect::<Vec<_>>());
        let mut op = node("ScatterElements", 0, 1);
        op.attrs.push(Attr {
            name: "reduction".into(),
            s: b"max".to_vec(),
            ..Default::default()
        });
        let y = eval(&op, &[&x, &i, &updates])?;
        assert_eq!(
            y[0].ints()?,
            &[
                19, 0, 21, 0, 23, 0, 25, 0, 27, 10, 20, 12, 22, 14, 24, 16, 26, 18
            ]
        );
        Ok(())
    }

    #[test]
    fn parallel_gather_rejects_bad_rows_before_publishing_the_result() -> Result<()> {
        let rows = 8193;
        let source = Value::new(vec![2, 128], (0..256).map(|p| p as f32).collect::<Vec<_>>());
        let mut positions = vec![0i64; rows];
        positions[rows - 1] = -3;
        let gather = node("Gather", 0, 1);
        assert!(eval(&gather, &[&source, &ints(&positions)]).is_err());
        positions[rows - 1] = -1;
        let out = eval(&gather, &[&source, &ints(&positions)])?;
        assert_eq!(out[0].shape.as_slice(), [rows, 128]);
        let data = out[0].floats()?;
        assert_eq!(&data[..128], &source.floats()?[..128]);
        assert_eq!(&data[(rows - 1) * 128..], &source.floats()?[128..]);
        Ok(())
    }

    #[test]
    fn exact_unique_and_inverse() -> Result<()> {
        let v = 1i64 << 54;
        let x = ints(&[v + 1, v, -7, v + 1, -7]);
        let mut op = node("Unique", 0, 4);
        op.attrs.clear();
        let y = eval(&op, &[&x])?;
        assert_eq!(y[0].ints()?, &[-7, v, v + 1]);
        assert_eq!(y[1].ints()?, &[2, 1, 0]);
        assert_eq!(y[2].ints()?, &[2, 1, 0, 2, 0]);
        assert_eq!(y[3].ints()?, &[2, 1, 2]);
        op.attrs.push(Attr {
            name: "sorted".into(),
            i: 0,
            ..Default::default()
        });
        let z = eval(&op, &[&x])?;
        assert_eq!(z[0].ints()?, &[v + 1, v, -7]);
        assert_eq!(z[2].ints()?, &[0, 1, 2, 0, 2]);
        Ok(())
    }
    #[test]
    fn unique_reuses_workspace_with_partial_outputs() -> Result<()> {
        let mut scratch = Scratch::default();
        let mut op = node("Unique", 0, 4);
        op.attrs[0].name = "sorted".into();
        for count in [1, 2, 4, 3] {
            op.output.resize(count, String::new());
            for input in [&[5, 3, 5][..], &[], &[2, 1, 2]] {
                let mut out = with_scratch(&op, &[&ints(input)], &mut scratch)?;
                assert_eq!(out.len(), count);
                for (value, expected) in
                    out.iter_mut()
                        .zip([&input[..input.len().min(2)], &[0, 1], &[0, 1, 0], &[2, 1]])
                {
                    assert_eq!(
                        value.ints()?,
                        if input.is_empty() { &[][..] } else { expected }
                    );
                    scratch.release(&mut value.data);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn scatter_and_gather_with_negative_indices() -> Result<()> {
        let x = Value::new(vec![2, 2], vec![f32::NEG_INFINITY; 4]);
        let i = Value::new(vec![3, 2], vec![0i64, -1, 0, -1, 1, 0]);
        let updates = Value::new(vec![3, 2], vec![4f32, -2., 2., -3., 5., 8.]);
        let mut op = node("ScatterElements", 0, 1);
        op.attrs.push(Attr {
            name: "reduction".into(),
            s: b"max".to_vec(),
            ..Default::default()
        });
        let y = eval(&op, &[&x, &i, &updates])?;
        assert_eq!(y[0].floats()?, &[4., 8., 5., -2.]);
        let z = eval(&node("GatherElements", 0, 1), &[&y[0], &i])?;
        assert_eq!(z[0].floats()?, &[4., -2., 4., -2., 5., 8.]);
        let g = eval(&node("Gather", -1, 1), &[&y[0], &ints(&[-1, 0])])?;
        assert_eq!(g[0].floats()?, &[8., 4., -2., 5.]);
        assert!(eval(&node("Gather", 0, 1), &[&y[0], &ints(&[-3])]).is_err());
        Ok(())
    }
    #[test]
    fn smallest_topk_breaks_ties_by_original_position() -> Result<()> {
        let mut op = node("TopK", 0, 2);
        op.attrs.push(Attr {
            name: "largest".into(),
            i: 0,
            ..Default::default()
        });
        let x = Value::new(vec![3, 2], vec![5i64, 3, 1, 3, 1, 2]);
        let y = eval(&op, &[&x, &ints(&[2])])?;
        assert_eq!(y[0].ints()?, &[1, 2, 1, 3]);
        assert_eq!(y[1].ints()?, &[1, 2, 2, 0]);
        Ok(())
    }
    #[test]
    fn reverse_and_empty_slices() -> Result<()> {
        let n = node("Slice", 0, 1);
        let x = ints(&[7, 4, 0, 1, 3]);
        let y = eval(
            &n,
            &[
                &x,
                &ints(&[i64::MAX]),
                &ints(&[i64::MIN]),
                &ints(&[0]),
                &ints(&[-2]),
            ],
        )?;
        assert_eq!(y[0].ints()?, &[3, 0, 7]);
        let empty = eval(&n, &[&x, &ints(&[0]), &ints(&[0])])?;
        assert_eq!(empty[0].shape.as_slice(), [0]);
        let z = eval(&node("Concat", 0, 1), &[&empty[0], &ints(&[-1])])?;
        assert_eq!(z[0].ints()?, &[-1]);
        Ok(())
    }
    #[test]
    fn range_expand_transpose_and_split() -> Result<()> {
        let v = 1i64 << 54;
        let x = eval(
            &node("Range", 0, 1),
            &[&ints(&[v]), &ints(&[v - 6]), &ints(&[-2])],
        )?;
        let y = eval(&node("Expand", 0, 1), &[&x[0], &ints(&[2, 1])])?;
        assert_eq!(y[0].shape.as_slice(), [2, 3]);
        let t = eval(&node("Transpose", 0, 1), &[&y[0]])?;
        let z = eval(&node("Split", 0, 2), &[&t[0], &ints(&[1, 2])])?;
        assert_eq!(z[0].ints()?, &[v, v]);
        assert_eq!(z[1].ints()?, &[v - 2, v - 2, v - 4, v - 4]);
        Ok(())
    }
    #[test]
    fn triangle_nonzero_tile_and_pad() -> Result<()> {
        let v = Value::new(vec![2, 3], vec![true; 6]);
        let t = eval(&node("Trilu", 0, 1), &[&v, &ints(&[1])])?;
        let z = eval(&node("NonZero", 0, 1), &[&t[0]])?;
        assert_eq!(z[0].ints()?, &[0, 0, 1, 1, 2, 2]);
        let tiled = eval(&node("Tile", 0, 1), &[&ints(&[3, 4]), &ints(&[2])])?;
        let p = eval(
            &node("Pad", 0, 1),
            &[&tiled[0], &ints(&[2, -1]), &ints(&[1])],
        )?;
        assert_eq!(p[0].ints()?, &[1, 1, 3, 4, 3]);
        Ok(())
    }
}
