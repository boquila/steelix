//! Row-major reductions. Integer sums and prefixes never pass through FP32.
use super::*;
use rayon::prelude::*;

pub(super) fn standardize(
    v: &Value,
    (dim, epsilon): (i64, f32),
    scratch: &mut Scratch,
) -> Result<Value> {
    let d = axis(dim, v.shape.len())?;
    let width = v.shape[d];
    ensure!(width != 0, "mean of empty axis");
    let inner = size(&v.shape[d + 1..])?;
    let slab = (width * inner).max(1);
    let data = v.floats()?;
    let mut out = scratch.buffer(data.len());
    out.par_chunks_exact_mut(slab)
        .zip(data.par_chunks_exact(slab))
        .with_min_len((4096 / slab).max(1))
        .for_each(|(dst, x)| {
            if inner == 1 {
                let mean = x.iter().sum::<f32>() / width as f32;
                let variance =
                    x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
                let scale = (variance + epsilon).sqrt();
                for (to, &a) in dst.iter_mut().zip(x) {
                    *to = (a - mean) / scale;
                }
                return;
            }
            for j in 0..inner {
                let mean = x[j..].iter().step_by(inner).sum::<f32>() / width as f32;
                let mut sum = 0.;
                for (to, &a) in dst[j..].iter_mut().zip(&x[j..]).step_by(inner) {
                    *to = a - mean;
                    sum += *to * *to;
                }
                let scale = (sum / width as f32 + epsilon).sqrt();
                for a in dst[j..].iter_mut().step_by(inner) {
                    *a /= scale;
                }
            }
        });
    Ok(scratch.value(v.shape.clone(), out))
}

pub(super) fn eval(node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    let v = x.first().context("missing reduction input")?;
    let rank = v.shape.len();
    let mut axes: Shape = match node.op.as_str() {
        "ArgMax" => smallvec![axis(attr(node, "axis", 0), rank)?],
        "CumSum" => smallvec![axis(x.get(1).context("missing CumSum axis")?.int()?, rank)?],
        _ => {
            let raw = if let Some(a) = optional(x, 1) {
                a.ints()?
            } else {
                node.attrs
                    .iter()
                    .find(|a| a.name == "axes")
                    .map_or(&[][..], |a| &a.ints)
            };
            if raw.is_empty() {
                if attr(node, "noop_with_empty_axes", 0) != 0 {
                    // Skip the reduction, but keep ReduceL2's square and root.
                    if node.op != "ReduceL2" {
                        return Ok((*v).clone());
                    }
                    Shape::new()
                } else {
                    (0..rank).collect()
                }
            } else {
                raw.iter()
                    .map(|&a| axis(a, rank))
                    .collect::<Result<Shape>>()?
            }
        }
    };
    axes.sort_unstable();
    ensure!(
        axes.windows(2).all(|a| a[0] != a[1]),
        "duplicate reduction axes"
    );
    match &v.data {
        Data::I(data) => reduce(node, v.shape.clone(), &axes, data.as_slice(), scratch),
        Data::F(data) => reduce(node, v.shape.clone(), &axes, data.as_slice(), scratch),
        Data::D(data) => reduce(node, v.shape.clone(), &axes, data.as_slice(), scratch),
        _ => bail!("expected numeric reduction"),
    }
}

trait Number: Element + PartialOrd {
    const LOW: Self;
    const HIGH: Self;
    fn add(self, other: Self) -> Self;
    fn square(self) -> Self;
    fn root(self) -> Self;
    fn divide(self, n: usize) -> Self;
}
impl Number for i64 {
    const LOW: Self = i64::MIN;
    const HIGH: Self = i64::MAX;
    fn add(self, b: Self) -> Self {
        self.wrapping_add(b)
    }
    fn square(self) -> Self {
        self.wrapping_mul(self)
    }
    fn root(self) -> Self {
        self.max(0).isqrt()
    }
    fn divide(self, n: usize) -> Self {
        self / n as i64
    }
}
macro_rules! float {
    ($t:ty) => {
        impl Number for $t {
            const LOW: Self = Self::NEG_INFINITY;
            const HIGH: Self = Self::INFINITY;
            fn add(self, b: Self) -> Self {
                self + b
            }
            fn square(self) -> Self {
                self * self
            }
            fn root(self) -> Self {
                self.sqrt()
            }
            fn divide(self, n: usize) -> Self {
                self / n as Self
            }
        }
    };
}
float!(f32);
float!(f64);

fn reduce<T: Number>(
    node: &Node,
    mut shape: Shape,
    axes: &[usize],
    src: &[T],
    scratch: &mut Scratch,
) -> Result<Value> {
    let op = node.op.as_str();
    let keep = attr(node, "keepdims", 1) != 0;
    let last = attr(node, "select_last_index", 0) != 0;
    if op == "CumSum" {
        let a = axes[0];
        let width = shape[a];
        let inner = size(&shape[a + 1..])?;
        let mut out = scratch.copy(src);
        let reverse = attr(node, "reverse", 0) != 0;
        let exclusive = attr(node, "exclusive", 0) != 0;
        if !src.is_empty() {
            for slab in out.chunks_exact_mut(width * inner) {
                for j in 0..inner {
                    let mut sum = T::default();
                    for i in 0..width {
                        let p = (if reverse { width - 1 - i } else { i }) * inner + j;
                        let next = sum.add(slab[p]);
                        slab[p] = if exclusive { sum } else { next };
                        sum = next;
                    }
                }
            }
        }
        return Ok(scratch.value(shape, out));
    }
    let initial = match op {
        "ReduceMin" => T::HIGH,
        "ReduceMax" => T::LOW,
        "ArgMax" | "ReduceSum" | "ReduceMean" | "ReduceL2" => T::default(),
        _ => bail!("unsupported reduction {op}"),
    };
    let mut previous: Option<Vec<T>> = None;
    let mut count = 1;
    let mut square = op == "ReduceL2";
    // Collapse adjacent axes into one pass. Descending order preserves
    // positions of the remaining axes when keepdims is false.
    let mut end = axes.len();
    while end > 0 {
        let data = previous.as_deref().unwrap_or(src);
        let high = axes[end - 1];
        end -= 1;
        while end > 0 && axes[end - 1] + 1 == axes[end] {
            end -= 1
        }
        let low = axes[end];
        let width = size(&shape[low..=high])?;
        let inner = size(&shape[high + 1..])?;
        count *= width;
        if keep {
            shape[low..=high].fill(1)
        } else {
            shape.drain(low..=high);
        }
        let len = size(&shape)?;
        if op == "ArgMax" {
            ensure!(width > 0, "ArgMax on empty axis");
            let mut out = scratch.buffer::<i64>(len);
            for (p, index) in out.iter_mut().enumerate() {
                let start = p / inner * width * inner + p % inner;
                let mut max = data[start];
                for i in 1..width {
                    let v = data[start + i * inner];
                    if v > max || (last && v == max) {
                        max = v;
                        *index = i as i64;
                    }
                }
            }
            return Ok(scratch.value(shape, out));
        }
        let mut out = scratch.take(len);
        out.resize(len, initial);
        if inner == 1 && !data.is_empty() {
            // Choose the reduction once per contiguous row. Keep the
            // summation order fixed even when rows run on different workers.
            let row = |(dst, values): (&mut T, &[T])| {
                *dst = match op {
                    "ReduceMin" => values
                        .iter()
                        .copied()
                        .fold(initial, |a, b| if a < b { a } else { b }),
                    "ReduceMax" => values
                        .iter()
                        .copied()
                        .fold(initial, |a, b| if a > b { a } else { b }),
                    _ if square => values
                        .iter()
                        .copied()
                        .fold(initial, |a, b| a.add(b.square())),
                    _ => values.iter().copied().fold(initial, T::add),
                };
            };
            if data.len() >= 65536 && len >= 8 {
                out.par_iter_mut()
                    .zip(data.par_chunks_exact(width))
                    .with_min_len((4096 / width).max(1))
                    .for_each(row);
            } else {
                out.iter_mut().zip(data.chunks_exact(width)).for_each(row);
            }
        } else if !data.is_empty() {
            for (slab, row) in data
                .chunks_exact(width * inner)
                .zip(out.chunks_exact_mut(inner))
            {
                for values in slab.chunks_exact(inner) {
                    for (dst, &v) in row.iter_mut().zip(values) {
                        *dst = match op {
                            "ReduceMin" => {
                                if *dst < v {
                                    *dst
                                } else {
                                    v
                                }
                            }
                            "ReduceMax" => {
                                if *dst > v {
                                    *dst
                                } else {
                                    v
                                }
                            }
                            _ if square => dst.add(v.square()),
                            _ => dst.add(v),
                        };
                    }
                }
            }
        }
        square = false;
        if let Some(old) = previous.replace(out) {
            scratch.recycle(old);
        }
    }
    let mut out = previous.unwrap_or_else(|| scratch.copy(src));
    if op == "ReduceMean" {
        ensure!(count > 0, "mean of empty axis");
        for v in &mut out {
            *v = v.divide(count);
        }
    } else if op == "ReduceL2" {
        for v in &mut out {
            *v = if square { v.square() } else { *v }.root();
        }
    }
    Ok(scratch.value(shape, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::Attr;
    fn eval(node: &Node, x: &[&Value]) -> Result<Value> {
        super::eval(node, x, &mut Scratch::default())
    }

    fn op(name: &str, attrs: &[(&str, i64)]) -> Node {
        Node {
            op: name.into(),
            attrs: attrs
                .iter()
                .map(|&(name, i)| Attr {
                    name: name.into(),
                    i,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }
    #[test]
    fn exact_sums_and_reverse_exclusive_prefixes() -> Result<()> {
        let k = 1i64 << 54;
        let x = Value::new(vec![3, 2], vec![k, 2, 1, -1, 2, 4]);
        let a = Value::new(vec![1], vec![0i64]);
        let y = eval(&op("ReduceSum", &[("keepdims", 0)]), &[&x, &a])?;
        assert_eq!(y.shape.as_slice(), [2]);
        assert_eq!(y.ints()?, &[k + 3, 5]);
        let z = eval(
            &op("CumSum", &[("exclusive", 1), ("reverse", 1)]),
            &[&x, &a],
        )?;
        assert_eq!(z.ints()?, &[3, 3, 2, 4, 0, 0]);
        Ok(())
    }
    #[test]
    fn noncontiguous_axes_and_scalar_reductions() -> Result<()> {
        let x = Value::new(vec![2, 2, 2], vec![1f32, 2., 5., 4., 3., 1., -2., 8.]);
        let a = Value::new(vec![2], vec![-1i64, 0]);
        let mean = eval(&op("ReduceMean", &[]), &[&x, &a])?;
        assert_eq!(mean.shape.as_slice(), [1, 2, 1]);
        assert_eq!(mean.floats()?, &[1.75, 3.75]);
        let l2 = eval(&op("ReduceL2", &[]), &[&x, &a])?;
        assert_eq!(l2.floats()?, &[15f32.sqrt(), 109f32.sqrt()]);
        let min = eval(&op("ReduceMin", &[("keepdims", 0)]), &[&x])?;
        assert!(min.shape.is_empty());
        assert_eq!(min.floats()?, &[-2.]);
        Ok(())
    }
    #[test]
    fn empty_axes_skip_only_the_reduction() -> Result<()> {
        let x = Value::new(vec![2], vec![-3f32, 4.]);
        let axes = Value::new(vec![0], Vec::<i64>::new());
        let attrs = [("noop_with_empty_axes", 1)];
        for inputs in [&[&x][..], &[&x, &axes][..]] {
            let l2 = eval(&op("ReduceL2", &attrs), inputs)?;
            assert_eq!(l2.shape.as_slice(), [2]);
            assert_eq!(l2.floats()?, &[3., 4.]);
            let sum = eval(&op("ReduceSum", &attrs), inputs)?;
            assert_eq!(sum.floats()?, x.floats()?);
        }
        Ok(())
    }
    #[test]
    fn argmax_ties_on_strided_axis() -> Result<()> {
        let x = Value::new(vec![3, 2], vec![1i64, 4, 2, 3, 2, 4]);
        let y = eval(&op("ArgMax", &[]), &[&x])?;
        assert_eq!(y.ints()?, &[1, 0]);
        let z = eval(&op("ArgMax", &[("select_last_index", 1)]), &[&x])?;
        assert_eq!(z.ints()?, &[2, 2]);
        Ok(())
    }
}
