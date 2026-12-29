use super::*;
use crate::backend::{Activation, Map, Op};
use ndarray::{ArrayViewD, IxDyn, Zip};

fn output<T: Element>(
    scratch: &mut Scratch,
    shape: Shape,
    values: impl ExactSizeIterator<Item = T>,
) -> Value {
    let mut out = scratch.take::<T>(values.len());
    out.extend(values);
    scratch.value(shape, out)
}

fn broadcast(x: &[&Value]) -> Result<Shape> {
    let mut shape: Shape = smallvec![1; x.iter().map(|v| v.shape.len()).max().unwrap_or(0)];
    for v in x {
        for (d, &n) in shape.iter_mut().rev().zip(v.shape.iter().rev()) {
            ensure!(
                *d == 1 || n == 1 || *d == n,
                "incompatible shapes {:?} and {:?}",
                shape,
                v.shape
            );
            if n != 1 {
                *d = n;
            }
        }
    }
    size(&shape)?;
    Ok(shape)
}

// Group equal suffixes into one contiguous loop, even when a middle
// dimension broadcasts. The singleton operand can be on either side.
fn broadcast_rows<A: Copy, B>(
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    a: &[A],
    b: &[A],
    out: &mut Vec<B>,
    f: &impl Fn(A, A) -> B,
) {
    if sa == sb {
        out.extend(a.iter().zip(b).map(|(&a, &b)| f(a, b)));
    } else if a.len() == 1 && sb == shape {
        out.extend(b.iter().map(|&b| f(a[0], b)));
    } else if b.len() == 1 && sa == shape {
        out.extend(a.iter().map(|&a| f(a, b[0])));
    } else {
        let row = |s: &[usize], len| {
            if s.len() == shape.len() && s[0] > 1 {
                len / shape[0]
            } else {
                0
            }
        };
        let (da, db) = (row(sa, a.len()), row(sb, b.len()));
        let len = shape.len() - 1;
        for i in 0..shape[0] {
            let a = if da == 0 { a } else { &a[i * da..][..da] };
            let b = if db == 0 { b } else { &b[i * db..][..db] };
            broadcast_rows(
                &shape[1..],
                &sa[sa.len().saturating_sub(len)..],
                &sb[sb.len().saturating_sub(len)..],
                a,
                b,
                out,
                f,
            );
        }
    }
}

fn binary<A: Copy, B: Element>(
    a: &[A],
    b: &[A],
    x: &[&Value],
    scratch: &mut Scratch,
    f: impl Fn(A, A) -> B,
) -> Result<Value> {
    let shape = broadcast(x)?;
    let len = size(&shape)?;
    let mut out = scratch.take(len);
    if len != 0 {
        broadcast_rows(&shape, &x[0].shape, &x[1].shape, a, b, &mut out, &f);
    }
    Ok(scratch.value(shape, out))
}

fn pair(n: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    ensure!(x.len() == 2, "expected two operands");
    let op = n.op.as_str();
    macro_rules! compare {
        ($a:expr,$b:expr,$($k:literal => $f:expr),*) => {
            match op {
                "Greater"=>binary($a,$b,x,scratch,|a,b| a>b),
                "Less"=>binary($a,$b,x,scratch,|a,b| a<b),
                "LessOrEqual"=>binary($a,$b,x,scratch,|a,b| a<=b),
                "GreaterOrEqual"=>binary($a,$b,x,scratch,|a,b| a>=b),
                "Equal"=>binary($a,$b,x,scratch,|a,b| a==b),
                $($k=>binary($a,$b,x,scratch,$f),)*
                _=>bail!("unsupported binary operator {op}")
            }
        }
    }
    macro_rules! real {
        ($a:expr,$b:expr,$ty:ty) => {
            compare!($a,$b,"Add"=>|a,b| a+b,"Sub"=>|a,b| a-b,"Mul"=>|a,b| a*b,"Div"=>|a,b| a/b,"Min"=><$ty>::min,"Max"=><$ty>::max,"Pow"=><$ty>::powf)
        }
    }
    match (&x[0].data, &x[1].data) {
        (Data::F(a), Data::F(b)) => real!(a, b, f32),
        (Data::D(a), Data::D(b)) => real!(a, b, f64),
        (Data::B(a), Data::B(b)) => compare!(a,b,"And"=>|a,b| a&&b,"Or"=>|a,b| a||b),
        (Data::I(a), Data::I(b)) => {
            ensure!(
                !matches!(op, "Div" | "Mod") || !b.contains(&0),
                "integer division by zero"
            );
            let fmod = attr(n, "fmod", 0) != 0;
            compare!(a,b,"Add"=>i64::wrapping_add,"Sub"=>i64::wrapping_sub,"Mul"=>i64::wrapping_mul,
            "Div"=>i64::wrapping_div,"Min"=>i64::min,"Max"=>i64::max,
            "Mod"=>|a,b| {
                let r=a.wrapping_rem(b);
                if !fmod && r!=0 && (r<0)!=(b<0) {r+b} else {r}
            })
        }
        _ => bail!("incompatible operands for {op}"),
    }
}

fn select(x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    let [c, a, b] = x else {
        bail!("expected three operands")
    };
    let Data::B(cond) = &c.data else {
        bail!("expected boolean condition")
    };
    let shape = broadcast(x)?;
    if let (Data::F(u), Data::F(v)) = (&a.data, &b.data)
        && u.len() == 1
        && b.shape == shape
        && !cond.is_empty()
        && shape.ends_with(&c.shape[c.shape.iter().take_while(|&&d| d == 1).count()..])
    {
        use rayon::prelude::*;
        let mut out = scratch.buffer(v.len());
        out.par_chunks_mut(cond.len())
            .zip(v.par_chunks(cond.len()))
            .for_each(|(out, values)| {
                for ((dst, &v), &c) in out.iter_mut().zip(values).zip(cond.iter()) {
                    *dst = if c { u[0] } else { v };
                }
            });
        return Ok(scratch.value(shape, out));
    }
    let cond = ArrayViewD::from_shape(IxDyn(&c.shape), cond.as_slice())?;
    macro_rules! choose {
        ($u:expr,$v:expr) => {{
            let u = ArrayViewD::from_shape(IxDyn(&a.shape), $u.as_slice())?;
            let v = ArrayViewD::from_shape(IxDyn(&b.shape), $v.as_slice())?;
            let mut out = scratch.buffer(size(&shape)?);
            let dst = ndarray::ArrayViewMutD::from_shape(IxDyn(&shape), &mut out)?;
            Zip::from(dst)
                .and_broadcast(&cond)
                .and_broadcast(&u)
                .and_broadcast(&v)
                .for_each(|o, &c, &a, &b| *o = if c { a } else { b });
            scratch.value(shape, out)
        }};
    }
    Ok(match (&a.data, &b.data) {
        (Data::F(u), Data::F(v)) => choose!(u, v),
        (Data::I(u), Data::I(v)) => choose!(u, v),
        (Data::B(u), Data::B(v)) => choose!(u, v),
        _ => bail!("incompatible Where inputs"),
    })
}

fn cast(v: &Value, to: i64, scratch: &mut Scratch) -> Result<Value> {
    macro_rules! convert {
        ($items:expr, $ty:ty) => {{
            let values = $items;
            let shape = v.shape.clone();
            match to {
                1 => output(scratch, shape, values.map(|v| v as f32)),
                7 => output(scratch, shape, values.map(|v| v as i64)),
                9 => output(scratch, shape, values.map(|v| v != 0 as $ty)),
                11 => output(scratch, shape, values.map(|v| v as f64)),
                _ => bail!("unsupported Cast type {to}"),
            }
        }};
    }
    Ok(match (&v.data, to) {
        (Data::I(_), 7) | (Data::F(_), 1) | (Data::D(_), 11) | (Data::B(_), 9) => v.clone(),
        (Data::I(a), _) => convert!(a.iter().copied(), i64),
        (Data::F(a), _) => convert!(a.iter().copied(), f32),
        (Data::D(a), _) => convert!(a.iter().copied(), f64),
        (Data::B(a), _) => convert!(a.iter().copied().map(u8::from), u8),
        _ => bail!("missing cast input"),
    })
}

fn view(n: &Node, x: &[&Value]) -> Result<Value> {
    let v = x[0];
    let rank = v.shape.len();
    let mut shape = v.shape.clone();
    match n.op.as_str() {
        "Flatten" => {
            let i = attr(n, "axis", 1);
            let d = if i == rank as i64 {
                rank
            } else {
                axis(i, rank)?
            };
            shape = smallvec![size(&shape[..d])?, size(&shape[d..])?];
        }
        "Reshape" => {
            ensure!(
                x.get(1).context("missing shape")?.len() <= 8,
                "rank exceeds eight"
            );
            let mut infer = None;
            shape.clear();
            for (i, &d) in x
                .get(1)
                .context("missing shape")?
                .ints()?
                .iter()
                .enumerate()
            {
                shape.push(match d {
                    -1 => {
                        ensure!(infer.replace(i).is_none(), "multiple inferred dimensions");
                        1
                    }
                    0 if attr(n, "allowzero", 0) == 0 => {
                        *v.shape.get(i).context("invalid zero dimension")?
                    }
                    _ => usize::try_from(d)?,
                });
            }
            if let Some(i) = infer {
                shape[i] = v
                    .len()
                    .checked_div(size(&shape)?)
                    .context("ambiguous dimension")?;
            }
        }
        "Unsqueeze" => {
            let axes = x.get(1).context("missing axes")?.ints()?;
            ensure!(rank + axes.len() <= 8, "rank exceeds eight");
            let mut dims = axes
                .iter()
                .map(|&i| axis(i, rank + axes.len()))
                .collect::<Result<Shape>>()?;
            dims.sort_unstable();
            ensure!(dims.windows(2).all(|p| p[0] != p[1]), "repeated axis");
            for i in dims {
                shape.insert(i, 1);
            }
        }
        "Squeeze" => {
            if let Some(a) = x.get(1) {
                for &i in a.ints()? {
                    let d = axis(i, rank)?;
                    ensure!(shape[d] == 1, "cannot squeeze axis");
                    shape[d] = usize::MAX;
                }
                shape.retain(|d| *d != usize::MAX);
            } else {
                shape.retain(|d| *d != 1);
            }
        }
        _ => {}
    }
    ensure!(
        size(&shape)? == v.len(),
        "invalid reshape {:?} to {:?}",
        v.shape,
        shape
    );
    Ok(Value::new(shape, v.data.clone()))
}
fn mapped(n: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    let v = x[0];
    let a = v.floats()?;
    let width = *v.shape.last().unwrap_or(&1);
    let op = match n.op.as_str() {
        "LayerNormalization" => {
            ensure!(
                (2..=3).contains(&x.len())
                    && width > 0
                    && attr(n, "stash_type", 1) == 1
                    && axis(attr(n, "axis", -1), v.shape.len())? + 1 == v.shape.len(),
                "invalid normalization"
            );
            let norm = Op::LayerNorm {
                width,
                epsilon: float_attr(n, "epsilon", 1e-5),
            };
            // Only a trailing vector can be applied identically to every row.
            if x.len() == 3
                && x[1..].iter().all(|p| {
                    p.shape.len() <= v.shape.len()
                        && p.shape.last() == Some(&width)
                        && p.len() == width
                        && matches!(p.data, Data::F(_))
                })
            {
                norm
            } else {
                ensure!(broadcast(x)? == v.shape, "invalid normalization parameters");
                let mut out = scratch.buffer(a.len());
                let mut ones = scratch.take::<f32>(width);
                ones.resize(width, 1.);
                let zeros = scratch.buffer(width);
                crate::cpu::execute(&norm, |i| [a, &ones, &zeros][i], &mut out);
                scratch.recycle(ones);
                scratch.recycle(zeros);
                let mut dst = ndarray::ArrayViewMutD::from_shape(IxDyn(&v.shape), &mut out)?;
                let scale = ArrayViewD::from_shape(IxDyn(&x[1].shape), x[1].floats()?)?;
                dst *= &scale;
                if let Some(b) = optional(x, 2) {
                    dst += &ArrayViewD::from_shape(IxDyn(&b.shape), b.floats()?)?;
                }
                return Ok(scratch.value(v.shape.clone(), out));
            }
        }
        "Softmax" => {
            let d = axis(attr(n, "axis", -1), v.shape.len())?;
            let inner = size(&v.shape[d + 1..])?;
            ensure!(v.shape[d] > 0 && inner > 0, "invalid softmax");
            Op::Softmax {
                axis: v.shape[d],
                inner,
            }
        }
        "BatchNormalization" => {
            let c = *v.shape.get(1).context("expected channel axis")?;
            ensure!(
                x.len() == 5 && attr(n, "training_mode", 0) == 0 && c > 0,
                "invalid batch normalization"
            );
            let [scale, bias, mean, var] = [
                x[1].floats()?,
                x[2].floats()?,
                x[3].floats()?,
                x[4].floats()?,
            ];
            ensure!(
                [scale, bias, mean, var].iter().all(|v| v.len() == c),
                "invalid batch normalization parameters"
            );
            let eps = float_attr(n, "epsilon", 1e-5);
            let inner = size(&v.shape[2..])?;
            let values = a.iter().enumerate().map(|(i, &a)| {
                let j = i / inner % c;
                (a - mean[j]) * (scale[j] / (var[j] + eps).sqrt()) + bias[j]
            });
            return Ok(output(scratch, v.shape.clone(), values));
        }
        "LeakyRelu" => {
            let alpha = float_attr(n, "alpha", 0.01);
            return Ok(output(
                scratch,
                v.shape.clone(),
                a.iter().map(|&v| if v >= 0. { v } else { v * alpha }),
            ));
        }
        "Relu" => Op::Unary(Activation::Relu),
        "Sigmoid" => Op::Unary(Activation::Sigmoid),
        "Cos" => Op::Map(Map::Cos),
        "Sin" => Op::Map(Map::Sin),
        "Tanh" => Op::Map(Map::Tanh),
        "Sqrt" => Op::Map(Map::Sqrt),
        "Exp" => Op::Map(Map::Exp),
        "Atan" => {
            return Ok(output(
                scratch,
                v.shape.clone(),
                a.iter().copied().map(f32::atan),
            ));
        }
        "Round" => {
            return Ok(output(
                scratch,
                v.shape.clone(),
                a.iter().copied().map(f32::round_ties_even),
            ));
        }
        "Erf" => Op::Map(Map::Erf),
        "Floor" => Op::Map(Map::Floor),
        "Neg" => Op::Map(Map::Neg),
        op => bail!("unsupported dynamic map {op}"),
    };
    let mut out = scratch.buffer(a.len());
    crate::cpu::execute(&op, |i| x[i].floats().unwrap(), &mut out);
    Ok(scratch.value(v.shape.clone(), out))
}

fn resize(node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    use crate::import::ResizeMode;
    use rayon::prelude::*;
    let mode = node.resize_mode(false)?;
    let src = x[0].floats()?;
    let mut shape = x[0].shape.clone();
    let (&width, prefix) = shape.split_last().context("missing resize axis")?;
    ensure!(width > 0, "empty resize axis");
    let (length, scale) = if let Some(sizes) = optional(x, 3) {
        let dims = dimensions(sizes.ints()?)?;
        ensure!(
            optional(x, 2).is_none_or(|v| v.len() == 0)
                && sizes.shape.as_slice() == [shape.len()]
                && dims[..prefix.len()] == *prefix,
            "expected last-axis resize"
        );
        let length = dims[prefix.len()];
        (length, length as f32 / width as f32)
    } else {
        let scales = optional(x, 2).context("missing resize scales")?;
        let data = scales.floats()?;
        ensure!(
            scales.shape.as_slice() == [shape.len()]
                && data[..prefix.len()].iter().all(|&v| v == 1.),
            "expected last-axis resize"
        );
        let scale = data[prefix.len()];
        ((width as f32 * scale) as usize, scale)
    };
    ensure!(length > 0, "invalid resize extent");
    *shape.last_mut().unwrap() = length;
    let mut dst = scratch.buffer(size(&shape)?);
    dst.par_chunks_exact_mut(length)
        .zip(src.par_chunks_exact(width))
        .for_each(|(out, row)| {
            for (i, v) in out.iter_mut().enumerate() {
                let at = match mode {
                    ResizeMode::Nearest => {
                        *v = row[((i as f32 / scale) as usize).min(width - 1)];
                        continue;
                    }
                    ResizeMode::AlignCorners => {
                        i as f32 * (width - 1) as f32 / length.saturating_sub(1).max(1) as f32
                    }
                    ResizeMode::TorchHalfPixel if length == 1 => 0.,
                    _ => (i as f32 + 0.5) / scale - 0.5,
                }
                .clamp(0., (width - 1) as f32);
                let j = (at as usize).min(width - 1);
                let t = at - j as f32;
                *v = (1. - t) * row[j] + t * row[(j + 1).min(width - 1)];
            }
        });
    Ok(scratch.value(shape, dst))
}

fn snake(x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
    use rayon::prelude::*;
    let shape = broadcast(x)?;
    let (a, f, g) = (x[0].floats()?, x[1].floats()?, x[2].floats()?);
    let mut out = scratch.buffer(size(&shape)?);
    let activate = |v: f32, frequency: f32, gain: f32| {
        let s = (v * frequency).sin();
        v + gain * (s * s)
    };
    let width = shape.last().copied().unwrap_or(1);
    let uniform = |v: &Value| v.len() == 1 || v.shape.ends_with(&[v.len(), 1]);
    if shape == x[0].shape && width > 0 && uniform(x[1]) && uniform(x[2]) {
        out.par_chunks_exact_mut(width)
            .zip(a.par_chunks_exact(width))
            .enumerate()
            .with_min_len((4096 / width).max(1))
            .for_each(|(i, (dst, row))| {
                let (frequency, gain) = (f[i % f.len()], g[i % g.len()]);
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if width >= 32 && crate::cpu::snake_row([frequency, gain], row, dst) {
                    return;
                }
                for (to, &v) in dst.iter_mut().zip(row) {
                    *to = activate(v, frequency, gain);
                }
            });
    } else {
        let dst = ndarray::ArrayViewMutD::from_shape(IxDyn(&shape), &mut out)?;
        Zip::from(dst)
            .and_broadcast(ArrayViewD::from_shape(IxDyn(&x[0].shape), a)?)
            .and_broadcast(ArrayViewD::from_shape(IxDyn(&x[1].shape), f)?)
            .and_broadcast(ArrayViewD::from_shape(IxDyn(&x[2].shape), g)?)
            .for_each(|to, &v, &freq, &gain| *to = activate(v, freq, gain));
    }
    Ok(scratch.value(shape, out))
}

pub(super) fn eval(
    n: &Node,
    x: &[&Value],
    kernel: &math::Kernel,
    scratch: &mut Scratch,
) -> Result<Results> {
    let v = x[0];
    if let Some(conv) = &kernel.conv {
        return Ok(smallvec![conv.run(x, scratch)?]);
    }
    if let Some(row) = kernel.row {
        return Ok(smallvec![match row {
            math::RowOp::Standardize(axis, epsilon) =>
                reduce::standardize(v, (axis, epsilon), scratch)?,
            math::RowOp::Snake => snake(x, scratch)?,
        }]);
    }
    if let Some(rotation) = &kernel.rotary {
        return Ok(smallvec![rotation.run(x, scratch)?]);
    }
    if kernel.gelu {
        let a = v.floats()?;
        let mut out = scratch.buffer(a.len());
        crate::cpu::execute(&Op::Map(Map::ErfGelu), |_| a, &mut out);
        return Ok(smallvec![scratch.value(v.shape.clone(), out)]);
    }
    Ok(smallvec![match n.op.as_str() {
        "Shape" => {
            let rank = v.shape.len() as i64;
            let bound = |i: i64| (if i < 0 { rank + i } else { i }).clamp(0, rank) as usize;
            let start = bound(attr(n, "start", 0));
            let end = bound(attr(n, "end", rank)).max(start);
            let dims = &v.shape[start..end];
            output(
                scratch,
                smallvec![dims.len()],
                dims.iter().map(|&d| d as i64),
            )
        }
        "ConstantOfShape" => {
            let shape = dimensions(v.ints()?)?;
            let len = size(&shape)?;
            match x.get(1).map(|fill| &fill.data) {
                Some(Data::F(a)) if a.len() == 1 => {
                    output(scratch, shape, std::iter::repeat_n(a[0], len))
                }
                Some(Data::I(a)) if a.len() == 1 => {
                    output(scratch, shape, std::iter::repeat_n(a[0], len))
                }
                None => output(scratch, shape, std::iter::repeat_n(0f32, len)),
                _ => bail!("expected a scalar FP32 or INT64 fill"),
            }
        }
        "Cast" => cast(v, attr(n, "to", 0), scratch)?,
        "Unsqueeze" | "Squeeze" | "Flatten" | "Reshape" | "Identity" => view(n, x)?,
        "Pow"
            if x.len() == 2
                && matches!(&x[1].data,Data::F(a) if a.as_slice()==[2.])
                && x[1].shape.len() <= v.shape.len() =>
        {
            output(scratch, v.shape.clone(), v.floats()?.iter().map(|x| x * x))
        }
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "Min" | "Max" | "Greater" | "Less"
        | "LessOrEqual" | "GreaterOrEqual" | "Equal" | "And" | "Or" => pair(n, x, scratch)?,
        "Where" => select(x, scratch)?,
        "Clip" if matches!(v.data, Data::F(_)) => {
            let bound = |i, default| -> Result<f32> {
                let Some(v) = optional(x, i) else {
                    return Ok(default);
                };
                let &[f] = v.floats()? else {
                    bail!("expected scalar bound")
                };
                Ok(f)
            };
            let (lo, hi) = (bound(1, f32::NEG_INFINITY)?, bound(2, f32::INFINITY)?);
            output(
                scratch,
                v.shape.clone(),
                v.floats()?.iter().map(|&i| i.max(lo).min(hi)),
            )
        }
        "Clip" => {
            let bound = |i, default| optional(x, i).map_or(Ok(default), Value::int);
            let (lo, hi) = (bound(1, i64::MIN)?, bound(2, i64::MAX)?);
            output(
                scratch,
                v.shape.clone(),
                v.ints()?.iter().map(|&i| i.max(lo).min(hi)),
            )
        }
        "Not" => {
            let Data::B(a) = &v.data else {
                bail!("expected booleans")
            };
            output(scratch, v.shape.clone(), a.iter().map(|i| !i))
        }
        "Floor" if matches!(v.data, Data::D(_)) => {
            let Data::D(a) = &v.data else { unreachable!() };
            output(scratch, v.shape.clone(), a.iter().map(|f| f.floor()))
        }
        "MatMul" | "Gemm" => kernel.run(n, x, scratch)?,
        "LSTM" => return lstm::run(n, x, scratch),
        "STFT" => stft::run(n, x, scratch)?,
        "Resize" => resize(n, x, scratch)?,
        "LayerNormalization" | "BatchNormalization" | "Relu" | "LeakyRelu" | "Softmax" | "Cos"
        | "Sin" | "Erf" | "Sigmoid" | "Neg" | "Floor" | "Tanh" | "Sqrt" | "Exp" | "Atan"
        | "Round" => mapped(n, x, scratch)?,
        "ReduceMin" | "ReduceMax" | "ReduceSum" | "ReduceL2" | "ReduceMean" | "ArgMax"
        | "CumSum" => reduce::eval(n, x, scratch)?,
        _ => return index::with_scratch(n, x, scratch),
    }])
}

#[test]
fn broadcast_reuses_storage_without_touching_live_views() -> Result<()> {
    let a = Value::new(vec![2, 1, 2], vec![1i64, 2, 3, 4]);
    let b = Value::new(vec![1, 2, 1], vec![10i64, 20]);
    let mut scratch = Scratch::default();
    let add = Node {
        op: "Add".into(),
        ..Node::default()
    };
    let mut sum = pair(&add, &[&a, &b], &mut scratch)?;
    assert_eq!(sum.shape.as_slice(), [2, 2, 2]);
    assert_eq!(sum.ints()?, &[11, 12, 21, 22, 13, 14, 23, 24]);
    let small = Value::new(vec![1], vec![3i64]);
    let view = sum.clone();
    scratch.release(&mut sum.data);
    let mut next = pair(&add, &[&a, &small], &mut scratch)?;
    assert_eq!(next.ints()?, &[4, 5, 6, 7]);
    scratch.release(&mut next.data);
    let repeated = pair(&add, &[&a, &small], &mut scratch)?;
    assert_eq!(repeated.ints()?, &[4, 5, 6, 7]);
    assert_eq!(view.ints()?, &[11, 12, 21, 22, 13, 14, 23, 24]);
    Ok(())
}
