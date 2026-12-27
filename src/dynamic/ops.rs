use super::*;
use crate::backend::{Activation, Map, Op};
use ndarray::{ArrayViewD, IxDyn, Zip};

fn broadcast(x: &[&Value]) -> Result<Vec<usize>> {
    let mut shape = vec![1; x.iter().map(|v| v.shape.len()).max().unwrap_or(0)];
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

fn binary<A: Copy, B: Copy>(a: &[A], b: &[A], x: &[&Value], f: impl Fn(A, A) -> B) -> Result<Value>
where
    Vec<B>: Into<Data>,
{
    let shape = broadcast(x)?;
    let v = if a.len() == b.len() && a.len() == size(&shape)? {
        a.iter().zip(b).map(|(&a, &b)| f(a, b)).collect()
    } else if b.len() == 1 {
        a.iter().map(|&a| f(a, b[0])).collect()
    } else if a.len() == 1 {
        b.iter().map(|&b| f(a[0], b)).collect()
    } else {
        let len = size(&shape)?;
        let mut out = Vec::with_capacity(len);
        if len != 0 {
            broadcast_rows(&shape, &x[0].shape, &x[1].shape, a, b, &mut out, &f);
        }
        out
    };
    Ok(Value::new(shape, v))
}
fn pair(n: &Node, x: &[&Value]) -> Result<Value> {
    ensure!(x.len() == 2, "expected two operands");
    let op = n.op.as_str();
    macro_rules! compare {
        ($a:expr,$b:expr,$($k:literal => $f:expr),*) => {
            match op {
                "Greater"=>binary($a,$b,x,|a,b| a>b),
                "Less"=>binary($a,$b,x,|a,b| a<b),
                "LessOrEqual"=>binary($a,$b,x,|a,b| a<=b),
                "GreaterOrEqual"=>binary($a,$b,x,|a,b| a>=b),
                "Equal"=>binary($a,$b,x,|a,b| a==b),
                $($k=>binary($a,$b,x,$f),)*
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
        return Ok(Value::new(shape, out));
    }
    let cond = ArrayViewD::from_shape(IxDyn(&c.shape), cond.as_slice())?;
    macro_rules! choose {
        ($u:expr,$v:expr) => {{
            let u = ArrayViewD::from_shape(IxDyn(&a.shape), $u.as_slice())?;
            let v = ArrayViewD::from_shape(IxDyn(&b.shape), $v.as_slice())?;
            let mut out = vec![Default::default(); size(&shape)?];
            let dst = ndarray::ArrayViewMutD::from_shape(IxDyn(&shape), &mut out)?;
            Zip::from(dst)
                .and_broadcast(&cond)
                .and_broadcast(&u)
                .and_broadcast(&v)
                .for_each(|o, &c, &a, &b| *o = if c { a } else { b });
            Value::new(shape, out)
        }};
    }
    Ok(match (&a.data, &b.data) {
        (Data::F(u), Data::F(v)) => choose!(u, v),
        (Data::I(u), Data::I(v)) => choose!(u, v),
        (Data::B(u), Data::B(v)) => choose!(u, v),
        _ => bail!("incompatible Where inputs"),
    })
}

fn cast(v: &Value, to: i64) -> Result<Value> {
    macro_rules! convert {
        ($a:expr,$ty:ty) => {{
            let a = $a;
            match to {
                1 => a.iter().map(|&v| v as f32).collect::<Vec<_>>().into(),
                7 => a.iter().map(|&v| v as i64).collect::<Vec<_>>().into(),
                9 => a.iter().map(|&v| v != 0 as $ty).collect::<Vec<_>>().into(),
                11 => a.iter().map(|&v| v as f64).collect::<Vec<_>>().into(),
                _ => bail!("unsupported Cast type {to}"),
            }
        }};
    }
    let data: Data = match (&v.data, to) {
        (Data::I(_), 7) | (Data::F(_), 1) | (Data::D(_), 11) | (Data::B(_), 9) => v.data.clone(),
        (Data::I(a), _) => convert!(a, i64),
        (Data::F(a), _) => convert!(a, f32),
        (Data::D(a), _) => convert!(a, f64),
        (Data::B(a), _) => convert!(a.iter().copied().map(u8::from).collect::<Vec<_>>(), u8),
        _ => bail!("missing cast input"),
    };
    Ok(Value::new(v.shape.clone(), data))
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
            shape = vec![size(&shape[..d])?, size(&shape[d..])?];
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
                .collect::<Result<Vec<_>>>()?;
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
fn float_attr(n: &Node, key: &str, default: f32) -> f32 {
    n.attrs
        .iter()
        .find(|a| a.name == key)
        .map_or(default, |a| a.f)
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
                let (ones, zeros) = (vec![1.; width], vec![0.; width]);
                crate::cpu::execute(&norm, |i| [a, &ones, &zeros][i], &mut out);
                let mut dst = ndarray::ArrayViewMutD::from_shape(IxDyn(&v.shape), &mut out)?;
                let scale = ArrayViewD::from_shape(IxDyn(&x[1].shape), x[1].floats()?)?;
                dst *= &scale;
                if let Some(b) = x.get(2).filter(|b| !matches!(b.data, Data::Missing)) {
                    dst += &ArrayViewD::from_shape(IxDyn(&b.shape), b.floats()?)?;
                }
                return Ok(Value::new(v.shape.clone(), out));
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
            let y = a
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    let j = i / inner % c;
                    (a - mean[j]) * (scale[j] / (var[j] + eps).sqrt()) + bias[j]
                })
                .collect::<Vec<_>>();
            return Ok(Value::new(v.shape.clone(), y));
        }
        "LeakyRelu" => {
            let alpha = float_attr(n, "alpha", 0.01);
            return Ok(Value::new(
                v.shape.clone(),
                a.iter()
                    .map(|&v| if v >= 0. { v } else { v * alpha })
                    .collect::<Vec<_>>(),
            ));
        }
        "Relu" => Op::Unary(Activation::Relu),
        "Sigmoid" => Op::Unary(Activation::Sigmoid),
        "Cos" => Op::Map(Map::Cos),
        "Sin" => Op::Map(Map::Sin),
        "Erf" => Op::Map(Map::Erf),
        "Floor" => Op::Map(Map::Floor),
        "Neg" => Op::Map(Map::Neg),
        op => bail!("unsupported dynamic map {op}"),
    };
    let mut out = scratch.buffer(a.len());
    crate::cpu::execute(&op, |i| x[i].floats().unwrap(), &mut out);
    Ok(Value::new(v.shape.clone(), out))
}

pub(super) fn eval(
    n: &Node,
    x: &[&Value],
    kernel: &mut math::Kernel,
    device: Option<&Accelerator>,
    scratch: &mut Scratch,
) -> Result<Vec<Value>> {
    let v = x[0];
    if let Some(rotation) = &kernel.rotary {
        return Ok(vec![rotation.run(x, scratch)?]);
    }
    if kernel.gelu {
        let a = v.floats()?;
        let mut out = scratch.buffer(a.len());
        crate::cpu::execute(&Op::Map(Map::ErfGelu), |_| a, &mut out);
        return Ok(vec![Value::new(v.shape.clone(), out)]);
    }
    Ok(vec![match n.op.as_str() {
        "Shape" => {
            ensure!(n.attrs.is_empty(), "unsupported Shape bounds");
            Value::new(
                vec![v.shape.len()],
                v.shape.iter().map(|&d| d as i64).collect::<Vec<_>>(),
            )
        }
        "ConstantOfShape" => {
            let shape = dimensions(v.ints()?)?;
            let len = size(&shape)?;
            if let Some(t) = n.attrs.iter().find_map(|a| a.t.clone()) {
                let fill = Value::constant(t)?;
                ensure!(fill.len() == 1, "invalid fill value");
                match fill.data {
                    Data::F(a) => Value::new(shape, vec![a[0]; len]),
                    Data::I(a) => Value::new(shape, vec![a[0]; len]),
                    _ => bail!("unsupported fill type"),
                }
            } else {
                Value::new(shape, vec![0f32; len])
            }
        }
        "Cast" => cast(v, attr(n, "to", 0))?,
        "Unsqueeze" | "Squeeze" | "Flatten" | "Reshape" | "Identity" => view(n, x)?,
        "Pow"
            if x.len() == 2
                && matches!(&x[1].data,Data::F(a) if a.as_slice()==[2.])
                && x[1].shape.len() <= v.shape.len() =>
        {
            Value::new(
                v.shape.clone(),
                v.floats()?.iter().map(|x| x * x).collect::<Vec<_>>(),
            )
        }
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "Min" | "Max" | "Greater" | "Less"
        | "LessOrEqual" | "GreaterOrEqual" | "Equal" | "And" | "Or" => pair(n, x)?,
        "Where" => select(x, scratch)?,
        "Clip" if matches!(v.data, Data::F(_)) => {
            let bound = |i: usize, default| -> Result<f32> {
                match x.get(i).copied() {
                    None
                    | Some(Value {
                        data: Data::Missing,
                        ..
                    }) => Ok(default),
                    Some(v) => {
                        let &[f] = v.floats()? else {
                            bail!("expected scalar bound")
                        };
                        Ok(f)
                    }
                }
            };
            let (lo, hi) = (bound(1, f32::NEG_INFINITY)?, bound(2, f32::INFINITY)?);
            Value::new(
                v.shape.clone(),
                v.floats()?
                    .iter()
                    .map(|&i| i.max(lo).min(hi))
                    .collect::<Vec<_>>(),
            )
        }
        "Clip" => {
            let bound = |i: usize, default| -> Result<i64> {
                match x.get(i).copied() {
                    None
                    | Some(Value {
                        data: Data::Missing,
                        ..
                    }) => Ok(default),
                    Some(v) => v.int(),
                }
            };
            let (lo, hi) = (bound(1, i64::MIN)?, bound(2, i64::MAX)?);
            Value::new(
                v.shape.clone(),
                v.ints()?
                    .iter()
                    .map(|&i| i.max(lo).min(hi))
                    .collect::<Vec<_>>(),
            )
        }
        "Not" => {
            let Data::B(a) = &v.data else {
                bail!("expected booleans")
            };
            Value::new(v.shape.clone(), a.iter().map(|i| !i).collect::<Vec<_>>())
        }
        "Floor" if matches!(v.data, Data::D(_)) => {
            let Data::D(a) = &v.data else { unreachable!() };
            Value::new(
                v.shape.clone(),
                a.iter().map(|f| f.floor()).collect::<Vec<_>>(),
            )
        }
        "MatMul" | "Gemm" => kernel.run(n, x, device, scratch)?,
        "LayerNormalization" | "BatchNormalization" | "Relu" | "LeakyRelu" | "Softmax" | "Cos"
        | "Sin" | "Erf" | "Sigmoid" | "Neg" | "Floor" => mapped(n, x, scratch)?,
        "ReduceMin" | "ReduceMax" | "ReduceSum" | "ReduceL2" | "ReduceMean" | "ArgMax"
        | "CumSum" => reduce::eval(n, x)?,
        _ => return index::with_scratch(n, x, scratch),
    }])
}
