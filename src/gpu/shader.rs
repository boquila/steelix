//! Specialize constants and indexing at session creation. Vectorized
//! convolutions share input fetches across adjacent output channels.
use crate::backend::*;
mod attention32;
mod matmul;
mod ops;
pub(super) mod reduction;
mod transformer;
#[cfg(test)]
mod transformer_tests;
mod transpose;
use std::fmt::Write;

// All dispatches are 2D, so z is zero at runtime. XOR preserves every bit
// while preventing DX12 from fusing or regrouping across an FP32 rounding
// point. The scalar quotient below needs the same guarantee.
const ROUND4: &str = "
    fn rounded(v:vec4<f32>,z:u32)->vec4<f32>{
        return bitcast<vec4<f32>>(bitcast<vec4<u32>>(v)^vec4<u32>(z));
    }";

// GPU division can round the reciprocal before multiplying. Correct the
// quotient before rounding to a byte, especially at half-integer boundaries.
const QUANT_DIV: &str = "
    fn ratio(x:f32,y:f32,z:u32)->f32 {
        let q=bitcast<f32>(bitcast<u32>(x/y)^z);
        if (bitcast<u32>(q)&0x7fffffffu)>=0x7f800000u { return q; }
        return q+fma(-q,y,x)/y;
    }";

// pow() can approximate even small integer powers. Each intermediate
// product is exact while the integer result fits in the FP32 significand.
const INTEGER_POWER: &str = "
    fn int_pow(x:f32,y:f32)->f32 {
        if y != trunc(y) { return trunc(pow(x,y)); }
        var n=u32(min(abs(y),16777216.0));
        var base=x;
        var value=1.0;
        while n!=0u {
            if (n&1u)!=0u { value*=base; }
            n>>=1u;
            if n!=0u { base*=base; }
        }
        if y<0.0 { return trunc(1.0/value); }
        return value;
    }";

fn index(shape: &[usize], strides: &[usize]) -> String {
    let mut expr = "0u".to_owned();
    let mut pitch = 1;
    for (&d, &s) in shape.iter().zip(strides).rev() {
        if s > 0 && d > 1 {
            write!(expr, " + ((i/{pitch}u)%{d}u)*{s}u").unwrap();
        }
        pitch *= d;
    }
    expr
}

// A vector may use a contiguous tensor, one row repeated for every
// outer index, or one scalar. Other broadcasts use the scalar path.
fn vector_operand(
    name: &str,
    shape: &[usize],
    strides: &[usize],
) -> Option<(&'static str, String)> {
    if strides.iter().all(|&s| s == 0) {
        return Some(("f32", format!("vec4<f32>({name}[0u])")));
    }
    let (&width, _) = shape.split_last()?;
    let (&1, outer) = strides.split_last()? else {
        return None;
    };
    if width.is_multiple_of(4) && outer.iter().all(|&s| s == 0) {
        return Some(("vec4<f32>", format!("{name}[i%{}u]", width / 4)));
    }
    let mut pitch = 1;
    for (&d, &s) in shape.iter().zip(strides).rev() {
        if d > 1 && s != pitch {
            return None;
        }
        pitch *= d;
    }
    Some(("vec4<f32>", format!("{name}[i]")))
}

/// Workgroup initialization is a property of the generated program.
/// It is part of both pipeline cache keys.
#[derive(PartialEq, Eq, Hash)]
pub(super) struct Source {
    pub(super) text: String,
    pub(super) clear_workgroup: bool,
    pub(super) subgroups: bool,
}
type Program = (Source, [u32; 2]);

fn cleared((text, grid): (String, [u32; 2])) -> Program {
    (
        Source {
            text,
            subgroups: false,
            clear_workgroup: true,
        },
        grid,
    )
}

// Each shared value is written and synchronized before use. Clearing large
// attention tiles first can keep the DX12 compiler busy for minutes.
fn staged((text, grid): (String, [u32; 2])) -> Program {
    (
        Source {
            text,
            subgroups: false,
            clear_workgroup: false,
        },
        grid,
    )
}

// A large projection stages 64 input rows and 128 weight columns,
// each 32 floats deep. Smaller adapters retain the portable tiles.
pub(super) const LARGE_TILE_BYTES: u32 = (64 + 128) * 32 * 4;

#[derive(Clone, Copy, Default)]
pub(super) struct Target<'a> {
    pub(super) widths: &'a [usize],
    pub(super) workgroup_bytes: u32,
}

impl super::Kernel<'_> {
    #[cfg(test)]
    pub(super) fn generate(&self) -> (String, [u32; 2]) {
        let (source, grid) = self.program();
        (source.text, grid)
    }
    #[cfg(test)]
    pub(super) fn program(&self) -> Program {
        self.program_for(Target::default())
    }

    pub(super) fn program_for(&self, target: Target<'_>) -> Program {
        let plain = match *self {
            Self::Standard(s) | Self::SkipPadding(s) | Self::CheckedGather(s, _) => {
                return standard(s, self, target);
            }
            Self::Banded(dims) => return staged(super::band::shader(dims)),
            Self::Winograd(c) => return staged(super::winograd::shader(c)),
            Self::Gated(c, inputs) => return staged(matmul::gated(*c, inputs)),
            Self::Joined(c, parts) => return staged(matmul::joined(*c, parts)),
            Self::Projection(s, store) | Self::Bfloat(s, store) => {
                let Op::MatMul { m, k, n } = s.op else {
                    unreachable!("only a dense matrix has a fused store");
                };
                let weights = if matches!(self, Self::Bfloat(..)) {
                    matmul::Weights::Bfloat16
                } else {
                    matmul::Weights::F32
                };
                return staged(matmul::projection(m, k, n, s.len, store, weights, target).unwrap());
            }
            Self::Head(
                _,
                super::heads::Transform::SplitKeys {
                    groups,
                    heads,
                    tokens,
                },
            ) => return staged(super::heads::split_keys(groups, heads, tokens)),
            Self::Head(s, super::heads::Transform::Attention(layout)) => {
                return staged(super::attention::shader(s, layout, false));
            }
            Self::Head(s, super::heads::Transform::Permuted(layout)) => {
                super::heads::shader(s, layout)
            }
            Self::Head(s, super::heads::Transform::Normalized { epsilon }) => {
                super::heads::normalize(s, epsilon)
            }
            Self::RowStarts {
                rows,
                tokens,
                heads,
                hidden,
            } => super::runs::starts(rows, tokens, heads, hidden),
            Self::RowIndex { rows, tokens } => super::runs::index(rows, tokens, target.widths),
            Self::NormResidual(s, side) => {
                let Op::RmsNorm { width, epsilon } = s.op else {
                    unreachable!()
                };
                return staged(transformer::rms(width, epsilon, s.len, Some(side)));
            }
            Self::Compact(s) => match s.op {
                Op::MatMul { m, k, n } => {
                    let store = super::projection::Store::Compact;
                    return staged(
                        matmul::projection(m, k, n, s.len, store, matmul::Weights::F32, target)
                            .unwrap(),
                    );
                }
                Op::MultiHeadAttention {
                    batch,
                    tokens,
                    heads,
                    kv_heads,
                    width,
                    scale,
                } => {
                    return staged(transformer::attention(
                        [batch, tokens, heads, kv_heads, width],
                        scale,
                        true,
                        None,
                    ));
                }
                _ => unreachable!("only projection and attention use the row map"),
            },
        };
        cleared(plain)
    }
}

#[cfg(test)]
pub(super) fn generate(s: &Step) -> (String, [u32; 2]) {
    super::Kernel::Standard(s).generate()
}

fn standard(s: &Step, kernel: &super::Kernel<'_>, target: Target<'_>) -> Program {
    let skip_padding = matches!(kernel, super::Kernel::SkipPadding(_));
    if let Some(tile) = transpose::tiled(s) {
        return staged(tile);
    }
    if let Some(reduce) = reduction::parallel(s) {
        return cleared(reduce);
    }
    if let Op::HalfProjection { k, n, fp16 } = s.op {
        return cleared(matmul::half_panels(k, n, s.len, fp16));
    }
    if let Op::MatMulNBits {
        k,
        n,
        bits,
        block,
        zero_points,
    } = s.op
    {
        return cleared(matmul::blocks(k, n, bits, block, zero_points, s.len));
    }
    if let Op::RmsNorm { width, epsilon } = s.op {
        return cleared(transformer::rms(width, epsilon, s.len, None));
    }
    if let Op::MultiHeadAttention {
        batch,
        tokens,
        heads,
        kv_heads,
        width,
        scale,
    } = s.op
    {
        return staged(transformer::attention(
            [batch, tokens, heads, kv_heads, width],
            scale,
            false,
            None,
        ));
    }
    if let Op::CausalAttention {
        cache,
        heads,
        scale,
        window,
        softcap,
    } = s.op
    {
        let KvCache {
            total,
            tokens,
            heads: kv,
            width,
        } = cache;
        let batch = s.len / (tokens * heads * width);
        return staged(transformer::attention(
            [batch, tokens, heads, kv, width],
            scale,
            false,
            Some((total, window, softcap)),
        ));
    }
    if let Op::Attention32 { tokens } = s.op {
        return staged(attention32::shader(tokens, s.len));
    }
    if matches!(s.op, Op::Attention64 { .. }) {
        return staged(super::attention::shader(
            s,
            super::heads::AttentionLayout::Interleaved(1),
            false,
        ));
    }
    if let Op::MatMul { m, k, n } = s.op
        && m < 64
        && k >= 256
        && k.is_multiple_of(32)
        && n >= 8
        && n.is_multiple_of(4)
        && s.len <= 131_072
    {
        return cleared(matmul::project(m, k, n, s.len / n, None));
    }
    if let Op::MatMul { m, k, n } = s.op
        && m >= 32
        && k >= 32
        && n >= 32
        && (!k.is_multiple_of(16) || !n.is_multiple_of(4))
    {
        return cleared(matmul::heads(m, k, n, s.len));
    }
    if let Op::MaxProjection { rows: 64, k, n } = s.op
        && let Some(dispatch) =
            matmul::tiled([s.len / n * 64, k, n], s.len * 64, None, true, target)
    {
        return staged(dispatch);
    }
    if let Op::MatMul { m, k, n } = s.op
        && let Some(dispatch) = matmul::tiled([m, k, n], s.len, None, false, target)
    {
        return staged(dispatch);
    }
    if let Op::Conv(c) = s.op
        && !skip_padding
        && c.groups == 1
        && c.kernel == [1, 1]
        && c.pad == [0, 0]
        && c.input[1..3] == [1, 1]
        && c.output[1..3] == [1, 1]
        && c.input[0] <= 65_535
        && c.input[3] >= 256
        && c.input[3].is_multiple_of(32)
        && (8..=256).contains(&c.output[3])
        && c.output[3].is_multiple_of(4)
    {
        return cleared(matmul::project(
            c.input[0],
            c.input[3],
            c.output[3],
            c.input[0],
            Some(c.activation),
        ));
    }
    // A dense convolution multiplies a matrix of pixel neighborhoods
    // by a shared weight matrix. Load the neighborhoods directly in WGSL.
    if let Op::Conv(c) = s.op
        && !skip_padding
        && c.groups == 1
        && let Some(dispatch) = matmul::tiled(
            [
                s.len / c.output[3],
                c.kernel[0] * c.kernel[1] * c.input[3],
                c.output[3],
            ],
            s.len,
            Some(c),
            false,
            target,
        )
    {
        return staged(dispatch);
    }
    let mut count = s.len;
    let mut code = String::new();
    let mut types = vec!["f32"; s.src.len() + 1];
    let check = if let super::Kernel::CheckedGather(_, width) = kernel {
        types.insert(2, "atomic<u32>");
        format!(
            "if(j>={width}u || (bitcast<u32>(raw)&0x7fffffffu)>=0x7f800000u || raw!=trunc(raw)){{atomicStore(&invalid[0],1u);return;}}"
        )
    } else {
        String::new()
    };
    let body = match &s.op {
        Op::PackedGather {
            width,
            inner,
            format,
        } => {
            types[0] = "u32";
            let (cols, read) = if let TableFormat::Half { fp16 } = *format {
                let pair = matmul::pair(fp16);
                (
                    *inner,
                    format!(
                        "let word=a[(row/32u*{inner}u+col)*16u+row%16u];
                    {pair}
                    dst[i]=pair[row%32u/16u];"
                    ),
                )
            } else {
                count /= 4;
                *types.last_mut().unwrap() = "vec4<f32>";
                let unpack = if matches!(format, TableFormat::Byte { signed: true }) {
                    "unpack4xI8"
                } else {
                    "unpack4xU8"
                };
                (
                    inner / 4,
                    format!("dst[i]=vec4<f32>({unpack}(a[row*{}u+col]));", inner / 4),
                )
            };
            format!(
                "let raw=b[i/{cols}u];let idx=i32(raw);let j=u32(select(idx,idx+{width},idx<0));{check}let row=j;let col=i%{cols}u;{read}"
            )
        }
        Op::CacheAppend(KvCache {
            tokens,
            total,
            heads,
            width,
        }) => {
            let prev = total - tokens;
            let width = if width.is_multiple_of(4) {
                types.fill("vec4<f32>");
                types[2] = "f32";
                count /= 4;
                width / 4
            } else {
                *width
            };
            format!(
                "let c=i%{width}u;let t=i/{width}u%{total}u;
                let bh=i/{width}u/{total}u;let batch=bh/{heads}u;
                let valid=clamp(bias[batch]+1.,{tokens}.0,{total}.0);
                let cursor=u32(valid)-{tokens}u;
                if t<cursor {{
                    dst[i]=a[(bh*{prev}u+t)*{width}u+c];
                }} else if t<cursor+{tokens}u {{
                    let row=(batch*{tokens}u+t-cursor)*{heads}u+bh%{heads}u;
                    dst[i]=b[row*{width}u+c];
                }} else {{dst[i]={}(0.);}}",
                types[0]
            )
        }
        Op::LinearQuantization {
            width,
            inner,
            signed,
        } => {
            let j = format!("let j=i/{inner}u%{width}u;");
            if let Some(signed) = signed {
                code.push_str(QUANT_DIV);
                let min = if *signed { -128 } else { 0 };
                format!(
                    "{j}dst[i]=clamp(round(ratio(a[i],b[j],id.z))+bias[j],{min}.0,{}.0);",
                    min + 255
                )
            } else {
                format!("{j}dst[i]=(a[i]-bias[j])*b[j];")
            }
        }
        Op::MatMulInteger {
            m,
            k,
            n,
            row_zero,
            column_zero,
        } => {
            let row = if *row_zero {
                format!("row%{m}u")
            } else {
                "0u".into()
            };
            let col = if *column_zero { "col" } else { "0u" };
            format!(
                "let row=i/{n}u;let col=i%{n}u;
                let az=i32(bias[{row}]);let bz=i32(extra[{col}]);
                var sum=0i;
                for(var j=0u;j<{k}u;j++){{
                    let x=i32(a[row*{k}u+j])-az;
                    let y=i32(b[(row/{m}u*{k}u+j)*{n}u+col])-bz;
                    sum+=x*y;
                }}
                dst[i]=f32(sum);"
            )
        }
        Op::PackedMatMulInteger { k, n } => {
            types[0] = "vec4<f32>";
            types[1] = "u32";
            let groups = k / 4;
            format!(
                "let row=i/{n}u;let col=i%{n}u;
                var sum=(128-i32(bias[0]))*bitcast<i32>(b[{groups}u*{n}u+col]);
                for(var j=0u;j<{groups}u;j++){{
                    let x=pack4xI8(vec4<i32>(a[row*{groups}u+j])-vec4<i32>(128));
                    sum+=dot4I8Packed(x,b[j*{n}u+col]);
                }}
                dst[i]=f32(sum);"
            )
        }
        Op::CumSum { width, inner } => {
            count /= width;
            format!(
                "let base=i/{inner}u*{width}u*{inner}u+i%{inner}u;
                var sum=0.0;
                for(var j=0u;j<{width}u;j++){{
                    let p=base+j*{inner}u;
                    sum+=a[p];dst[p]=sum;
                }}"
            )
        }
        Op::RotaryEmbedding {
            heads,
            width,
            positions,
        } => {
            let lanes = if width.is_multiple_of(8) {
                types.fill("vec4<f32>");
                types[1] = "f32";
                4
            } else {
                1
            };
            count /= 2 * lanes;
            let half = width / (2 * lanes);
            let last = positions - 1;
            format!(
                "let row=i/{half}u;
                let lo=i+row*{half}u;
                let hi=lo+{half}u;
                let pos=clamp(b[row/{heads}u],0.0,f32({last}u));
                let j=min(u32(pos),{last}u)*{half}u+i%{half}u;
                let x=a[lo];let y=a[hi];let c=bias[j];let s=extra[j];
                dst[lo]=x*c-y*s;dst[hi]=y*c+x*s;"
            )
        }
        // Prefetch independent reads on long, strided reductions.
        // Preserve the accumulation order across the tail as well.
        Op::Reduce {
            kind: Reduction::Mean,
            width,
            inner,
        } if *width >= 128 && *inner >= 64 => {
            // Few output channels leave too little independent work to
            // hide the latency of strided reads. Fetch larger strips.
            let strip = if count <= 16384 { 32 } else { 8 };
            let bound = width / strip * strip;
            let mut body = format!(
                "let base=(i/{inner}u)*{width}u*{inner}u+i%{inner}u;var acc=0.0;
              for(var j=0u;j<{bound}u;j+={strip}u){{"
            );
            for q in 0..strip {
                write!(body, "let x{q}=a[base+(j+{q}u)*{inner}u];").unwrap();
            }
            for q in 0..strip {
                write!(body, "acc+=x{q};").unwrap();
            }
            body.push('}');
            for q in bound..*width {
                write!(body, "acc+=a[base+{q}u*{inner}u];").unwrap();
            }
            write!(body, "dst[i]=acc/{width}.0;").unwrap();
            body
        }
        // Each lane reads and writes a pair from the same head. Only
        // vectorize when the split falls on a full vector boundary.
        Op::Rotary {
            width,
            period,
            prefix,
        } => {
            let lanes = if width.is_multiple_of(8) {
                types.fill("vec4<f32>");
                4
            } else {
                1
            };
            let half = width / (2 * lanes);
            let pitch = (period + prefix) / lanes;
            let skip = prefix / lanes;
            count /= 2 * lanes;
            format!(
                "let lo=i/{half}u*{half}u+i;
                let hi=lo+{half}u;
                let x=a[lo];let y=a[hi];let pos=lo%{pitch}u;
                if(pos<{skip}u){{dst[lo]=x;dst[hi]=y;return;}}
                let j=pos-{skip}u;
                dst[lo]=x*b[j]+(-y)*bias[j];
                dst[hi]=y*b[j+{half}u]+x*bias[j+{half}u];"
            )
        }
        Op::Copy {
            rows,
            width,
            from,
            to,
            src_pitch,
            dst_pitch,
        } => {
            let aligned = [width, from, to, src_pitch, dst_pitch]
                .iter()
                .all(|v| v.is_multiple_of(4));
            let lanes = if aligned {
                types.fill("vec4<f32>");
                4
            } else {
                1
            };
            let width = width / lanes;
            let (src_pitch, dst_pitch) = (src_pitch / lanes, dst_pitch / lanes);
            let (from, to) = (from / lanes, to / lanes);
            count = rows * width;
            format!(
                "let row=i/{width}u;let col=i%{width}u;
                dst[row*{dst_pitch}u+{to}u+col]=a[row*{src_pitch}u+{from}u+col];"
            )
        }
        Op::Frames {
            signal,
            frames,
            len,
            hop,
            left,
        } => format!(
            "let frame=i/{len}u;let p=frame%{frames}u*{hop}u+i%{len}u-{left}u;
            if(p<{signal}u){{dst[i]=a[frame/{frames}u*{signal}u+p];}}else{{dst[i]=0.0;}}"
        ),
        // Keep contiguous rows aligned and move four elements per lane.
        Op::Permute { shape, strides }
            if shape.last().is_some_and(|s| s.is_multiple_of(4))
                && strides.last() == Some(&1)
                && strides[..strides.len() - 1]
                    .iter()
                    .all(|s| s.is_multiple_of(4)) =>
        {
            types.fill("vec4<f32>");
            count /= 4;
            let mut s = shape.clone();
            *s.last_mut().unwrap() /= 4;
            let mut d: Vec<_> = strides.iter().map(|x| x / 4).collect();
            *d.last_mut().unwrap() = 1;
            format!("dst[i]=a[{}];", index(&s, &d))
        }
        Op::Permute { shape, strides } => format!("dst[i]=a[{}];", index(shape, strides)),
        Op::BiasResidual { width, scaled } => {
            types.fill("vec4<f32>");
            count /= 4;
            let product = if *scaled { "sum*extra[j]" } else { "sum" };
            // Inputs are the projection, bias, skip and optional scale.
            format!(
                "let j=i%{}u;let sum=a[i]+b[j];let value={product};dst[i]=value+bias[i];",
                width / 4
            )
        }
        Op::Unary(act) => match act {
            Activation::Sigmoid => "dst[i]=1.0/(1.0+exp(-a[i]));",
            Activation::Relu => "dst[i]=max(0.0,a[i]);",
            Activation::Silu => "dst[i]=a[i]/(1.0+exp(-a[i]));",
            Activation::Identity => "dst[i]=a[i];",
            Activation::HardSwish => "dst[i]=a[i]*clamp(a[i]*(1.0/6.0)+0.5,0.0,1.0);",
        }
        .into(),
        Op::Where {
            shape,
            strides: [mask, yes, no],
        } => format!(
            "dst[i]=select(bias[{}],b[{}],a[{}]!=0.0);",
            index(shape, no),
            index(shape, yes),
            index(shape, mask)
        ),
        Op::Binary { kind, shape, a, b } => {
            let symbol = match kind {
                Binary::Add => "+",
                Binary::Sub => "-",
                Binary::Mul => "*",
                Binary::Div => "/",
                _ => "",
            };
            if (!symbol.is_empty() || matches!(kind, Binary::PRelu))
                && count.is_multiple_of(4)
                && let Some((left, x)) = vector_operand("a", shape, a)
                && let Some((right, y)) = vector_operand("b", shape, b)
            {
                count /= 4;
                types.copy_from_slice(&[left, right, "vec4<f32>"]);
                if matches!(kind, Binary::PRelu) {
                    format!("let x={x};dst[i]=select(x,x*{y},x<vec4<f32>(0.0));")
                } else {
                    format!("dst[i]={x} {symbol} {y};")
                }
            } else {
                let expression = match kind {
                    Binary::IntDiv => "trunc(x/y)".into(),
                    Binary::IntPow => {
                        code.push_str(INTEGER_POWER);
                        "int_pow(x,y)".into()
                    }
                    Binary::Max => "max(x,y)".into(),
                    Binary::PRelu => "select(x,x*y,x<0.0)".into(),
                    Binary::Pow => "select(pow(x,y),x*x,y==2.0)".into(),
                    Binary::Mod => "x-y*floor(x/y)".into(),
                    Binary::Fmod => "x-y*trunc(x/y)".into(),
                    Binary::GreaterEqual => "select(0.0,1.0,x>=y)".into(),
                    Binary::Greater => "select(0.0,1.0,x>y)".into(),
                    Binary::Less => "select(0.0,1.0,x<y)".into(),
                    Binary::Equal => "select(0.0,1.0,x==y)".into(),
                    Binary::And => "select(0.0,1.0,x!=0.0 && y!=0.0)".into(),
                    Binary::Xor => "select(0.0,1.0,(x!=0.0)!=(y!=0.0))".into(),
                    _ => format!("x {symbol} y"),
                };
                format!(
                    "let x=a[{}];let y=b[{}];dst[i]={expression};",
                    index(shape, a),
                    index(shape, b)
                )
            }
        }
        Op::ResizeSum {
            output: [_, _, w, c],
            scales,
        } => {
            let mut c = *c;
            if c.is_multiple_of(4) {
                types.fill("vec4<f32>");
                count /= 4;
                c /= 4;
            }
            let terms = scales
                .iter()
                .zip(["a", "b", "bias"])
                .map(|(&[sy, sx], name)| {
                    if (sy, sx) == (1, 1) {
                        return format!("{name}[i]");
                    }
                    let width = w / sx;
                    format!(
                        "{name}[(i/{}u)*{}u+((i/{}u)%{width}u)*{c}u+i%{c}u]",
                        w * c * sy,
                        width * c,
                        c * sx
                    )
                })
                .collect::<Vec<_>>();
            format!("dst[i]={};", terms.join("+"))
        }
        Op::Resize {
            input: [_, _, w, c],
            scale: [sy, sx],
        } => {
            let row = w * c;
            format!(
                "dst[i]=a[(i/{}u)*{row}u+((i/{}u)%{w}u)*{c}u+i%{c}u];",
                row * sx * sy,
                c * sx
            )
        }
        // A WGSL constant expression cannot evaluate to infinity. Bind the
        // bits with let so the bitcast is a runtime expression.
        Op::MaxPool {
            average,
            input: [_, h, w, c],
            output: [_, oh, ow, _],
            kernel: [kh, kw],
            stride: [sy, sx],
            pad: [py, px],
        } => {
            let (init, op, finish) = if *average {
                ("var m=0.0;", "m+v", format!("m/{}.0", kh * kw))
            } else {
                (
                    "let bits=0xff800000u;var m=bitcast<f32>(bits);",
                    "max(m,v)",
                    "m".into(),
                )
            };
            format!(
                "let p=i/{c}u; let batch=p/{}u;
                {init}
                for(var r=0u;r<{kh}u;r++){{
                    let y=(p/{ow}u%{oh}u)*{sy}u+r-{py}u;
                    for(var q=0u;q<{kw}u;q++){{
                        let x=(p%{ow}u)*{sx}u+q-{px}u;
                        if(y<{h}u && x<{w}u){{let v=a[((batch*{h}u+y)*{w}u+x)*{c}u+i%{c}u];m={op};}}
                    }}
                }}dst[i]={finish};",
                oh * ow
            )
        }
        // A smaller output needs more parallel invocations. Each thread
        // reads four adjacent inputs at once and produces four columns.
        Op::MatMul { m, k, n }
            if n.is_multiple_of(4) && k.is_multiple_of(4) && *k >= 128 && *m >= 4 =>
        {
            types.fill("vec4<f32>");
            let cols = n / 4;
            let depth = k / 4;
            let rows = if cols >= 1024 && m.is_multiple_of(8) {
                8
            } else if count < 262144 || !m.is_multiple_of(4) {
                1
            } else {
                4
            };
            let blocks = m / rows;
            count /= 4 * rows;
            let layout = if cols >= 1024 {
                let groups = cols.div_ceil(32);
                count = count / cols * groups * 32;
                format!(
                    "let u=i/32u;let t=u%{blocks}u+(u/{blocks}u/{groups}u)*{blocks}u;
                let j=u/{blocks}u%{groups}u*32u+i%32u;if(j>={cols}u){{return;}}"
                )
            } else {
                format!("let j=i%{cols}u;let t=i/{cols}u;")
            };
            let mut body = format!(
                "{layout}
                let batch=t/{blocks}u;let base=t*{rows}u;
                var z0=vec4<f32>(0.0);"
            );
            for r in 1..rows {
                write!(body, "var z{r}=z0;").unwrap();
            }
            write!(
                body,
                "for(var p=0u;p<{depth}u;p++){{let wi=(batch*{k}u+4u*p)*{cols}u+j;"
            )
            .unwrap();
            for r in 0..rows {
                write!(body, "let x{r}=a[(base+{r}u)*{depth}u+p];").unwrap();
            }
            for q in 0..4 {
                write!(body, "let w{q}=b[wi+{}u];", q * cols).unwrap();
                for r in 0..rows {
                    write!(body, "z{r}=fma(vec4<f32>(x{r}[{q}]),w{q},z{r});").unwrap();
                }
            }
            body.push('}');
            for r in 0..rows {
                write!(body, "dst[(base+{r}u)*{cols}u+j]=z{r};").unwrap();
            }
            body
        }
        Op::MatMul { m, k, n } if n.is_multiple_of(4) && *m >= 4 => {
            types[1..].fill("vec4<f32>");
            let cols = n / 4;
            let blocks = m.div_ceil(4);
            count = count / (m * n) * blocks * cols;
            format!(
                "let col=i%{cols}u;let batch=i/{cols}u/{blocks}u;
            let r=(i/{cols}u%{blocks}u)*4u;let row=batch*{m}u+r;
            var u=vec4<f32>(0.0);var v=u;var w=u;var z=u;
            for(var j=0u;j<{k}u;j++){{
                let p=row*{k}u+j;let weight=b[(batch*{k}u+j)*{cols}u+col];
                u=fma(vec4<f32>(a[p]),weight,u);
                v=fma(vec4<f32>(a[min(p+{k}u,(batch+1u)*{m}u*{k}u-1u)]),weight,v);
                w=fma(vec4<f32>(a[min(p+2u*{k}u,(batch+1u)*{m}u*{k}u-1u)]),weight,w);
                z=fma(vec4<f32>(a[min(p+3u*{k}u,(batch+1u)*{m}u*{k}u-1u)]),weight,z);
            }}
            let t=row*{cols}u+col;
            dst[t]=u;
            if(r+1u<{m}u){{dst[t+{cols}u]=v;}}
            if(r+2u<{m}u){{dst[t+2u*{cols}u]=w;}}
            if(r+3u<{m}u){{dst[t+3u*{cols}u]=z;}}"
            )
        }
        Op::MatMul { m, k, n } => format!(
            "var acc=0.0;let row=i/{n}u;let col=i%{n}u;
            for(var j=0u;j<{k}u;j++){{acc=fma(a[row*{k}u+j],b[((row/{m}u)*{k}u+j)*{n}u+col],acc);}}
            dst[i]=acc;"
        ),
        Op::GlobalAveragePool { spatial } => format!(
            "var sum=0.0;
            for(var k=0u;k<{spatial}u;k++){{sum+=a[i*{spatial}u+k];}}
            dst[i]=sum/{spatial}.0;"
        ),
        Op::Softmax { axis, inner } => {
            count /= axis;
            format!(
                "let base=(i/{inner}u)*{}u+i%{inner}u;
                var m=a[base];var sum=0.0;
                for(var j=1u;j<{axis}u;j++){{m=max(m,a[base+j*{inner}u]);}}
                for(var j=0u;j<{axis}u;j++){{sum+=exp(a[base+j*{inner}u]-m);}}
                for(var j=0u;j<{axis}u;j++){{let p=base+j*{inner}u;dst[p]=exp(a[p]-m)/sum;}}",
                axis * inner
            )
        }
        Op::Conv(c) => conv(*c, &mut types, &mut count, skip_padding),
        _ => ops::body(&s.op, &mut count, &check),
    };
    for (j, ty) in types.iter().enumerate() {
        let (name, mode) = if j + 1 == types.len() {
            ("dst", "read_write")
        } else if j == 2 && !check.is_empty() {
            ("invalid", "read_write")
        } else {
            (["a", "b", "bias", "extra"][j], "read")
        };
        writeln!(
            code,
            "@group(0) @binding({j}) var<storage,{mode}> {name}:array<{ty}>;"
        )
        .unwrap();
    }
    if matches!(s.op, Op::TopK { .. }) {
        // Rank NaNs alongside negative infinity. This gives each candidate
        // a unique destination even for non-finite input.
        code.push_str(
            "fn score(j:u32)->f32{
            let v=a[j];let bits=0xff800000u;
            return select(v,bitcast<f32>(bits),(bitcast<u32>(v)&0x7fffffffu)>0x7f800000u);
        }",
        );
    }
    if let Op::TopK { width, k } = s.op
        && width > 16_384
        && (1..=64).contains(&k)
        && s.len / k <= 65_535
    {
        code.push_str(&ops::wide_topk(width, k));
        return cleared((code, [(s.len / k) as u32, 1]));
    }
    if let Some((width, epsilon)) = match s.op {
        Op::Softmax { axis, inner: 1 } if axis >= 128 => Some((axis, None)),
        Op::LayerNorm { width, epsilon } if width >= 128 => Some((width, Some(epsilon))),
        _ => None,
    } {
        let rows = s.len / width;
        let gx = rows.min(65535);
        code.push_str(&ops::row_reduction(width, epsilon, rows, gx));
        return cleared((code, [gx as u32, rows.div_ceil(gx) as u32]));
    }
    if matches!(s.op, Op::Fourier { .. }) {
        code.push_str(&body);
        return cleared((code, [count as u32, 1]));
    }
    let blocks = count.div_ceil(128);
    let gx = blocks.min(65535);
    let gy = blocks.div_ceil(gx);
    code.push_str(
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3<u32>){",
    );
    // Fully covered one-dimensional dispatches can share a pipeline
    // across batch sizes. The bounds live in the dispatch itself.
    if gy == 1 && count.is_multiple_of(128) {
        code.push_str("let i=id.x;");
    } else {
        write!(
            code,
            "let i=id.x+id.y*{}u;if(i>={count}u){{return;}}",
            gx * 128
        )
        .unwrap();
    }
    writeln!(code, "{body}}}").unwrap();
    cleared((code, [gx as u32, gy as u32]))
}

// Reuse the standalone unary formulas at the final convolution store.
pub(super) fn activate(code: &mut String, var: &str, ty: &str, kind: Activation) {
    match kind {
        Activation::Identity => (),
        Activation::Relu => write!(code, "{var}=max({ty}(0.0),{var});").unwrap(),
        Activation::Sigmoid => write!(code, "{var}={ty}(1.0)/({ty}(1.0)+exp(-{var}));").unwrap(),
        Activation::Silu => write!(code, "{var}={var}/(1.0+exp(-{var}));").unwrap(),
        Activation::HardSwish => write!(
            code,
            "{var}={var}*clamp({var}*(1.0/6.0)+{ty}(0.5),{ty}(0.0),{ty}(1.0));"
        )
        .unwrap(),
    }
}

fn conv(c: Conv, types: &mut [&str], count: &mut usize, skip_padding: bool) -> String {
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, oc] = c.output;
    let [kh, kw] = c.kernel;
    let [sy, sx] = c.stride;
    let [py, px] = c.pad;
    let cin = ic / c.groups;
    let cout = oc / c.groups;
    let depth = c.groups == ic && ic == oc;
    let vector = (depth && oc.is_multiple_of(4)) || cout.is_multiple_of(4);
    let v = if vector { 4 } else { 1 };
    if vector {
        types[1..].fill("vec4<f32>");
    }
    let channels = oc / v;
    *count /= v;
    // Four outputs per invocation still leave eight full workgroups
    // at this size. Reuse weights and neighboring input columns.
    if depth
        && vector
        && *count >= 4096
        && w >= 4
        && matches!(c.kernel, [3, 3] | [5, 5])
        && c.stride == [1, 1]
        && c.pad == [kh / 2, kw / 2]
        && c.input == c.output
        && matches!(
            c.activation,
            Activation::Identity | Activation::Silu | Activation::HardSwish
        )
    {
        types[0] = "vec4<f32>";
        return depthwise(c, count);
    }
    // A four-pixel tile reduces weight traffic but also reduces the number
    // of parallel invocations. Keep a single pixel on smaller feature maps.
    if !skip_padding
        && *count >= 131072
        && c.groups == 1
        && cin >= 32
        && cin.is_multiple_of(4)
        && vector
        && oc >= 16
        && ow >= 4
    {
        types[0] = "vec4<f32>";
        *count = oh * ow.div_ceil(4) * c.output[0] * channels;
        return tile(c);
    }
    let mut body = format!(
        "let p=i/{channels}u;let j=i%{channels}u;
        let batch=p/{}u;var acc=bias[j];
        for(var r=0u;r<{kh}u;r++){{
            let y=(p/{ow}u%{oh}u)*{sy}u+r-{py}u;
            for(var q=0u;q<{kw}u;q++){{
                let x=(p%{ow}u)*{sx}u+q-{px}u;
                if(y>={h}u||x>={w}u){{continue;}}
                let pos=(batch*{h}u+y)*{w}u+x;
                let tap=r*{kw}u+q;",
        oh * ow
    );
    if depth {
        types[0] = types[1];
        write!(
            body,
            "acc=fma(a[pos*{channels}u+j],b[tap*{channels}u+j],acc);"
        )
        .unwrap();
    } else if vector && cin.is_multiple_of(4) {
        types[0] = "vec4<f32>";
        write!(
            body,
            "let start=pos*{}u+(j/{}u)*{}u;
            for(var k=0u;k<{}u;k++){{
                let val=a[start+k];let wi=(tap*{cin}u+4u*k)*{channels}u+j;",
            ic / 4,
            cout / 4,
            cin / 4,
            cin / 4
        )
        .unwrap();
        for l in 0..4 {
            write!(
                body,
                "acc=fma(vec4<f32>(val[{l}]),b[wi+{}u],acc);",
                channels * l
            )
            .unwrap();
        }
        body.push('}');
    } else if c.groups == 1 && cin == 3 && vector {
        // RGB pixels span three scalars. Keep the tap loop and expand
        // just the three channel products in their original order.
        for k in 0..3 {
            write!(
                body,
                "acc=fma(vec4<f32>(a[pos*3u+{k}u]),b[(tap*3u+{k}u)*{channels}u+j],acc);"
            )
            .unwrap();
        }
    } else {
        let ty = types[1];
        write!(body,"let start=pos*{ic}u+(j/{}u)*{cin}u;
            for(var k=0u;k<{cin}u;k++){{acc=fma({ty}(a[start+k]),b[(tap*{cin}u+k)*{channels}u+j],acc);}}",cout/v).unwrap();
    }
    body.push_str("}}");
    activate(&mut body, "acc", types[1], c.activation);
    body.push_str("dst[i]=acc;");
    body
}

// Reuse each weight vector for four neighboring output pixels. Split
// tiles at row boundaries so padding never reads from another sample.
fn tile(c: Conv) -> String {
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, oc] = c.output;
    let [kh, kw] = c.kernel;
    let [sy, sx] = c.stride;
    let [py, px] = c.pad;
    let cols = oc / 4;
    let width = ow.div_ceil(4);
    let k = ic / 4;
    let mut code = format!(
        "let j=i%{cols}u;let t=i/{cols}u;let row=t/{width}u;
        let batch=row/{oh}u;let ox=t%{width}u*4u;
        var z0=bias[j];var z1=z0;var z2=z0;var z3=z0;
        for(var r=0u;r<{kh}u;r++){{
            let y=(row%{oh}u)*{sy}u+r-{py}u;
            if(y>={h}u){{continue;}}
            for(var q=0u;q<{kw}u;q++){{
                let base=(batch*{h}u+y)*{w}u;let x=ox*{sx}u+q-{px}u;
                let tap=(r*{kw}u+q)*{ic}u;"
    );
    for p in 0..4 {
        write!(
            code,
            "let x{p}=x+{}u;let off{p}=(base+min(x{p},{w}u-1u))*{k}u;",
            p * sx
        )
        .unwrap();
    }
    write!(
        code,
        "for(var a0=0u;a0<{k}u;a0++){{let wi=(tap+a0*4u)*{cols}u+j;"
    )
    .unwrap();
    for p in 0..4 {
        write!(
            code,
            "let v{p}=select(vec4<f32>(0.0),a[off{p}+a0],x{p}<{w}u);"
        )
        .unwrap();
    }
    for l in 0..4 {
        write!(code, "let w{l}=b[wi+{}u];", l * cols).unwrap();
        for p in 0..4 {
            write!(code, "z{p}=fma(vec4<f32>(v{p}[{l}]),w{l},z{p});").unwrap();
        }
    }
    code.push_str("}}}");
    for p in 0..4 {
        activate(&mut code, &format!("z{p}"), "vec4<f32>", c.activation);
        write!(
            code,
            "if(ox+{p}u<{ow}u){{dst[(row*{ow}u+ox+{p}u)*{cols}u+j]=z{p};}}"
        )
        .unwrap();
    }
    code
}

// Neighboring depthwise outputs overlap horizontally. Fetch each input
// vector and each weight once per strip, visiting each output's taps in
// row-major order. Skip padded taps entirely, including the last strip.
fn depthwise(c: Conv, count: &mut usize) -> String {
    const TILE: usize = 4;
    let [batch, h, w, ic] = c.input;
    let [kh, kw] = c.kernel;
    let [py, px] = c.pad;
    let channels = ic / 4;
    let strips = w.div_ceil(TILE);
    *count = batch * h * strips * channels;
    let mut body = format!(
        "let j=i%{channels}u;let strip=i/{channels}u;
        let x=strip%{strips}u*{TILE}u;
        let row=strip/{strips}u;
        let y=row%{h}u;
        let first=row-y;"
    );
    for p in 0..TILE {
        write!(body, "var z{p}=bias[j];").unwrap();
    }
    write!(
        body,
        "for(var r=0u;r<{kh}u;r++){{
        let iy=y+r-{py}u;
        if(iy>={h}u){{continue;}}
        let base=(first+iy)*{w}u;
        let tap=r*{kw}u;"
    )
    .unwrap();
    for q in 0..kw {
        write!(body, "let w{q}=b[(tap+{q}u)*{channels}u+j];").unwrap();
    }
    for u in 0..kw + TILE - 1 {
        let interior = w.is_multiple_of(TILE) && (px..px + TILE).contains(&u);
        write!(body, "let col{u}=x+{u}u-{px}u;").unwrap();
        if !interior {
            write!(body, "if(col{u}<{w}u){{").unwrap();
        }
        write!(body, "let v{u}=a[(base+col{u})*{channels}u+j];").unwrap();
        for p in u.saturating_sub(kw - 1)..=u.min(TILE - 1) {
            write!(body, "z{p}=fma(v{u},w{},z{p});", u - p).unwrap();
        }
        if !interior {
            body.push('}');
        }
    }
    body.push('}');
    for p in 0..TILE {
        if !w.is_multiple_of(TILE) {
            write!(body, "if(x+{p}u<{w}u){{").unwrap();
        }
        activate(&mut body, &format!("z{p}"), "vec4<f32>", c.activation);
        write!(body, "dst[(row*{w}u+x+{p}u)*{channels}u+j]=z{p};").unwrap();
        if !w.is_multiple_of(TILE) {
            body.push('}');
        }
    }
    body
}
