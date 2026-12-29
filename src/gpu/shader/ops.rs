use super::*;

// One workgroup per real frame, with an in-place radix-2 transform.
fn fourier(len: usize, hop: usize, frames: usize, signal: usize, window: bool) -> String {
    let weight = if window { "*b[j]" } else { "" };
    let sample = if signal < len {
        format!("var v=0.0;if(j<{signal}u){{v=a[base+j]{weight};}}")
    } else {
        format!("let v=a[base+j]{weight};")
    };
    let shift = 32 - len.ilog2();
    format!("var<workgroup> data:array<vec2<f32>,{len}>;
    @compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) tid:u32){{
        let base=(g.x/{frames}u)*{signal}u+(g.x%{frames}u)*{hop}u;
        for(var j=tid;j<{len}u;j+=128u){{{sample}data[reverseBits(j)>>{shift}u]=vec2<f32>(v,0.0);}}
        workgroupBarrier();
        for(var h=1u;h<{len}u;h*=2u){{
            for(var j=tid;j<{len}u/2u;j+=128u){{
                let k=j/h*2u*h+j%h;
                let angle=-3.14159265359*f32(j%h)/f32(h);
                let u=data[k];let v=data[k+h];let t=v*cos(angle)+vec2<f32>(-v.y,v.x)*sin(angle);
                data[k]=u+t;data[k+h]=u-t;
            }}
            workgroupBarrier();
        }}
        for(var j=tid;j<={len}u/2u;j+=128u){{
            let i=g.x*({len}u+2u)+2u*j;
            dst[i]=data[j].x;dst[i+1u]=data[j].y;
        }}
    }}")
}

// Keep both GELU formulas and their operation order identical in the
// scalar map and each component of the vectorized projection store.
pub(super) fn erf(kind: Map, target: &str) -> String {
    let (arg, result) = match kind {
        Map::Gelu => ("v*0.70710678118", "0.5*v*(1.0+e)"),
        Map::ErfGelu => ("v/1.41421356237", "v*(1.0+e)*0.5"),
        Map::Erf => ("v", "e"),
        _ => unreachable!("only erf and its GELU variants"),
    };
    format!(
        "let x={arg};let t=1.0/(1.0+0.3275911*abs(x));
        let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;
        let e=sign(x)*(1.0-p*exp(-x*x));{target}{result};"
    )
}

pub(super) const TANH_GELU: &str = "0.5*x*(1.0+tanh(0.7978845608028654*(x+0.044715*x*x*x)))";

pub(super) fn body(op: &Op, count: &mut usize, check: &str) -> String {
    match *op {
        Op::Map(f) | Op::BiasGelu { kind: f, .. } => {
            let expr = match f {
                Map::Neg => "-x",
                Map::Abs => "abs(x)",
                Map::Sin => "sin(x)",
                Map::Cos => "cos(x)",
                Map::Exp => "exp(x)",
                Map::Log => "log(x)",
                Map::Sqrt => "sqrt(x)",
                // DXC's tanh loses accuracy even at x=2. A nonpositive
                // exponent avoids overflow. Near zero tanh rounds to x.
                Map::Tanh => {
                    return "let x=a[i];let z=exp(-2.0*abs(x));
                        dst[i]=select(sign(x)*(1.0-z)/(1.0+z),x,abs(x)<0.00025);"
                        .into();
                }
                Map::ClassIndex(k) => {
                    return format!(
                        "let x=a[i];dst[i]=select(-1.0,x,x>=0.0 && x<{k}.0 && x==trunc(x));"
                    );
                }
                Map::Reciprocal => "1.0/x",
                Map::Ceil => "ceil(x)",
                Map::Floor => "floor(x)",
                Map::Trunc => "trunc(x)",
                Map::Bool => "select(0.0,1.0,x!=0.0)",
                Map::Not => "select(0.0,1.0,x==0.0)",
                Map::UInt8 => "trunc(x)-floor(trunc(x)/256.0)*256.0",
                Map::TanhGelu => TANH_GELU,
                Map::HardSwish => "x*clamp(x*(1.0/6.0)+0.5,0.0,1.0)",
                Map::AffineHardSwish(factors) => {
                    let [a, b, c, d] = factors.map(f32::to_bits);
                    return format!("let x=a[i]*bitcast<f32>({a}u)+bitcast<f32>({b}u);
                        dst[i]=(x*clamp(x*(1.0/6.0)+0.5,0.0,1.0))*bitcast<f32>({c}u)+bitcast<f32>({d}u);");
                }
                Map::HardSigmoid(alpha, beta) => {
                    return format!(
                        "dst[i]=clamp(a[i]*bitcast<f32>({}u)+bitcast<f32>({}u),0.0,1.0);",
                        alpha.to_bits(),
                        beta.to_bits()
                    );
                }
                Map::Clip(lo, hi) => return format!("dst[i]=clamp(a[i],{lo:?},{hi:?});"),
                Map::Gelu | Map::ErfGelu | Map::Erf => {
                    let input = if let Op::BiasGelu { width, .. } = op {
                        format!("a[i]+b[i%{width}u]")
                    } else {
                        "a[i]".into()
                    };
                    return format!("let v={input};{}", erf(f, "dst[i]="));
                }
            };
            format!("let x=a[i];dst[i]={expr};")
        }
        Op::Fourier {
            len,
            hop,
            frames,
            signal,
            window,
        } => {
            *count /= len + 2;
            fourier(len, hop, frames, signal, window)
        }
        Op::LayerNorm { width, epsilon } => {
            *count /= width;
            format!(
                "let base=i*{width}u;var sum=0.0;
            for(var j=0u;j<{width}u;j++){{sum+=a[base+j];}}
            let mean=sum/{width}.0;var v=0.0;
            for(var j=0u;j<{width}u;j++){{let t=a[base+j]-mean;v+=t*t;}}
            let inv=inverseSqrt(v/{width}.0+{epsilon:?});
            for(var j=0u;j<{width}u;j++){{dst[base+j]=(a[base+j]-mean)*inv*b[j]+bias[j];}}"
            )
        }
        Op::GridSample {
            image: [c, h, w],
            points,
            align_corners,
        } => {
            let align = usize::from(align_corners);
            let shift = 1 - align;
            format!(
                "let plane=i/{points}u;let index=(plane/{c}u*{points}u+i%{points}u)*2u;
            let xy=vec2<f32>(b[index],b[index+1u]);
            let size=vec2<f32>({w}.0,{h}.0);
            let p=((xy+vec2<f32>(1.0))*(size-vec2<f32>({align}.0))-vec2<f32>({shift}.0))*0.5;
            if(!all(p>vec2<f32>(-1.0)) || !all(p<size)){{dst[i]=0.0;return;}}
            let corner=vec2<i32>(floor(p));let f=p-vec2<f32>(corner);
            let lo=vec2<u32>(corner);let hi=vec2<u32>(corner+vec2<i32>(1));
            let base=plane*{h}u*{w}u;var v=vec4<f32>(0.0);
            if(lo.x<{w}u && lo.y<{h}u){{v.x=a[base+lo.y*{w}u+lo.x];}}
            if(hi.x<{w}u && lo.y<{h}u){{v.y=a[base+lo.y*{w}u+hi.x];}}
            if(lo.x<{w}u && hi.y<{h}u){{v.z=a[base+hi.y*{w}u+lo.x];}}
            if(hi.x<{w}u && hi.y<{h}u){{v.w=a[base+hi.y*{w}u+hi.x];}}
            dst[i]=mix(mix(v.x,v.y,f.x),mix(v.z,v.w,f.x),f.y);"
            )
        }
        Op::Reduce { kind, width, inner } => {
            let (update, result) = match kind {
                Reduction::L2 => ("acc+=v*v;", "sqrt(acc)"),
                Reduction::Sum => ("acc+=v;", "acc"),
                Reduction::Mean => ("acc+=v;", &*format!("acc/{width}.0")),
                Reduction::Max => ("m=max(m,v);", "m"),
                Reduction::ArgMax => ("if(v>m){m=v;idx=j;}", "f32(idx)"),
            };
            format!("let base=(i/{inner}u)*{width}u*{inner}u+i%{inner}u;var acc=0.0;var m=a[base];var idx=0u;
            for(var j=0u;j<{width}u;j++){{let v=a[base+j*{inner}u];{update}}}dst[i]={result};")
        }
        Op::Gather {
            inner,
            width,
            indices,
        }
        | Op::GatherRows {
            inner,
            width,
            indices,
        } => {
            let pos = if matches!(op, Op::GatherRows { .. }) {
                "row".to_owned()
            } else {
                format!("row%{indices}u")
            };
            format!(
                "let row=i/{inner}u;let raw=b[{pos}];let p=i32(raw);let j=u32(select(p,p+{width},p<0));{check}dst[i]=a[(row/{indices}u*{width}u+j)*{inner}u+i%{inner}u];"
            )
        }
        Op::GatherElements {
            width,
            inner,
            count,
        } => format!(
            "let raw=b[i];let p=i32(raw);let j=u32(select(p,p+{width},p<0));{check}dst[i]=a[(i/{inner}u/{count}u*{width}u+j)*{inner}u+i%{inner}u];"
        ),
        Op::MaxProjection { rows, k, n } => format!(
            "let base=i/{n}u*{rows}u;let col=i%{n}u;
            let bits=0xff800000u;var peak=bitcast<f32>(bits);
            for(var row=0u;row<{rows}u;row++){{
                var sum=0.0;
                for(var j=0u;j<{k}u;j++){{sum=fma(a[(base+row)*{k}u+j],b[j*{n}u+col],sum);}}
                peak=max(peak,sum);
            }}dst[i]=peak;"
        ),
        Op::Remap { inner } => format!(
            "let raw=b[i/{inner}u];let j=u32(max(0.0,raw));{check}dst[i]=select(a[j*{inner}u+i%{inner}u],0.0,raw<0.0);"
        ),
        // A lane owns one candidate. Count better entries to get its unique
        // destination. Equal scores keep their original index order. Bound
        // the quadratic work to medium rows with large insertion lists.
        Op::TopK { width, k } if (64..=32768).contains(&width) && k >= 32 => {
            *count = *count / k * width;
            format!(
                "let row=i/{width}u;let base=row*{width}u;
            let v=score(i);
            var rank=0u;
            for(var j=0u;j<{width}u;j++){{
                let u=score(base+j);
                rank+=u32(u>v || (u==v && base+j<i));
                if(rank>={k}u){{return;}}
            }}
            dst[row*{k}u+rank]=f32(i-base);"
            )
        }
        Op::TopK { width, k } => {
            *count /= k;
            format!("let base=i*{width}u;let out=i*{k}u;var used=0u;
            for(var j=0u;j<{width}u;j++){{
                let v=score(base+j);
                if(used=={k}u && v<=score(base+u32(dst[out+{k}u-1u]))){{continue;}}
                var p=min(used,{k}u-1u);
                while(p>0u){{let prev=dst[out+p-1u];if(score(base+u32(prev))>=v){{break;}}dst[out+p]=prev;p--;}}
                dst[out+p]=f32(j);used=min(used+1u,{k}u);
            }}")
        }
        Op::DepthTranspose {
            input: [_, h, w, c],
            output: [_, oh, ow, _],
        } => format!(
            "let p=i/{c}u;let j=i%{c}u;
            let base=p/({oh}u*{ow}u)*{h}u*{w}u;let y=p/{ow}u%{oh}u+1u;let x=p%{ow}u+1u;var sum=0.0;
            for(var r=y%2u;r<4u;r+=2u){{
                let v=(y-r)/2u;if(v>={h}u){{continue;}}
                for(var q=x%2u;q<4u;q+=2u){{
                    let u=(x-q)/2u;if(u<{w}u){{sum+=a[(base+v*{w}u+u)*{c}u+j]*b[j*16u+r*4u+q];}}
                }}
            }}dst[i]=sum;"
        ),
        Op::Upsample {
            input: [_, h, w, c],
            output: [_, oh, ow, channels],
        }
        | Op::UpsampleAligned {
            input: [_, h, w, c],
            output: [_, oh, ow, channels],
        }
        | Op::UpsampleArgMax {
            input: [_, h, w, c],
            output: [_, oh, ow, channels],
            ..
        } => {
            let position = |i: String, n: usize, m: usize| {
                if n == m {
                    return format!("f32({i})");
                }
                let pos = if matches!(
                    op,
                    Op::UpsampleAligned { .. }
                        | Op::UpsampleArgMax {
                            align_corners: true,
                            ..
                        }
                ) {
                    format!("f32({i})*{}.0/{}.0", n - 1, (m - 1).max(1))
                } else {
                    format!("(f32({i})+0.5)*{n}.0/{m}.0-0.5")
                };
                format!("clamp({pos},0.0,{}.0)", n - 1)
            };
            let y = position(format!("p/{ow}u%{oh}u"), h, oh);
            let x = position(format!("p%{ow}u"), w, ow);
            let sample = format!(
                "mix(mix(a[(a0+x0)*{c}u+j],a[(a0+x1)*{c}u+j],fract(x)),mix(a[(a1+x0)*{c}u+j],a[(a1+x1)*{c}u+j],fract(x)),fract(y))"
            );
            let store = if matches!(op, Op::UpsampleArgMax { .. }) {
                format!(
                    "var best=0.0;var idx=0u;
                for(var j=0u;j<{c}u;j++){{let v={sample};if(j==0u || v>best){{best=v;idx=j;}}}}
                dst[i]=f32(idx);"
                )
            } else {
                format!("let j=i%{c}u;dst[i]={sample};")
            };
            format!(
                "let p=i/{channels}u;let base=p/({oh}u*{ow}u)*{h}u*{w}u;
            let y={y};let x={x};
            let a0=base+u32(y)*{w}u;let a1=base+min(u32(y)+1u,{h}u-1u)*{w}u;
            let x0=u32(x);let x1=min(x0+1u,{w}u-1u);
            {store}"
            )
        }
        _ => unreachable!(),
    }
}

// A workgroup owns a whole row. Every lane crosses every barrier,
// including the ones beyond the final element of an uneven row.
pub(super) fn row_reduction(width: usize, epsilon: Option<f32>, rows: usize, gx: usize) -> String {
    let (init, collect, center, second, output) = if let Some(eps) = epsilon {
        (
            "0.0",
            "v+=a[base+j];",
            format!("scratch[0]/{width}.0"),
            "let d=a[base+j]-center;v+=d*d;",
            format!("(a[base+j]-center)*inverseSqrt(scratch[0]/{width}.0+{eps:?})*b[j]+bias[j]"),
        )
    } else {
        (
            "a[base]",
            "v=max(v,a[base+j]);",
            "scratch[0]".to_string(),
            "v+=exp(a[base+j]-center);",
            "exp(a[base+j]-center)/scratch[0]".to_string(),
        )
    };
    let first = super::reduction::fold(128, 1, "scratch", epsilon.is_none());
    let second_fold = super::reduction::fold(128, 1, "scratch", false);
    format!("var<workgroup> scratch:array<f32,128>;
    @compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){{
        let row=g.x+g.y*{gx}u;
        if(row>={rows}u){{return;}}
        let base=row*{width}u;
        var v={init};
        for(var j=lane;j<{width}u;j+=128u){{{collect}}}
        scratch[lane]=v;
        {first}
        let center={center};
        workgroupBarrier();
        v=0.0;
        for(var j=lane;j<{width}u;j+=128u){{{second}}}
        scratch[lane]=v;
        {second_fold}
        for(var j=lane;j<{width}u;j+=128u){{dst[base+j]={output};}}
    }}")
}

// Each lane keeps its best k indices in descending score order. A width
// over 16,384 gives every lane at least 64 candidates, so its list cannot
// run out before all k selections. Merge the heads, preferring lower
// indices on ties, then advance only the winning lane.
pub(super) fn wide_topk(width: usize, k: usize) -> String {
    format!("var<workgroup> best:array<u32,256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){{
    let base=g.x*{width}u;
    var picks:array<u32,{k}>;
    var used=0u;
    for (var i=lane;i<{width}u;i+=256u){{
        let v=score(base+i);
        if(used=={k}u && v<=score(base+picks[{k}u-1u])){{continue;}}
        var p=min(used,{k}u-1u);
        while(p>0u){{
            let prev=picks[p-1u];
            if(score(base+prev)>=v){{break;}}
            picks[p]=prev;
            p--;
        }}
        picks[p]=i;
        used=min(used+1u,{k}u);
    }}
    var cursor=0u;
    for(var rank=0u;rank<{k}u;rank++){{
        best[lane]=picks[cursor];
        workgroupBarrier();
        for(var s=128u;s>0u;s/=2u){{
            if(lane<s){{
                let i=best[lane];let j=best[lane+s];
                let x=score(base+i);let y=score(base+j);
                if(y>x || (x==y && j<i)){{best[lane]=j;}}
            }}
            workgroupBarrier();
        }}
        let winner=best[0];
        if(winner%256u==lane){{cursor++;}}
        if(lane==0u){{dst[g.x*{k}u+rank]=f32(winner);}}
        workgroupBarrier();
    }}
}}
")
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn windowed_fourier_pads_after_multiplying_real_samples() {
    use crate::{cpu::Cpu, gpu::Wgpu, value::Tensor};
    let (len, frames, signal) = (64, 1, 21);
    let count = 3 * (len + 2);
    let plan = Plan {
        input: 0,
        outputs: vec![2],
        input_shape: vec![3, signal],
        output_shapes: vec![vec![3, len / 2 + 1, 2]],
        slots: vec![
            Slot {
                size: 3 * signal,
                initial: None,
            },
            Slot {
                size: len,
                initial: Some((0..len).map(|j| (j % 7) as f32 * 0.125).collect()),
            },
            Slot {
                size: count,
                initial: None,
            },
        ],
        steps: vec![Step {
            op: Op::Fourier {
                len,
                hop: len,
                frames,
                signal,
                window: true,
            },
            src: vec![0, 1],
            dst: 2,
            len: count,
        }],
    };
    let x: Vec<_> = (0..3 * signal)
        .map(|i| (i % 11) as f32 * 0.25 - 1.0)
        .collect();
    let run = |backend: &dyn Backend| {
        let mut out = Tensor {
            typed: Default::default(),
            shape: plan.output_shapes[0].clone(),
            data: vec![0.; count],
        };
        backend
            .compile(&plan)
            .unwrap()
            .run(&x, std::slice::from_mut(&mut out))
            .unwrap();
        out.data
    };
    let expected = run(&Cpu::default());
    let actual = run(&Wgpu);
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        assert!(
            (a - b).abs() < 2e-5,
            "frequency component {i}: expected {a} got {b}"
        );
    }
}
