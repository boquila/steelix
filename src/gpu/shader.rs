//! Specialize constants and indexing at session creation. Vectorized
//! convolutions share input fetches across adjacent output channels.
use crate::backend::*;
use std::fmt::Write;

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

pub(super) fn generate(s: &Step) -> (String, [u32; 2]) {
    let mut count = s.len;
    let mut types = vec!["f32"; s.src.len() + 1];
    let body = match &s.op {
        Op::Copy {
            rows,
            width,
            from,
            to,
            src_pitch,
            dst_pitch,
        } => {
            count = rows * width;
            format!(
                "let row=i/{width}u;let col=i%{width}u;
                dst[row*{dst_pitch}u+{to}u+col]=a[row*{src_pitch}u+{from}u+col];"
            )
        }
        Op::Permute { shape, strides } => format!("dst[i]=a[{}];", index(shape, strides)),
        Op::Unary(act) => match act {
            Activation::Sigmoid => "dst[i]=1.0/(1.0+exp(-a[i]));",
            Activation::Relu => "dst[i]=max(0.0,a[i]);",
            Activation::Silu => "dst[i]=a[i]/(1.0+exp(-a[i]));",
            Activation::Identity => "dst[i]=a[i];",
        }
        .into(),
        Op::Binary { kind, shape, a, b } => {
            let symbol = match kind {
                Binary::Add => "+",
                Binary::Sub => "-",
                Binary::Mul => "*",
                Binary::Div => "/",
            };
            format!(
                "dst[i]=a[{}] {symbol} b[{}];",
                index(shape, a),
                index(shape, b)
            )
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
        Op::MaxPool {
            input: [_, h, w, c],
            output: [_, oh, ow, _],
            kernel: [kh, kw],
            stride: [sy, sx],
            pad: [py, px],
        } => {
            format!(
                "let p=i/{c}u; let batch=p/{}u;
                var m=bitcast<f32>(0xff800000u);
                for(var r=0u;r<{kh}u;r++){{
                    let y=(p/{ow}u%{oh}u)*{sy}u+r-{py}u;
                    for(var q=0u;q<{kw}u;q++){{
                        let x=(p%{ow}u)*{sx}u+q-{px}u;
                        if(y<{h}u && x<{w}u){{m=max(m,a[((batch*{h}u+y)*{w}u+x)*{c}u+i%{c}u]);}}
                    }}
                }}dst[i]=m;",
                oh * ow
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
        Op::Conv(c) => conv(*c, &mut types, &mut count),
    };
    let mut code = String::new();
    for (j, ty) in types.iter().enumerate() {
        let (name, mode) = if j == s.src.len() {
            ("dst", "read_write")
        } else {
            (["a", "b", "bias"][j], "read")
        };
        writeln!(
            code,
            "@group(0) @binding({j}) var<storage,{mode}> {name}:array<{ty}>;"
        )
        .unwrap();
    }
    let blocks = count.div_ceil(128);
    let gx = blocks.min(65535);
    let gy = blocks.div_ceil(gx);
    writeln!(
        code,
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3<u32>){{
        let i=id.x+id.y*{}u;if(i>={count}u){{return;}}
        {body}
    }}",
        gx * 128
    )
    .unwrap();
    (code, [gx as u32, gy as u32])
}

fn conv(c: Conv, types: &mut [&str], count: &mut usize) -> String {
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
    } else {
        let ty = types[1];
        write!(body,"let start=pos*{ic}u+(j/{}u)*{cin}u;
            for(var k=0u;k<{cin}u;k++){{acc=fma({ty}(a[start+k]),b[(tap*{cin}u+k)*{channels}u+j],acc);}}",cout/v).unwrap();
    }
    body.push_str("}}");
    if matches!(c.activation, Activation::Silu) {
        body.push_str("acc=acc/(1.0+exp(-acc));");
    }
    body.push_str("dst[i]=acc;");
    body
}
