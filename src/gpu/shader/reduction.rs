//! Small outputs with long reductions need more parallelism than one lane
//! per result. Reduce each group of partial sums in shared memory.
use super::*;

pub(super) fn parallel(step: &Step) -> Option<(String, [u32; 2])> {
    if let Op::QuantizationRange { len } = step.op {
        let fold = fold(256, 1, "bounds", true);
        let code = format!(
            "{QUANT_DIV}
            @group(0) @binding(0) var<storage,read> a:array<f32>;
            @group(0) @binding(1) var<storage,read_write> dst:array<f32>;
            var<workgroup> bounds:array<vec2<f32>,256>;
            @compute @workgroup_size(256)
            fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
                var pair=vec2<f32>(0.);
                for(var j=lane;j<{len}u;j+=256u){{ pair=max(pair,vec2<f32>(-a[j],a[j])); }}
                bounds[lane]=pair;
                {fold}
                if lane==0u {{
                    let v=bounds[0]; let s=ratio(v.x+v.y,255.,g.z);
                    let scale=select(1.,s,s>0.);
                    dst[0]=scale;
                    dst[1]=clamp(round(ratio(v.x,scale,g.z)),0.,255.);
                }}
            }}"
        );
        return Some((code, [1, 1]));
    }
    if step.len > 65535 {
        return None;
    }
    if let Op::MatMul { m, k, n } = step.op
        && (1..=16).contains(&m)
        && k >= 256
        && (64..=512).contains(&n)
        && n.is_multiple_of(16)
    {
        return Some(short_matrix(m, k, n, step.len));
    }
    // Read neighboring channels together, preserving the original 256-lane
    // reduction tree independently in every component of the vector.
    let vector = matches!(step.op,
        Op::Reduce { kind: Reduction::Sum | Reduction::Mean, inner, .. }
        if inner.is_multiple_of(4) && step.len.is_multiple_of(4) && step.len >= 256
    );
    let (ty, pack) = if vector { ("vec4<f32>", 4) } else { ("f32", 1) };
    let (width, inputs, body, finish) = match step.op {
        Op::Reduce {
            kind: kind @ (Reduction::Sum | Reduction::Mean),
            width,
            inner,
        } if width >= 256 => (
            width,
            1,
            {
                let pitch = inner / pack;
                format!(
                    "let base=idx/{pitch}u*{width}u*{pitch}u+idx%{pitch}u;val+=a[base+j*{pitch}u];"
                )
            },
            if matches!(kind, Reduction::Mean) {
                format!("/{width}.0")
            } else {
                String::new()
            },
        ),
        Op::GlobalAveragePool { spatial } if spatial >= 256 => (
            spatial,
            1,
            format!("val+=a[idx*{spatial}u+j];"),
            format!("/{spatial}.0"),
        ),
        Op::MatMul { m, k, n } if m <= 16 && k >= 128 && n <= 512 => (
            k,
            2,
            format!(
                "let row=idx/{n}u;let col=idx%{n}u;val=fma(a[row*{k}u+j],b[((row/{m}u)*{k}u+j)*{n}u+col],val);"
            ),
            String::new(),
        ),
        _ => return None,
    };
    let other = if inputs == 2 {
        "@group(0) @binding(1) var<storage,read> b:array<f32>;"
    } else {
        ""
    };
    let lanes = 256;
    let half = lanes / 2;
    let code = format!(
        "
    @group(0) @binding(0) var<storage,read> a:array<{ty}>;
    {other}
    @group(0) @binding({inputs}) var<storage,read_write> dst:array<{ty}>;
    var<workgroup> partial:array<{ty},{lanes}>;
    @compute @workgroup_size({lanes})
    fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){{
        let idx=g.x;
        var val={ty}(0.0);
        for(var j=lane;j<{width}u;j+={lanes}u){{{body}}}
        partial[lane]=val;
        workgroupBarrier();
        for(var stride={half}u;stride>0u;stride/=2u){{
            if(lane<stride){{partial[lane]+=partial[lane+stride];}}
            workgroupBarrier();
        }}
        if(lane==0u){{dst[idx]=partial[0]{finish};}}
    }}"
    );
    Some((code, [(step.len / pack) as u32, 1]))
}

// Two levels of a halving reduction share one barrier. The same lane now
// evaluates (a+c) + (b+d), keeping the order of the original floating-point
// operations. No other lane reads the value it overwrites in this round.
pub(in crate::gpu) fn fold(lanes: usize, packs: usize, name: &str, maximum: bool) -> String {
    use std::fmt::Write;

    debug_assert!(lanes.is_power_of_two());
    let mut code = "workgroupBarrier();".to_owned();
    let mut size = lanes;
    while size > 1 {
        let span = size.min(4);
        let width = size / span;
        write!(code, "if(lane<{width}u){{").unwrap();
        for pack in 0..packs {
            let item = |n: usize| format!("{name}[lane+{}u]", pack * lanes + n * width);
            let join = |a: String, b: String| {
                if maximum {
                    format!("max({a},{b})")
                } else {
                    format!("({a}+{b})")
                }
            };
            let pair = |i| join(item(i), item(i + span / 2));
            let result = if span == 4 {
                join(pair(0), pair(1))
            } else {
                pair(0)
            };
            write!(code, "{}={result};", item(0)).unwrap();
        }
        code.push_str("}workgroupBarrier();");
        size = width;
    }
    code
}

// Cover 16 adjacent columns per workgroup. Each lane holds four of
// the original 256 partial sums. Keep the two largest reduction strides
// in registers, then cooperate on the remaining six.
fn short_matrix(m: usize, k: usize, n: usize, len: usize) -> (String, [u32; 2]) {
    let pitch = n / 4;
    let blocks = n / 16;
    let mut code = format!(
        "{ROUND4}
        @group(0) @binding(0) var<storage,read> a:array<f32>;
        @group(0) @binding(1) var<storage,read> b:array<vec4<f32>>;
        @group(0) @binding(2) var<storage,read_write> dst:array<vec4<f32>>;
        var<workgroup> partial:array<vec4<f32>,256>;
        @compute @workgroup_size(256)
        fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
            let row=g.x/{blocks}u;
            let col=(g.x%{blocks}u)*4u+lane%4u;
            let r=lane/4u;
            let a0=row*{k}u;
            let b0=(row/{m}u)*{k}u*{pitch}u+col;
            var z0=vec4<f32>(0.0);
            var z1=vec4<f32>(0.0);
            var z2=vec4<f32>(0.0);
            var z3=vec4<f32>(0.0);
            for(var p=r;p<{k}u;p+=256u){{"
    );
    for i in 0..4 {
        write!(code, "{{let j=p+{}u;", 64 * i).unwrap();
        let tail = i != 0 && !k.is_multiple_of(256);
        if tail {
            write!(code, "if(j<{k}u){{").unwrap();
        }
        write!(code, "z{i}=fma(vec4<f32>(a[a0+j]),b[b0+j*{pitch}u],z{i});").unwrap();
        if tail {
            code.push('}');
        }
        code.push('}');
    }
    code.push_str(
        "}
        partial[(lane%4u)*64u+r]=rounded(z0+z2,g.z)+rounded(z1+z3,g.z);",
    );
    code.push_str(&fold(64, 4, "partial", false));
    code.push_str("if(lane<4u){dst[g.x*4u+lane]=partial[lane*64u];}}");
    (code, [(len / 16) as u32, 1])
}

// Short projections use a 256-way tree for long rows and a serial fused
// multiply-add for short rows. Apply the bias only after the final sum.
pub(super) fn activated(m: usize, k: usize, n: usize, kind: Activation) -> (String, [u32; 2]) {
    let mut code = String::from(
        "
        @group(0) @binding(0) var<storage, read> a:array<f32>;
        @group(0) @binding(1) var<storage, read> b:array<f32>;
        @group(0) @binding(2) var<storage, read> bias:array<f32>;
        @group(0) @binding(3) var<storage, read_write> dst:array<f32>;",
    );
    let len = m * n;
    let grid = if k >= 128 {
        write!(
            code,
            "
        var<workgroup> partial:array<f32,256>;
        @compute @workgroup_size(256)
        fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
            let i=g.x;let row=i/{n}u;let col=i%{n}u;var acc=0.0;
            for(var j=lane;j<{k}u;j+=256u){{acc=fma(a[row*{k}u+j],b[j*{n}u+col],acc);}}
            partial[lane]=acc;"
        )
        .unwrap();
        code.push_str(&fold(256, 1, "partial", false));
        code.push_str("if(lane!=0u){return;}var v=partial[0]+bias[col];");
        [len as u32, 1]
    } else {
        write!(
            code,
            "
        @compute @workgroup_size(128)
        fn main(@builtin(global_invocation_id) g:vec3<u32>){{
            let i=g.x;if(i>={len}u){{return;}}
            let row=i/{n}u;let col=i%{n}u;var acc=0.0;
            for(var j=0u;j<{k}u;j++){{acc=fma(a[row*{k}u+j],b[j*{n}u+col],acc);}}
            var v=acc+bias[col];"
        )
        .unwrap();
        [len.div_ceil(128) as u32, 1]
    };
    activate(&mut code, "v", "f32", kind);
    code.push_str("dst[i]=v;}");
    (code, grid)
}
