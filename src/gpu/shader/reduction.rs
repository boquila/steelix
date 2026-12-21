//! Small outputs with long reductions need more parallelism than one lane
//! per result. Each workgroup accumulates one output, then reduces in shared memory.
use super::*;

pub(super) fn parallel(step: &Step) -> Option<(String, [u32; 2])> {
    if step.len > 65535 {
        return None;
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
