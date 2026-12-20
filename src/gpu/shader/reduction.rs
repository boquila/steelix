//! Small outputs with long reductions need more parallelism than one lane
//! per result. Each workgroup accumulates one output, then reduces in shared memory.
use super::*;

pub(super) fn parallel(step: &Step) -> Option<(String, [u32; 2])> {
    if step.len > 65535 {
        return None;
    }
    let (width, inputs, body, finish) = match step.op {
        Op::Reduce {
            kind: kind @ (Reduction::Sum | Reduction::Mean),
            width,
            inner,
        } if width >= 256 => (
            width,
            1,
            format!(
                "let base=idx/{inner}u*{width}u*{inner}u+idx%{inner}u;val+=a[base+j*{inner}u];"
            ),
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
    @group(0) @binding(0) var<storage,read> a:array<f32>;
    {other}
    @group(0) @binding({inputs}) var<storage,read_write> dst:array<f32>;
    var<workgroup> partial:array<f32,{lanes}>;
    @compute @workgroup_size({lanes})
    fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){{
        let idx=g.x;
        var val=0.0;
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
    Some((code, [step.len as u32, 1]))
}
