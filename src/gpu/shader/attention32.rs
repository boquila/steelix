//! Four adjacent queries share key and value reads. Reuse a single workgroup
//! array for both softmax reductions and all four probability rows.
use std::fmt::Write;

pub(super) fn shader(t: usize, len: usize) -> (String, [u32; 2]) {
    assert!((32..=1024).contains(&t) && t.is_multiple_of(32));
    assert!(len > 0 && len.is_multiple_of(t * 32));
    let lanes = t.next_power_of_two().min(128);
    let columns = t.div_ceil(lanes);
    let groups = len / (32 * 4);
    let gx = groups.min(65535);
    let rows = t / 4;
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage, read> query: array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> key: array<f32>;
    @group(0) @binding(2) var<storage, read> value: array<vec4<f32>>;
    @group(0) @binding(3) var<storage, read> scale: array<f32>;
    @group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;
    var<workgroup> scratch: array<vec4<f32>, {}>;
    @compute @workgroup_size({lanes})
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let tile=g.x+g.y*{gx}u;
        if(tile>={groups}u){{return;}}
        let head=tile/{rows}u;
        let row=tile%{rows}u;
        let factor=vec4<f32>(scale[0]);",
        t.max(lanes)
    );
    // Clamp only the key read for a partial stripe. The duplicate cannot
    // change the maximum and must not enter the sum or the output.
    for c in 0..columns {
        write!(
            code,
            "let col{c}=lane+{}u;
            let k{c}=head*32u*{t}u+min(col{c},{t}u-1u);
            var z{c}=vec4<f32>(0.0);",
            c * lanes
        )
        .unwrap();
    }
    code.push_str("for(var p=0u;p<8u;p++){");
    for i in 0..4 {
        write!(code, "let q{i}=query[tile*32u+{}u+p];", i * 8).unwrap();
    }
    for j in 0..4 {
        write!(code, "let x{j}=vec4<f32>(q0[{j}],q1[{j}],q2[{j}],q3[{j}]);").unwrap();
        for c in 0..columns {
            write!(
                code,
                "z{c}=fma(x{j},vec4<f32>(key[k{c}+(p*4u+{j}u)*{t}u]),z{c});"
            )
            .unwrap();
        }
    }
    code.push_str("}z0*=factor;var peak=z0;");
    for c in 1..columns {
        write!(code, "z{c}*=factor;peak=max(peak,z{c});").unwrap();
    }
    code.push_str("scratch[lane]=peak;");
    reduce(&mut code, lanes, "max(a,b)");
    code.push_str("let center=scratch[0];workgroupBarrier();");
    for c in 0..columns {
        write!(code, "z{c}=exp(z{c}-center);").unwrap();
    }
    // Preserve the unfused softmax summation order. Short rows use a
    // sequential sum. Longer rows reduce every 128th value first.
    code.push_str("var total=vec4<f32>(0.0);");
    if t < 128 {
        write!(
            code,
            "scratch[lane]=z0;workgroupBarrier();
            for(var j=0u;j<{t}u;j++){{total+=scratch[j];}}"
        )
        .unwrap();
    } else {
        for c in 0..columns {
            write!(code, "if(col{c}<{t}u){{total+=z{c};}}").unwrap();
        }
        code.push_str("scratch[lane]=total;");
        reduce(&mut code, lanes, "a+b");
        code.push_str("total=scratch[0];");
    }
    code.push_str("workgroupBarrier();");
    for c in 0..columns {
        write!(code, "if(col{c}<{t}u){{scratch[col{c}]=z{c}/total;}}").unwrap();
    }
    code.push_str("workgroupBarrier();");
    // V and the result are both channel-major. Keep four independent
    // accumulators in each of 32 lanes and visit keys in their original order.
    write!(
        code,
        "if(lane>=32u){{return;}}
        let base=(head*32u+lane)*{rows}u;
        var acc=vec4<f32>(0.0);
        for(var j=0u;j<{rows}u;j+=2u){{
            let v0=value[base+j];let v1=value[base+j+1u];"
    )
    .unwrap();
    for i in 0..8 {
        write!(
            code,
            "acc=fma(vec4<f32>(v{}[{}]),scratch[4u*j+{i}u],acc);",
            i / 4,
            i % 4
        )
        .unwrap();
    }
    code.push_str("}dst[base+row]=acc;}");

    (code, [gx as u32, groups.div_ceil(gx) as u32])
}

pub(super) fn reduce(code: &mut String, lanes: usize, combine: &str) {
    write!(
        code,
        "workgroupBarrier();
        for(var s={}u;s>0u;s/=2u){{
            if(lane<s){{let a=scratch[lane];let b=scratch[lane+s];scratch[lane]={combine};}}
            workgroupBarrier();
        }}",
        lanes / 2
    )
    .unwrap();
}
