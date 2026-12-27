//! Four queries share a key tile. The same 16 KiB of workgroup memory
//! holds softmax reductions, probabilities and partial value products.
use super::attention32::reduce;
use std::fmt::Write;

pub(super) fn shader(heads: usize, t: usize, width: usize) -> (String, [u32; 2]) {
    const LANES: usize = 128;
    let pitch = t * width;
    let len = heads * pitch;
    let tiles = t.div_ceil(4);
    let groups = heads * tiles;
    let gx = groups.min(65535);
    let stripes = t.div_ceil(LANES);
    let mut code = format!(
        "
        @group(0) @binding(0) var<storage,read> x:array<f32>;
        @group(0) @binding(1) var<storage,read_write> dst:array<f32>;
        var<workgroup> scratch:array<vec4<f32>,{t}>;
        @compute @workgroup_size({LANES})
        fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
            let tile=g.x+g.y*{gx}u;
            if(tile>={groups}u){{return;}}
            let base=(tile/{tiles}u)*{pitch}u;
            let first=(tile%{tiles}u)*4u;
            let scale=vec4<f32>(x[{len}u*3u]);"
    );
    // A clamped column can duplicate the maximum but never enters the sum.
    for i in 0..stripes {
        write!(
            code,
            "let c{i}=lane+{}u;
            let k{i}=base+{len}u+min(c{i},{t}u-1u);
            var z{i}=vec4<f32>(0.0);",
            i * LANES
        )
        .unwrap();
    }
    write!(
        code,
        "for(var d=0u;d<{width}u;d++){{
        let q=vec4<f32>(
            x[base+first*{width}u+d],
            x[base+min(first+1u,{t}u-1u)*{width}u+d],
            x[base+min(first+2u,{t}u-1u)*{width}u+d],
            x[base+min(first+3u,{t}u-1u)*{width}u+d]);"
    )
    .unwrap();
    for i in 0..stripes {
        write!(code, "z{i}=fma(q,vec4<f32>(x[k{i}+d*{t}u]),z{i});").unwrap();
    }
    code.push_str("}z0*=scale;var peak=z0;");
    for i in 1..stripes {
        write!(code, "z{i}*=scale;peak=max(peak,z{i});").unwrap();
    }
    code.push_str("scratch[lane]=peak;");
    reduce(&mut code, LANES, "max(a,b)");
    code.push_str("let center=scratch[0];workgroupBarrier();var total=vec4<f32>(0.0);");
    for i in 0..stripes {
        write!(code, "z{i}=exp(z{i}-center);if(c{i}<{t}u){{total+=z{i};}}").unwrap();
    }
    code.push_str("scratch[lane]=total;");
    reduce(&mut code, LANES, "a+b");
    code.push_str("total=scratch[0];workgroupBarrier();");
    for i in 0..stripes {
        write!(code, "if(c{i}<{t}u){{scratch[c{i}]=z{i}/total;}}").unwrap();
    }
    // Each strip of lanes processes a disjoint subset of the value rows.
    // Adjacent lanes read adjacent channels of the same row.
    let strips = LANES / width;
    write!(
        code,
        "workgroupBarrier();
        let col=lane%{width}u;
        var part=vec4<f32>(0.0);
        for(var j=lane/{width}u;j<{t}u;j+={strips}u){{
            part=fma(scratch[j],vec4<f32>(x[base+2u*{len}u+j*{width}u+col]),part);
        }}
        workgroupBarrier();scratch[lane]=part;workgroupBarrier();
        if(lane<{width}u){{
            var y=scratch[lane];
            for(var i=1u;i<{strips}u;i++){{y+=scratch[lane+i*{width}u];}}
            for(var i=0u;i<4u;i++){{
                if(first+i<{t}u){{dst[base+(first+i)*{width}u+lane]=y[i];}}
            }}
        }}
    }}"
    )
    .unwrap();
    (code, [gx as u32, groups.div_ceil(gx) as u32])
}

#[test]
fn packed_attention_shaders_validate() {
    use wgpu::naga::{front::wgsl, valid};
    for (heads, t, width) in [(1, 256, 16), (3, 431, 23), (28, 1024, 18), (300, 1024, 32)] {
        let (source, grid) = shader(heads, t, width);
        let tiles = heads * t.div_ceil(4);
        let gx = tiles.min(65535);
        assert_eq!(grid, [gx as u32, tiles.div_ceil(gx) as u32]);
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}
