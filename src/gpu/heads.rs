//! Write scaled queries or transposed keys from token-major projections.
use crate::backend::{
    Op, Plan, Step,
    rotary::{self, Layout},
};
use std::fmt::Write;

pub(super) fn fuse(p: &mut Plan) -> Vec<(usize, Layout)> {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Rotary { width: 64, .. }))
    {
        return Vec::new();
    }
    let uses = p.uses();
    let producer = p.producers();
    #[derive(Clone, Copy)]
    enum Action {
        Keep,
        Skip,
        Rotate(Layout),
    }
    let mut actions = vec![Action::Keep; p.steps.len()];
    for i in 0..p.steps.len() {
        if let Some((step, layout, chain)) = rotary::pattern(p, i, &uses, &producer)
            // A previous replacement still has Op::Rotary until lowering.
            // Never match through it and silently drop its scale or transpose.
            && chain.iter().all(|&j| matches!(actions[j], Action::Keep))
        {
            p.steps[i] = step;
            actions[i] = Action::Rotate(layout);
            for j in chain {
                actions[j] = Action::Skip;
            }
        }
    }
    // Several chains can be interleaved. Assign indices only once all
    // removed producers are known, retaining metadata for fused steps only.
    let mut rotated = Vec::new();
    let mut index = 0;
    let mut actions = actions.into_iter();
    p.steps.retain(|_| {
        match actions.next().unwrap() {
            Action::Skip => return false,
            Action::Rotate(layout) => rotated.push((index, layout)),
            Action::Keep => {}
        }
        index += 1;
        true
    });
    rotated
}

pub(super) fn shader(
    step: &Step,
    Layout {
        heads,
        transpose,
        scale,
    }: Layout,
) -> (String, [u32; 2]) {
    let Op::Rotary {
        width: 64,
        prefix,
        period,
    } = step.op
    else {
        unreachable!("only 64-channel rotary steps have a head layout")
    };
    let len = step.len;
    let tokens = (prefix + period) / 64;
    let prefix = prefix / 64;
    let blocks = tokens.div_ceil(16);
    let groups = len / 64 / tokens * blocks;
    let gx = groups.min(65535);
    // Each group rotates 16 tokens, eight pairs of vec4s per token.
    // Keys transpose through a padded 16 x 16 tile (4352 bytes).
    let (ty, tile) = if transpose {
        ("f32", "var<workgroup> tile: array<vec4<f32>,272>;")
    } else {
        ("vec4<f32>", "")
    };
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage,read> x:array<vec4<f32>>;
    @group(0) @binding(1) var<storage,read> cosine:array<vec4<f32>>;
    @group(0) @binding(2) var<storage,read> sine:array<vec4<f32>>;
    @group(0) @binding(3) var<storage,read_write> dst:array<{ty}>;
    {tile}
    @compute @workgroup_size(128)
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let group=g.x+g.y*{gx}u;
        if(group>={groups}u){{return;}}
        let h=group/{blocks}u;
        let start=group%{blocks}u*16u;
        let row=lane/8u;
        let col=lane%8u;
        let t=min(start+row,{tokens}u-1u);
        let idx=((h/{heads}u*{tokens}u+t)*{heads}u+h%{heads}u)*16u+col;
        let a=x[idx];let b=x[idx+8u];
        var lo=a;var hi=b;
        if(t>={prefix}u){{
            let j=(t-{prefix}u)*16u+col;
            lo=a*cosine[j]+(-b)*sine[j];
            hi=b*cosine[j+8u]+a*sine[j+8u];
        }}
        let factor=vec4<f32>(bitcast<f32>({}u));
        lo*=factor;hi*=factor;",
        scale.to_bits()
    );
    if transpose {
        // All lanes supply a tile entry before any tail lane exits.
        write!(
            code,
            "
            tile[row*17u+col]=lo;tile[row*17u+col+8u]=hi;
            workgroupBarrier();
            let token=start+lane%16u;
            if(token>={tokens}u){{return;}}
            let channel=lane/16u;
            let src=lane%16u*17u+channel/4u;
            let base=(h*64u+channel)*{tokens}u+token;"
        )
        .unwrap();
        for i in 0..8 {
            write!(
                code,
                "dst[base+{}u]=tile[src+{}u][channel%4u];",
                8 * i * tokens,
                i * 2
            )
            .unwrap();
        }
    } else {
        write!(
            code,
            "if(start+row<{tokens}u){{
            let p=(h*{tokens}u+t)*16u+col;
            dst[p]=lo;dst[p+8u]=hi;
        }}"
        )
        .unwrap();
    }
    code.push('}');
    (code, [gx as u32, groups.div_ceil(gx) as u32])
}
