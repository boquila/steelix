//! Fuse per-head transforms and avoid permutations around attention.
use crate::backend::{
    Op, Plan, Step, attention,
    rotary::{self, Layout},
};
use std::fmt::Write;

// Interleaved values and results advance by one token across this many
// heads. A stride of one gives the ordinary head-major layout. A combined
// projection stores Q, K, V in that order for each sample of each token.
#[derive(Clone, Copy)]
pub(super) enum AttentionLayout {
    Interleaved(usize),
    Qkv(usize),
}

#[derive(Clone, Copy)]
pub(super) enum Transform {
    Permuted(Layout),
    Attention(AttentionLayout),
    SplitKeys {
        groups: usize,
        heads: usize,
        tokens: usize,
    },
    Normalized {
        epsilon: f32,
    },
}

pub(super) fn fuse(p: &mut Plan) -> Vec<(usize, Transform)> {
    if !p.steps.iter().any(|s| {
        matches!(
            s.op,
            Op::Rotary { width: 64, .. }
                | Op::RotaryEmbedding { width: 256, .. }
                | Op::Attention64 { queries: 8.., .. }
        )
    }) {
        return Vec::new();
    }
    let uses = p.uses();
    let producer = p.producers();
    #[derive(Clone, Copy)]
    enum Action {
        Keep,
        Skip,
        Transform(Transform),
    }
    let mut actions = vec![Action::Keep; p.steps.len()];
    // Match the longest chain first, including any final scale.
    for i in (0..p.steps.len()).rev() {
        if !matches!(actions[i], Action::Keep) {
            continue;
        }
        if let Some(layout) = attention::split(p, i, &uses)
            && actions[i - 9..=i + 1]
                .iter()
                .all(|a| matches!(a, Action::Keep))
        {
            let attention::Split {
                groups,
                heads,
                tokens,
                input,
                q_scale,
                k_scale,
            } = layout;
            actions[i - 9..i - 1].fill(Action::Skip);
            let final_dst = p.steps[i + 1].dst;
            // Only K needs its own transposed buffer. Bind the original
            // projection twice for vector Q loads and scalar V loads.
            let keys = p.steps[i - 1].dst;
            p.steps[i - 1].src = vec![input, k_scale];
            p.steps[i].src = vec![input, keys, input, q_scale];
            p.steps[i].dst = final_dst;
            actions[i - 1] = Action::Transform(Transform::SplitKeys {
                groups,
                heads,
                tokens,
            });
            actions[i] = Action::Transform(Transform::Attention(AttentionLayout::Qkv(heads)));
            actions[i + 1] = Action::Skip;
        } else if let Some((j, heads)) = attention::interleaved(p, i, &uses, &producer)
            && matches!(actions[j], Action::Keep)
            && matches!(actions[i + 1], Action::Keep)
        {
            p.steps[i].src[2] = p.steps[j].src[0];
            actions[j] = Action::Skip;
            p.steps[i].dst = p.steps[i + 1].dst;
            actions[i] =
                Action::Transform(Transform::Attention(AttentionLayout::Interleaved(heads)));
            actions[i + 1] = Action::Skip;
        } else if let Some((step, layout, chain)) = rotary::pattern(p, i, &uses, &producer)
            && chain.iter().all(|&j| matches!(actions[j], Action::Keep))
        {
            p.steps[i] = step;
            actions[i] = Action::Transform(Transform::Permuted(layout));
            for j in chain {
                actions[j] = Action::Skip;
            }
        } else if let Op::RotaryEmbedding { width: 256, .. } = p.steps[i].op
            && let Some(&id) = p.steps[i].src.first()
            && uses[id] == 1
            && let Some(j) = producer[id]
            && j < i
            && let Op::RmsNorm {
                width: 256,
                epsilon,
            } = p.steps[j].op
            && p.steps[j].len == p.steps[i].len
            && matches!(actions[j], Action::Keep)
        {
            // Preserve the position operand for the row proof. Computing
            // the RMS independently per head also preserves equal rows.
            let (x, scale) = (p.steps[j].src[0], p.steps[j].src[1]);
            p.steps[i].src[0] = x;
            p.steps[i].src.push(scale);
            actions[i] = Action::Transform(Transform::Normalized { epsilon });
            actions[j] = Action::Skip;
        }
    }
    // Several chains can be interleaved. Assign indices only once all
    // removed producers are known, retaining metadata for fused steps only.
    let mut transforms = Vec::new();
    let mut index = 0;
    let mut actions = actions.into_iter();
    p.steps.retain(|_| {
        match actions.next().unwrap() {
            Action::Skip => return false,
            Action::Transform(layout) => transforms.push((index, layout)),
            Action::Keep => {}
        }
        index += 1;
        true
    });
    transforms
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
        }}"
    );
    if let Some(scale) = scale {
        write!(
            code,
            "let factor=vec4<f32>(bitcast<f32>({}u));lo*=factor;hi*=factor;",
            scale.to_bits()
        )
        .unwrap();
    }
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

// Preserve the 64-lane RMS reduction tree. Rotate only after all the
// normalized values have rounded to FP32 and are visible to both halves.
pub(super) fn normalize(step: &Step, epsilon: f32) -> (String, [u32; 2]) {
    let Op::RotaryEmbedding {
        heads,
        width: 256,
        positions,
    } = step.op
    else {
        unreachable!("only whole 256-channel heads fuse normalization")
    };
    let rows = step.len / 256;
    let gx = rows.min(65535);
    let last = positions - 1;
    let code = format!(
        "
    @group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
    @group(0) @binding(1) var<storage,read> position:array<f32>;
    @group(0) @binding(2) var<storage,read> cosine:array<vec4<f32>>;
    @group(0) @binding(3) var<storage,read> sine:array<vec4<f32>>;
    @group(0) @binding(4) var<storage,read> scale:array<vec4<f32>>;
    @group(0) @binding(5) var<storage,read_write> dst:array<vec4<f32>>;
    var<workgroup> scratch:array<f32,64>;
    var<workgroup> normalized:array<vec4<f32>,64>;
    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let row=g.x+g.y*{gx}u;
        if(row>={rows}u){{return;}}
        let base=row*64u;
        let x=a[base+lane];
        let pos=clamp(position[row/{heads}u],0.0,f32({last}u));
        let j=min(u32(pos),{last}u)*32u+lane%32u;
        let c=cosine[j];let s=sine[j];let weight=scale[lane];
        scratch[lane]=dot(x,x);
        workgroupBarrier();
        for(var d=32u;d>0u;d/=2u){{
            if(lane<d){{scratch[lane]+=scratch[lane+d];}}
            workgroupBarrier();
        }}
        let inv=inverseSqrt(scratch[0]/256.0+bitcast<f32>({}u));
        normalized[lane]=x*inv*weight;
        workgroupBarrier();
        if(lane<32u){{
            let lo=normalized[lane];let hi=normalized[lane+32u];
            dst[base+lane]=lo*c-hi*s;
            dst[base+lane+32u]=hi*c+lo*s;
        }}
    }}",
        epsilon.to_bits()
    );
    (code, [gx as u32, rows.div_ceil(gx) as u32])
}

// Transpose and scale only the K panel. Pad each row of the staging
// tile by one word so column reads hit separate memory banks.
pub(super) fn split_keys(groups: usize, heads: usize, t: usize) -> (String, [u32; 2]) {
    let tiles = t.div_ceil(32);
    let count = groups * 2 * tiles;
    let gx = count.min(65535);
    let code = format!(
        "
        @group(0) @binding(0) var<storage,read> a:array<f32>;
        @group(0) @binding(1) var<storage,read> scalek:array<f32>;
        @group(0) @binding(2) var<storage,read_write> dst:array<f32>;
        var<workgroup> keys:array<f32,1056>;
        @compute @workgroup_size(32,8)
        fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_id) id:vec3<u32>){{
            let ix=g.x+g.y*{gx}u;
            if(ix>={count}u){{return;}}
            let head=ix/{tiles}u/2u;
            let col=ix/{tiles}u%2u*32u;
            let row=ix%{tiles}u*32u;
            let first=head/{heads}u*3u*{heads}u+head%{heads}u;
            for(var i=id.y;i<32u;i+=8u){{
                let pos=min(row+i,{t}u-1u);
                let base=((pos*{groups}u*3u+first)*64u+col+id.x);
                keys[i*33u+id.x]=a[base+{stride}u]*scalek[0];
            }}
            workgroupBarrier();
            if(row+id.x<{t}u){{
                for(var i=id.y;i<32u;i+=8u){{
                    dst[(head*64u+col+i)*{t}u+row+id.x]=keys[id.x*33u+i];
                }}
            }}
        }}",
        stride = heads * 64
    );
    (code, [gx as u32, count.div_ceil(gx) as u32])
}
