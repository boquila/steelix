//! Specialized attention and normalization for Vulkan replay.
//! Only the Vulkan replay path can guarantee full groups of 32 lanes.
use super::super::{
    Kernel,
    heads::{AttentionLayout, Transform},
    shader::Source,
};
use crate::backend::Op;
use ash::vk;
use std::fmt::Write;

mod norm;

pub(super) fn supported(device: &wgpu::hal::vulkan::Device) -> bool {
    let instance = device.shared_instance();
    if instance.instance_api_version() < vk::API_VERSION_1_3 {
        return false;
    }
    let raw = instance.raw_instance();
    let physical = device.raw_physical_device();
    // SAFETY: this physical device belongs to the live WGPU instance.
    let props = unsafe { raw.get_physical_device_properties(physical) };
    if props.api_version < vk::API_VERSION_1_3 {
        return false;
    }
    let mut group = vk::PhysicalDeviceSubgroupProperties::default();
    let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut caps = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut group)
        .push_next(&mut sizes);
    // SAFETY: both property structures are core in Vulkan 1.3. All pointers
    // remain valid until the query completes.
    unsafe { raw.get_physical_device_properties2(physical, &mut caps) };
    use vk::SubgroupFeatureFlags as F;
    sizes.min_subgroup_size == 32
        && sizes.max_subgroup_size == 32
        && group
            .supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && group
            .supported_operations
            .contains(F::BASIC | F::ARITHMETIC | F::SHUFFLE)
}

pub(super) fn program(kernel: &Kernel<'_>) -> Option<(Source, [u32; 2])> {
    let attention = match kernel {
        Kernel::Standard(s) if matches!(s.op, Op::Attention64 { .. }) => {
            Some((*s, AttentionLayout::Interleaved(1)))
        }
        Kernel::Head(s, Transform::Attention(layout)) => Some((*s, *layout)),
        _ => None,
    };
    if let Some((s, layout)) = attention {
        let (text, grid) = super::super::attention::shader(s, layout, true);
        return Some((
            Source {
                text,
                clear_workgroup: false,
                subgroups: true,
            },
            grid,
        ));
    }
    if let Some(program) = norm::program(kernel) {
        return Some(program);
    }
    let (Kernel::Standard(step) | Kernel::Compact(step)) = kernel else {
        return None;
    };
    let Op::MultiHeadAttention {
        batch,
        tokens: tokens @ 64..=128,
        heads,
        kv_heads,
        width: 256,
        scale,
    } = step.op
    else {
        return None;
    };
    let groups = heads * tokens.div_ceil(8);
    if groups > 65535 || batch > 65535 {
        return None;
    }
    let compact = matches!(kernel, Kernel::Compact(_));
    let (map, start, dst) = if compact {
        (
            "@group(0) @binding(4) var<storage, read> runs:array<u32>;
             var<workgroup> span:vec2<u32>;
             fn row(i:u32)->u32 {return runs[i+1u];}",
            format!(
                "let p={}u+seq;
                if(id==0u){{span=vec2<u32>(runs[p]+first,runs[p+1u]);}}
                let group=workgroupUniformLoad(&span);
                if(group.x>=group.y){{return;}}",
                super::super::runs::sequence_offset(batch * tokens)
            ),
            5,
        )
    } else {
        (
            "fn row(i:u32)->u32 {return i;}",
            format!("let group=vec2<u32>(seq*{tokens}u+first,(seq+1u)*{tokens}u);"),
            4,
        )
    };
    // Two vectors per invocation initialize all eight queries. The last
    // group can duplicate a valid query, but never stores its extra rows.
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage, read> query:array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> key:array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read> value:array<vec4<f32>>;
    @group(0) @binding(3) var<storage, read> bias:array<f32>;
    {map}
    @group(0) @binding({dst}) var<storage, read_write> dst:array<vec4<f32>>;
    var<workgroup> queries:array<vec4<f32>,512>;
    var<workgroup> scores:array<f32,1024>;
    @compute @workgroup_size(256)
    fn main(@builtin(workgroup_id) g:vec3<u32>,
            @builtin(subgroup_id) wave:u32,
            @builtin(subgroup_invocation_id) lane:u32){{
        let id=wave*32u+lane;
        let head=g.x%{heads}u;
        let first=g.x/{heads}u*8u;
        let seq=g.y;
        {start}
        let factor=bitcast<f32>({}u);
        let stride={}u;
        let kv=seq*{tokens}u*stride+head/{}u*64u;
        for(var d=id;d<512u;d+=256u){{
            let r=row(min(group.x+d/64u,group.y-1u));
            queries[d]=query[(r*{heads}u+head)*64u+d%64u];
        }}
        workgroupBarrier();",
        scale.to_bits(),
        kv_heads * 64,
        heads / kv_heads
    );
    scores(&mut code, tokens);
    normalize(&mut code, heads, tokens);
    values(&mut code, heads, tokens, compact);
    Some((
        Source {
            text: code,
            clear_workgroup: false,
            subgroups: true,
        },
        [groups as u32, batch as u32],
    ))
}

fn scores(code: &mut String, tokens: usize) {
    // Each group of eight lanes handles two keys at a time. Preserve
    // wide_scores' eight independent FMA chains and its reduction tree.
    code.push_str("for(var tile=0u;tile<128u;tile+=64u){");
    for h in 0..2 {
        write!(
            code,
            "let token{h}=tile+id/8u+{}u;
            let key{h}=kv+min(token{h},{}u)*stride+lane%8u;",
            h * 32,
            tokens - 1
        )
        .unwrap();
        for q in 0..8 {
            write!(code, "var z{h}_{q}=vec4<f32>(0.0);").unwrap();
        }
    }
    for i in 0..8 {
        for h in 0..2 {
            write!(code, "let k{i}_{h}=key[key{h}+{}u];", i * 8).unwrap();
        }
        for q in 0..8 {
            write!(code, "let q{i}_{q}=queries[lane%8u+{}u];", q * 64 + i * 8).unwrap();
            for h in 0..2 {
                write!(code, "z{h}_{q}=fma(q{i}_{q},k{i}_{h},z{h}_{q});").unwrap();
            }
        }
    }
    for h in 0..2 {
        for q in 0..8 {
            write!(
                code,
                "{{var x=dot(z{h}_{q},vec4<f32>(1.0));
                x+=subgroupShuffleXor(x,4u);
                x+=subgroupShuffleXor(x,2u);
                x+=subgroupShuffleXor(x,1u);
                if(lane%8u==0u){{scores[token{h}+{}u]=x;}}}}",
                q * 128
            )
            .unwrap();
        }
    }
    code.push_str("}workgroupBarrier();");
}

fn sum(code: &mut String, var: &str) {
    for shift in [16, 8, 4, 2, 1] {
        write!(code, "{var}+=subgroupShuffleXor({var},{shift}u);").unwrap();
    }
}

fn normalize(code: &mut String, heads: usize, tokens: usize) {
    // One subgroup owns each query. Its lanes replace their own scores
    // with normalized weights before sharing those weights with other lanes.
    write!(
        code,
        "let t=row(min(group.x+wave,group.y-1u))%{tokens}u;
        let off=((seq*{heads}u+head)*{tokens}u+t)*{tokens}u;
        let at=wave*128u+lane;
        let low=bitcast<f32>(0xff7fffffu);"
    )
    .unwrap();
    for i in 0..4 {
        let d = i * 32;
        write!(
            code,
            "let j{i}=lane+{d}u;
            let s{i}=select(low,scores[at+{d}u]*factor+bias[off+min(j{i},{}u)],j{i}<{tokens}u);",
            tokens - 1
        )
        .unwrap();
    }
    code.push_str("let peak=max(low,subgroupMax(max(max(s0,s1),max(s2,s3))));");
    for i in 0..4 {
        write!(code, "let e{i}=select(0.0,exp(s{i}-peak),j{i}<{tokens}u);").unwrap();
    }
    code.push_str("var sum=(e0+e2)+(e1+e3);");
    sum(code, "sum");
    code.push_str("let denom=select(1.0,sum,sum>0.0);");
    for i in 0..4 {
        write!(code, "scores[at+{}u]=e{i}/denom;", i * 32).unwrap();
    }
    code.push_str("workgroupBarrier();");
}

fn values(code: &mut String, heads: usize, tokens: usize, compact: bool) {
    code.push_str(
        "let col=id%64u;
        let lo=id/64u;
        let hi=lo+4u;
        var a=vec4<f32>(0.0);
        var b=vec4<f32>(0.0);",
    );
    write!(code, "for(var j=0u;j<{}u;j+=8u){{", tokens / 8 * 8).unwrap();
    for i in 0..8 {
        write!(
            code,
            "let v{i}=value[kv+(j+{i}u)*stride+col];
            a=fma(vec4<f32>(scores[lo*128u+j+{i}u]),v{i},a);
            b=fma(vec4<f32>(scores[hi*128u+j+{i}u]),v{i},b);"
        )
        .unwrap();
    }
    code.push('}');
    if !tokens.is_multiple_of(8) {
        write!(
            code,
            "for(var j={}u;j<{tokens}u;j++){{
            let v=value[kv+j*stride+col];
            a=fma(vec4<f32>(scores[lo*128u+j]),v,a);
            b=fma(vec4<f32>(scores[hi*128u+j]),v,b);
        }}",
            tokens / 8 * 8
        )
        .unwrap();
    }
    for (r, acc) in [("lo", "a"), ("hi", "b")] {
        write!(code, "{{let idx=group.x+{r};if(idx<group.y){{").unwrap();
        if compact {
            code.push_str("let end=row(idx+1u);for(var i=row(idx);i<end;i++){");
        } else {
            code.push_str("{let i=idx;");
        }
        write!(code, "dst[(i*{heads}u+head)*64u+col]={acc};").unwrap();
        code.push_str("}}}");
    }
    code.push('}');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Step;

    #[test]
    fn rectangular_subgroup_attention_handles_partial_tiles() {
        for (heads, queries, tokens, expected) in [
            (3, 1, 128, [3, 1]),
            (3, 11, 157, [6, 1]),
            (6, 147, 147, [114, 1]),
            (3, 319, 320, [120, 1]),
            // Only the first tile on the second dispatch row is live.
            (2048, 249, 128, [65535, 2]),
        ] {
            let step = Step {
                op: Op::Attention64 {
                    tokens,
                    queries,
                    scale: 0.125,
                },
                src: vec![0, 1, 2],
                dst: 3,
                len: heads * queries * 64,
            };
            let mut kernels = vec![
                Kernel::Standard(&step),
                Kernel::Head(
                    &step,
                    Transform::Attention(AttentionLayout::Interleaved(heads)),
                ),
            ];
            if queries == tokens {
                // Two samples of three heads share the packed projection.
                kernels.push(Kernel::Head(
                    &step,
                    Transform::Attention(AttentionLayout::Qkv(heads / 2)),
                ));
            }
            for kernel in kernels {
                let (source, grid) = program(&kernel).unwrap();
                assert_eq!(grid, expected);
                assert!(source.subgroups && !source.clear_workgroup);
                let spv = super::super::Replay::spirv(&source).unwrap();
                assert_eq!(spv[1], 0x00010600);
            }
        }
    }

    #[test]
    fn subgroup_attention_restricts_dispatch_and_validates_spirv() {
        for (tokens, width, heads, batch) in [
            (64, 256, 3, 2),
            (77, 256, 6, 5),
            (128, 256, 2, 4),
            (63, 256, 2, 1),
            (129, 256, 4, 1),
            (80, 192, 1, 1),
            (64, 256, 8192, 1),
            (64, 256, 1, 65536),
        ] {
            let step = Step {
                op: Op::MultiHeadAttention {
                    batch,
                    tokens,
                    width,
                    heads,
                    kv_heads: 1,
                    scale: 0.0625,
                },
                src: vec![0, 1, 2, 3],
                dst: 4,
                len: batch * tokens * heads * width,
            };
            for kernel in [Kernel::Standard(&step), Kernel::Compact(&step)] {
                let Some((source, grid)) = program(&kernel) else {
                    assert!(
                        width != 256
                            || !(64..=128).contains(&tokens)
                            || heads >= 8192
                            || batch >= 65536
                    );
                    continue;
                };
                assert_eq!(width, 256);
                assert!((64..=128).contains(&tokens));
                assert_eq!(grid, [(tokens.div_ceil(8) * heads) as u32, batch as u32]);
                assert!(grid.iter().all(|&x| x <= 65535));
                assert!(!source.clear_workgroup);
                let spv = super::super::Replay::spirv(&source).unwrap();
                assert_eq!(spv[1], 0x00010600);
            }
        }
    }
}
