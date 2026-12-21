//! One workgroup evaluates a tile of queries without materializing either
//! score matrix. K arrives transposed, so adjacent lanes read adjacent keys.

use super::heads::AttentionLayout;
use crate::backend::{Op, Step};
use std::fmt::Write;

const PACKS: usize = 2; // Each vec4 holds four independent query rows.
const ROWS: usize = PACKS * 4;

// The supported range spans 2..=5 keys per lane. At most 12 KiB of
// workgroup memory: 8 rows of 320 probabilities plus 8 x 64 partials.
pub(super) fn shader(s: &Step, layout: AttentionLayout, subgroups: bool) -> (String, [u32; 2]) {
    let Op::Attention64 {
        tokens: t,
        queries,
        scale,
    } = s.op
    else {
        unreachable!()
    };
    let len = s.len;
    // Resolve all strides at load time. The combined projection uses
    // [token, batch, 3, head, 64]. Results omit the third dimension.
    let (heads, pitch, value_pitch, param, out, address) = match layout {
        AttentionLayout::Qkv(heads) => {
            let pitch = len / queries;
            (
                heads,
                pitch,
                pitch * 3,
                "@group(0) @binding(3) var<storage,read> qscale:array<f32>;",
                4,
                format!(
                    "let start=h/{heads}u*3u*{heads}u+col;
            let vb=(start+2u*{heads}u)*64u+lane;
            let outbase=h*64u+lane;"
                ),
            )
        }
        AttentionLayout::Interleaved(heads) => (
            heads,
            heads * 64,
            heads * 64,
            "",
            3,
            format!(
                "let first=h-col;
            let qb=h*{queries}u;
            let vb=(first*{t}u+col)*64u+lane;
            let outbase=(first*{queries}u+col)*64u+lane;"
            ),
        ),
    };
    let (lane, index) = if subgroups {
        (
            "@builtin(subgroup_invocation_id) local:u32,@builtin(subgroup_id) wave:u32",
            "let lane=wave*32u+local;",
        )
    } else {
        ("@builtin(local_invocation_index) lane:u32", "")
    };
    let columns = t.div_ceil(64);
    let blocks = queries.div_ceil(ROWS);
    let groups = len / 64 / queries * blocks;
    let gx = groups.min(65535);
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage, read> query: array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> key: array<f32>;
    @group(0) @binding(2) var<storage, read> value: array<f32>;
    {param}
    @group(0) @binding({out}) var<storage, read_write> dst: array<f32>;
    var<workgroup> partial: array<vec4<f32>, {}>;
    var<workgroup> weights: array<vec4<f32>, {}>;
    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) g:vec3<u32>, {lane}){{
        {index}
        let tile = g.x+g.y*{gx}u;
        if(tile>={groups}u){{return;}}
        let h=tile/{blocks}u;
        let base=h*{t}u;
        let col=h%{heads}u;
        {address}
        let row=tile%{blocks}u*{ROWS}u;
        let factor=vec4<f32>(bitcast<f32>({}u));",
        PACKS * 64,
        PACKS * t,
        scale.to_bits()
    );
    for c in 0..columns {
        // Duplicate a valid score for the maximum and mask it before summation.
        write!(code, "let col{c}=min(lane+{}u,{t}u-1u);", c * 64).unwrap();
        for r in 0..PACKS {
            write!(code, "var z{r}_{c}=vec4<f32>(0.0);").unwrap();
        }
    }
    code.push_str("for(var p=0u;p<16u;p++){");
    for r in 0..ROWS {
        if matches!(layout, AttentionLayout::Qkv(_)) {
            write!(
                code,
                "let q{r}=query[(start+min(row+{r}u,{queries}u-1u)*{}u)*16u+p]*qscale[0];",
                value_pitch / 64
            )
            .unwrap();
        } else {
            write!(
                code,
                "let q{r}=query[(qb+min(row+{r}u,{queries}u-1u))*16u+p];"
            )
            .unwrap();
        }
    }
    for j in 0..4 {
        for r in 0..PACKS {
            let i = 4 * r;
            write!(
                code,
                "let x{r}_{j}=vec4<f32>(q{i}[{j}],q{}[{j}],q{}[{j}],q{}[{j}]);",
                i + 1,
                i + 2,
                i + 3
            )
            .unwrap();
        }
        for c in 0..columns {
            write!(
                code,
                "let k{j}_{c}=vec4<f32>(key[base*64u+(p*4u+{j}u)*{t}u+col{c}]);"
            )
            .unwrap();
            for r in 0..PACKS {
                write!(code, "z{r}_{c}=fma(x{r}_{j},k{j}_{c},z{r}_{c});").unwrap();
            }
        }
    }
    code.push('}');
    for r in 0..PACKS {
        write!(code, "var best{r}=z{r}_0*factor;").unwrap();
        for c in 1..columns {
            write!(code, "best{r}=max(best{r},z{r}_{c}*factor);").unwrap();
        }
        write!(code, "partial[{}u+lane]=best{r};", r * 64).unwrap();
    }
    reduce(&mut code, true, subgroups);
    code.push_str("workgroupBarrier();");
    for r in 0..PACKS {
        // The unfused softmax first accumulates every 128th value. Sum
        // even and odd columns separately to retain its exact reduction tree.
        write!(code, "var ev{r}=vec4<f32>(0.0);var od{r}=vec4<f32>(0.0);").unwrap();
        for c in 0..columns {
            let acc = if c % 2 == 0 { "ev" } else { "od" };
            write!(code, "let e{r}_{c}=exp(z{r}_{c}*factor-center{r});").unwrap();
            write!(code, "if(lane+{}u<{t}u){{{acc}{r}+=e{r}_{c};}}", 64 * c).unwrap();
        }
        write!(code, "partial[{}u+lane]=ev{r}+od{r};", r * 64).unwrap();
    }
    reduce(&mut code, false, subgroups);
    for r in 0..PACKS {
        for c in 0..columns {
            write!(
                code,
                "if(lane+{}u<{t}u){{weights[{}u+lane]=e{r}_{c}/sum{r};}}",
                64 * c,
                t * r + 64 * c
            )
            .unwrap();
        }
        write!(code, "var v{r}=vec4<f32>(0.0);").unwrap();
    }
    code.push_str("workgroupBarrier();");
    // All queries in the tile use the same value at a given key and channel.
    let unroll = if subgroups { 32 } else { 8 };
    let bound = t / unroll * unroll;
    write!(code, "for(var j=0u;j<{bound}u;j+={unroll}u){{").unwrap();
    for i in 0..unroll {
        write!(
            code,
            "let a{i}=vec4<f32>(value[vb+(j+{i}u)*{value_pitch}u]);"
        )
        .unwrap();
        for r in 0..PACKS {
            write!(code, "v{r}=fma(weights[{}u+j],a{i},v{r});", r * t + i).unwrap();
        }
    }
    code.push('}');
    for i in bound..t {
        write!(code, "let a{i}=vec4<f32>(value[vb+{i}u*{value_pitch}u]);").unwrap();
        for r in 0..PACKS {
            write!(code, "v{r}=fma(weights[{}u],a{i},v{r});", r * t + i).unwrap();
        }
    }
    for r in 0..ROWS {
        write!(
            code,
            "if(row+{r}u<{queries}u){{dst[outbase+(row+{r}u)*{pitch}u]=v{}[{}];}}",
            r / 4,
            r % 4
        )
        .unwrap();
    }
    code.push('}');
    (code, [gx as u32, groups.div_ceil(gx) as u32])
}

fn reduce(code: &mut String, maximum: bool, subgroups: bool) {
    if !subgroups {
        code.push_str(&super::shader::reduction::fold(
            64, PACKS, "partial", maximum,
        ));
        let name = if maximum { "center" } else { "sum" };
        for r in 0..PACKS {
            write!(code, "let {name}{r}=partial[{}u];", r * 64).unwrap();
        }
        return;
    }
    // Vulkan replay guarantees two full subgroups. Exchange the first
    // pair through shared memory, then complete each identical tree
    // locally. XOR keeps the sum in the same order as the portable fold.
    code.push_str("workgroupBarrier();");
    for r in 0..PACKS {
        let start = 64 * r;
        if maximum {
            write!(
                code,
                "let center{r}=subgroupMax(max(best{r},partial[{start}u+(lane^32u)]));"
            )
            .unwrap();
        } else {
            write!(code, "var sum{r}=ev{r}+od{r}+partial[{start}u+(lane^32u)];").unwrap();
            for shift in [16, 8, 4, 2, 1] {
                write!(code, "sum{r}+=subgroupShuffleXor(sum{r},{shift}u);").unwrap();
            }
        }
    }
}
