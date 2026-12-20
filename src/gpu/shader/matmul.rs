use super::{Activation, Conv};
use std::fmt::Write;

// Each workgroup produces a 32 x 64 tile (64 x 64 for maximum reduction).
// Stage 16 columns of A and
// 16 rows of B in shared memory, prefetching the next pair into registers.
// Clamp the last partial tile within its own matrix so every invocation
// reaches both barriers, then skip stores for rows outside that matrix.
pub(super) fn tiled(
    m: usize,
    k: usize,
    n: usize,
    len: usize,
    conv: Option<Conv>,
    maximum: bool,
) -> Option<(String, [u32; 2])> {
    if m < 64 || k < 128 || !k.is_multiple_of(16) || (n < 64 || !n.is_multiple_of(4)) {
        return None;
    }
    let cols = n / 4;
    let depth = k / 4;
    let height = if maximum { 16 } else { 8 };
    let tile = height * 4;
    let lanes = height * 16;
    let blocks = m.div_ceil(tile);
    let gx = n.div_ceil(64);
    let gy = blocks * (len / m / n);
    // Fall back to the flat dispatch for very long or very wide matrices.
    if gx > 65535 || gy > 65535 {
        return None;
    }
    let (bias_decl, destination, init) = if conv.is_some() {
        (
            "@group(0) @binding(2) var<storage,read> bias:array<vec4<f32>>;",
            3,
            "bias[j]",
        )
    } else {
        ("", 2, "vec4<f32>(0.0)")
    };
    let read = if let Some(c) = conv
        && (c.kernel != [1, 1]
            || c.stride != [1, 1]
            || c.pad != [0, 0]
            || c.input[1..3] != c.output[1..3])
    {
        let [_, h, w, ic] = c.input;
        let [_, oh, ow, _] = c.output;
        let channels = ic / 4;
        let kw = c.kernel[1];
        let [sy, sx] = c.stride;
        let [py, px] = c.pad;
        format!(
            "let tap=col/{channels}u;
            let y=(row/{ow}u%{oh}u)*{sy}u+tap/{kw}u-{py}u;
            let x=row%{ow}u*{sx}u+tap%{kw}u-{px}u;
            if(y>={h}u||x>={w}u){{return vec4<f32>(0.0);}}
            let pos=(row/{oh}u/{ow}u*{h}u+y)*{w}u+x;
            return a[pos*{channels}u+col%{channels}u];"
        )
    } else {
        format!("return a[row*{depth}u+col];")
    };
    let (column, tail) = if n.is_multiple_of(64) {
        ("let j=g.x*16u+l.x;".to_owned(), "")
    } else {
        (
            format!("let col=g.x*16u+l.x;let j=min(col,{cols}u-1u);"),
            "if(col!=j){return;}",
        )
    };
    let swizzle = n >= 4096 && gy > 1;
    let order = if swizzle { "id.yxz" } else { "id" };
    let (second_load, second_store, prefetch) = if maximum {
        (String::new(), "", String::new())
    } else {
        (
            format!("var cv=b[wbase+8u*{cols}u];"),
            "right[t+128u]=cv;",
            format!("cv=b[wbase+(4u*pn+8u)*{cols}u];"),
        )
    };
    let mut code = format!("
            @group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
            @group(0) @binding(1) var<storage,read> b:array<vec4<f32>>;
            {bias_decl}
            @group(0) @binding({destination}) var<storage,read_write> dst:array<vec4<f32>>;
            fn load(row:u32,col:u32)->vec4<f32>{{{read}}}
            var<workgroup> left: array<vec4<f32>,{lanes}>;
            var<workgroup> right: array<vec4<f32>,256>;
            @compute @workgroup_size(16,{height}) fn main(@builtin(local_invocation_id) l:vec3<u32>, @builtin(workgroup_id) id:vec3<u32>){{
                let g={order};
                let batch=g.y/{blocks}u;
                let start=g.y%{blocks}u*{tile}u;
                {column}
                let t=l.y*16u+l.x;
                let row=batch*{m}u+min(start+t/4u,{m}u-1u);
                var z0={init}; var z1=z0; var z2=z0; var z3=z0;
                let wbase=(batch*{k}u+l.y)*{cols}u+j;
                var av=load(row,t%4u);
                var bv=b[wbase];
                {second_load}
                for(var p=0u;p<{depth}u;p+=4u){{
                    left[t]=av;
                    right[t]=bv;
                    {second_store}
                    let pn=min(p+4u,{depth}u-4u);
                    av=load(row,t%4u+pn);
                    bv=b[wbase+4u*pn*{cols}u];
                    {prefetch}
                    workgroupBarrier();");
    // Unroll the 16 products in input order. Each lane accumulates
    // four adjacent columns in four rows spaced eight rows apart.
    for i in 0..4 {
        for r in 0..4 {
            write!(code, "let x{i}_{r}=left[l.y*4u+{}u];", r * tile + i).unwrap();
        }
        for q in 0..4 {
            write!(code, "let w{i}_{q}=right[l.x+{}u];", (i * 4 + q) * 16).unwrap();
            for r in 0..4 {
                write!(code, "z{r}=fma(vec4<f32>(x{i}_{r}[{q}]),w{i}_{q},z{r});").unwrap();
            }
        }
    }
    code.push_str("workgroupBarrier();}");
    if maximum {
        // Reuse left after the last barrier to reduce 64 scores per
        // column. All lanes finish the reduction before discarding tails.
        code.push_str(
            "left[t]=max(max(z0,z1),max(z2,z3));workgroupBarrier();
        for(var stride=128u;stride>=16u;stride/=2u){
            if(t<stride){left[t]=max(left[t],left[t+stride]);}
            workgroupBarrier();
        }",
        );
        code.push_str(tail);
        write!(code, "if(t<16u){{dst[g.y*{cols}u+j]=left[t];}}").unwrap();
    } else {
        code.push_str(tail);
        for r in 0..4 {
            if conv.is_some_and(|c| matches!(c.activation, Activation::Silu)) {
                write!(code, "z{r}=z{r}/(1.0+exp(-z{r}));").unwrap();
            }
            write!(
                code,
                "let r{r}=start+l.y+{}u;if(r{r}<{m}u){{dst[(batch*{m}u+r{r})*{cols}u+j]=z{r};}}",
                r * 8
            )
            .unwrap();
        }
    }
    code.push('}');
    let grid = [gx as u32, gy as u32];
    Some((code, if swizzle { [grid[1], grid[0]] } else { grid }))
}

#[cfg(test)]
mod tests {
    use super::tiled;

    #[test]
    fn oversized_tiles_fall_back_to_flat_dispatch() {
        for groups in [65_535, 65_536] {
            let m = groups * 32;
            let n = groups * 64;
            let limit = groups == 65_535;
            assert_eq!(tiled(m, 128, 64, m * 64, None, false).is_some(), limit);
            assert_eq!(tiled(128, 128, n, 128 * n, None, false).is_some(), limit);
            // Multiple independent matrices also contribute to grid height.
            assert!(tiled(m, 128, 64, 2 * m * 64, None, false).is_none());
        }
    }
}
