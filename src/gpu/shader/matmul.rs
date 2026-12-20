use std::fmt::Write;

// Each workgroup produces a 32 x 64 tile. Stage 16 columns of A and
// 16 rows of B in shared memory, prefetching the next pair into registers.
// Clamp the last partial tile within its own matrix so every invocation
// reaches both barriers, then skip stores for rows outside that matrix.
pub(super) fn tiled(m: usize, k: usize, n: usize, len: usize) -> Option<(String, [u32; 2])> {
    if m < 128 || k < 128 || !k.is_multiple_of(16) || !n.is_multiple_of(64) {
        return None;
    }
    let cols = n / 4;
    let depth = k / 4;
    let blocks = m.div_ceil(32);
    let gx = n / 64;
    let gy = blocks * (len / m / n);
    // Fall back to the flat dispatch for very long or very wide matrices.
    if gx > 65535 || gy > 65535 {
        return None;
    }
    let mut code = format!("
            @group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
            @group(0) @binding(1) var<storage,read> b:array<vec4<f32>>;
            @group(0) @binding(2) var<storage,read_write> dst:array<vec4<f32>>;
            var<workgroup> left: array<vec4<f32>,128>;
            var<workgroup> right: array<vec4<f32>,256>;
            @compute @workgroup_size(16,8) fn main(@builtin(local_invocation_id) l:vec3<u32>, @builtin(workgroup_id) g:vec3<u32>){{
                let batch=g.y/{blocks}u;
                let start=g.y%{blocks}u*32u;
                let j=g.x*16u+l.x;
                let t=l.y*16u+l.x;
                let off=(batch*{m}u+min(start+t/4u,{m}u-1u))*{depth}u+t%4u;
                var z0=vec4<f32>(0.0); var z1=z0; var z2=z0; var z3=z0;
                let wbase=(batch*{k}u+l.y)*{cols}u+j;
                var av=a[off];
                var bv=b[wbase];
                var cv=b[wbase+8u*{cols}u];
                for(var p=0u;p<{depth}u;p+=4u){{
                    left[t]=av;
                    right[t]=bv;
                    right[t+128u]=cv;
                    let pn=min(p+4u,{depth}u-4u);
                    av=a[off+pn];
                    bv=b[wbase+4u*pn*{cols}u];
                    cv=b[wbase+(4u*pn+8u)*{cols}u];
                    workgroupBarrier();");
    // Unroll the 16 products in input order. Each lane accumulates
    // four adjacent columns in four rows spaced eight rows apart.
    for i in 0..4 {
        for r in 0..4 {
            write!(code, "let x{i}_{r}=left[l.y*4u+{}u];", r * 32 + i).unwrap();
        }
        for q in 0..4 {
            write!(code, "let w{i}_{q}=right[l.x+{}u];", (i * 4 + q) * 16).unwrap();
            for r in 0..4 {
                write!(code, "z{r}=fma(vec4<f32>(x{i}_{r}[{q}]),w{i}_{q},z{r});").unwrap();
            }
        }
    }
    code.push_str("workgroupBarrier();}");
    for r in 0..4 {
        write!(
            code,
            "let r{r}=start+l.y+{}u;if(r{r}<{m}u){{dst[(batch*{m}u+r{r})*{cols}u+j]=z{r};}}",
            r * 8
        )
        .unwrap();
    }
    code.push('}');
    Some((code, [gx as u32, gy as u32]))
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
            assert_eq!(tiled(m, 128, 64, m * 64).is_some(), limit);
            assert_eq!(tiled(128, 128, n, 128 * n).is_some(), limit);
            // Multiple independent matrices also contribute to grid height.
            assert!(tiled(m, 128, 64, 2 * m * 64).is_none());
        }
    }
}
