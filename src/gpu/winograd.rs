//! F(2×2, 3×3) convolution. Four output pixels need sixteen products per
//! input channel. Transform private constant filters once at session load.
use super::{Command, Kernel, Plan};
use crate::backend::{Conv, Op, Slot};
use rayon::prelude::*;
use std::fmt::Write;

const TILES: usize = 16;
const OUTPUTS: usize = 32;
const INPUTS: usize = 16;
const STRIP: usize = INPUTS / 4;

fn transform([a, b, c]: [f32; 3]) -> [f32; 4] {
    [a, ((a + c) + b) * 0.5, ((a + c) - b) * 0.5, c]
}

// Transform one channel pair along rows and then columns. The preflight
// and the upload must see exactly the same order of FP32 operations.
fn coefficients(weights: &[f32], stride: usize, at: usize) -> [[f32; 4]; 4] {
    let rows: [[f32; 4]; 3] = std::array::from_fn(|r| {
        transform(std::array::from_fn(|s| weights[at + (r * 3 + s) * stride]))
    });
    std::array::from_fn(|x| transform([rows[0][x], rows[1][x], rows[2][x]]))
}

// Reuse a single transform buffer across filter uploads.
pub(super) fn expand_into(
    [k, n]: [usize; 2],
    weights: &[f32],
    dst: &mut Vec<f32>,
) -> crate::Result<()> {
    anyhow::ensure!(
        weights.len() == 9 * k * n,
        "invalid deferred convolution filter"
    );
    debug_assert!(admissible(k, weights));
    const PANEL: usize = 16 * INPUTS * OUTPUTS;
    dst.resize(16 * k * n, 0.);
    dst.par_chunks_exact_mut(PANEL)
        .enumerate()
        .for_each(|(panel, dst)| {
            let start = panel / (k / INPUTS) * OUTPUTS;
            let row = panel % (k / INPUTS) * INPUTS;
            for i in 0..INPUTS {
                for j in 0..OUTPUTS {
                    let at = (row + i) * n + start + j;
                    for (x, col) in coefficients(weights, k * n, at).into_iter().enumerate() {
                        for (y, v) in col.into_iter().enumerate() {
                            dst[((y * 4 + x) * INPUTS + i) * OUTPUTS + j] = v / 16_384.;
                        }
                    }
                }
            }
        });
    Ok(())
}

pub(super) fn eligible(c: Conv) -> bool {
    let [batch, h, w, k] = c.input;
    let n = c.output[3];
    let tiles = batch * h.div_ceil(2) * w.div_ceil(2);
    // Keep each expanded binding within 128 MiB. Direct convolution
    // also avoids padding tiny maps to a full group of 16 tiles.
    c.groups == 1
        && c.stride == [1, 1]
        && c.pad == [1, 1]
        && c.kernel == [3, 3]
        && c.input[..3] == c.output[..3]
        && h >= 2
        && w >= 2
        && k >= 32
        && k.is_multiple_of(INPUTS)
        && n >= OUTPUTS
        && n.is_multiple_of(OUTPUTS)
        && tiles >= TILES
        && tiles.div_ceil(TILES) <= 65_535
        && n / OUTPUTS <= 65_535
        && k * n <= 2 * 1024 * 1024
}

// An expanded filter cannot be converted back without rounding. Only
// discard its source when all feasible batch counts fit this dispatch.
pub(super) fn stable(mut c: Conv) -> bool {
    let [_, h, w, k] = c.input;
    c.input[0] = 1;
    c.output[0] = 1;
    if !eligible(c) {
        return false;
    }
    let max = crate::backend::MAX_ELEMENTS / (h * w * k.max(c.output[3]));
    c.input[0] = max;
    c.output[0] = max;
    eligible(c)
}

pub(super) fn may_expand(mut c: Conv) -> bool {
    let tiles = c.input[1].div_ceil(2) * c.input[2].div_ceil(2);
    c.input[0] = TILES.div_ceil(tiles.max(1));
    c.output[0] = c.input[0];
    eligible(c)
}

// Rule out overflow and underflow before selecting a shader. Keep only
// the nine original taps on the host until each filter is uploaded.
fn admissible(k: usize, weights: &[f32]) -> bool {
    // At most 2.25 times the largest coefficient, leaving headroom
    // below 1024/k. Ordinary values are multiples of 2^-103. Halving
    // twice and scaling by 2^-14 leaves residues of at least 2^-119.
    const MIN: u32 = (127 - 80) << 23;
    let max = (448. / k as f32).to_bits();
    if weights.iter().all(|v| {
        let w = v.abs().to_bits();
        w == 0 || (MIN..=max).contains(&w)
    }) {
        return true;
    }
    // A tiny center tap can be halved twice before scaling. Reject
    // subnormal results, even if a large input could amplify them later.
    if weights
        .iter()
        .any(|w| *w != 0. && w.abs() < 65_536. * f32::MIN_POSITIVE)
    {
        return false;
    }
    // For outliers check the transform without storing an expanded filter.
    // The input transform combines four quarter-scaled values and each
    // inverse combines up to nine dots. Limit them to 9/16 of FP32::MAX.
    let stride = weights.len() / 9;
    let limit = 1024. / k as f32;
    (0..stride).into_par_iter().all(|at| {
        coefficients(weights, stride, at)
            .into_iter()
            .flatten()
            .all(|v| v == 0. || (16_384. * f32::MIN_POSITIVE..=limit).contains(&v.abs()))
    })
}

#[cfg(test)]
pub(super) fn pack(p: &mut Plan, uses: &[usize]) -> Vec<usize> {
    let (selected, _) = prepare(p, uses);
    finish(p, &selected).unwrap();
    selected
}

// Keep raw slot lengths intact while deciding whether replay is possible.
pub(super) fn prepare(p: &Plan, uses: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut selected = Vec::new();
    let mut always_plain = Vec::new();
    for (i, s) in p.steps.iter().enumerate() {
        let Op::Conv(c) = s.op else { continue };
        let [_, id, bias] = s.src[..] else { continue };
        if uses[id] == 1
            && eligible(c)
            && !super::signed_zero_bias(&p.slots[bias])
            && let Some(data) = p.slots[id].initial.as_deref()
        {
            let (k, n) = (c.input[3], c.output[3]);
            if data.len() != 9 * k * n || p.slots[id].size != data.len() {
                continue;
            }
            if admissible(k, data) {
                selected.push(i);
            } else {
                // Changing the batch cannot make these coefficients safe
                // to transform. The ordinary filter is already reusable.
                always_plain.push(i);
            }
        }
    }
    (selected, always_plain)
}

pub(super) fn finish(p: &mut Plan, selected: &[usize]) -> crate::Result<()> {
    // Replay has not consumed any weights. Portable WGPU needs
    // all deferred filters materialized before it renumbers slots.
    for &i in selected {
        let s = &p.steps[i];
        let Op::Conv(c) = s.op else { unreachable!() };
        let slot = &mut p.slots[s.src[1]];
        let (k, n) = (c.input[3], c.output[3]);
        if slot.size == 9 * k * n {
            let packed = expand([k, n], slot.initial.as_deref().unwrap())?;
            *slot = Slot {
                size: packed.len(),
                initial: Some(packed),
            };
        }
    }
    Ok(())
}

// Only filters that passed admissible() reach upload.
pub(super) fn expand(shape: [usize; 2], weights: &[f32]) -> crate::Result<Vec<f32>> {
    let mut dst = Vec::new();
    expand_into(shape, weights, &mut dst)?;
    Ok(dst)
}

pub(super) fn bind(cmd: &mut Command<'_>) {
    let Kernel::Standard(s) = cmd.kernel else {
        unreachable!()
    };
    let Op::Conv(c) = s.op else { unreachable!() };
    cmd.kernel = Kernel::Winograd(c);
}

// The Z axis selects a transform coordinate. Each lane accumulates
// a strip of tiles for four output channels, then reuses the input
// staging area to invert them.
pub(super) fn shader(c: Conv) -> (String, [u32; 2]) {
    let [b, h, w, k] = c.input;
    let n = c.output[3];
    let input = k / 4;
    let cols = n / 4;
    let span = w.div_ceil(2);
    let height = h.div_ceil(2);
    let tiles = b * height * span;
    // Give small grids more independent workgroups. Their shorter
    // tiles also leave registers for loading filters ahead of the input.
    let groups = tiles.div_ceil(TILES) * (n / OUTPUTS);
    let tile = if groups < 128 { TILES / 2 } else { TILES };
    let registers = if groups < 64 { 4 } else { 8 };
    let strips = k / INPUTS;
    let tw = OUTPUTS / 4;
    let th = tile / registers;
    let lanes = tw * th * 16;
    let size = tile * STRIP;
    debug_assert!(lanes <= 256);
    let shared = 16 * size;
    // Horizontal input transform. Clamp the tail tile so every lane
    // participates in the shared-memory barriers.
    let mut code = format!(
        r#"
        @group(0) @binding(0) var<storage, read> a:array<vec4<f32>>;
        @group(0) @binding(1) var<storage, read> w:array<vec4<f32>>;
        @group(0) @binding(2) var<storage, read> bias:array<vec4<f32>>;
        @group(0) @binding(3) var<storage, read_write> dst:array<vec4<f32>>;
        var<workgroup> data:array<vec4<f32>,{shared}>;
        fn fetch(base:u32, x:u32, y:u32)->vec4<f32>{{
            if(x>={w}u || y>={h}u){{return vec4<f32>(0.0);}}
            return a[base+(y*{w}u+x)*{input}u]*0.25;
        }}
        @compute @workgroup_size({tw},{th},16) fn main(@builtin(workgroup_id) g:vec3<u32>,
            @builtin(local_invocation_index) t:u32,@builtin(local_invocation_id) l:vec3<u32>){{
            let start=g.y*{tile}u;
            let col=g.x*{tw}u+l.x;
            let y=l.z/4u;
            let src=(l.z%4u)*4u;
            let u=(src+vec4<u32>(0u,1u,2u,1u)[y])*{size}u+l.y*{STRIP}u;
            let v=(src+vec4<u32>(2u,2u,1u,3u)[y])*{size}u+l.y*{STRIP}u;
            let f=select(-1.0,1.0,y==1u);
    "#
    );
    for r in 0..registers {
        writeln!(code, "var z{r}=vec4<f32>(0.0);").unwrap();
    }
    let load_weights = |code: &mut String, q: usize| {
        for j in 0..4 {
            writeln!(code, "let b{q}_{j}=w[weight+{}u];", (q * 4 + j) * tw).unwrap();
        }
    };
    writeln!(
        code,
        "for(var p=0u;p<{strips}u;p++){{
            let weight=((g.x*{strips}u+p)*16u+l.z)*{INPUTS}u*{tw}u+l.x;"
    )
    .unwrap();
    if tile < TILES {
        for q in 0..STRIP {
            load_weights(&mut code, q);
        }
    }
    // Complete tiles need neither clamped reads nor guarded stores.
    let mut patch = format!("start+(load/{STRIP}u)%{tile}u");
    let mut guard = String::new();
    if !tiles.is_multiple_of(tile) {
        patch = format!("min({patch},{tiles}u-1u)");
        guard = format!(" && token<{tiles}u");
    }
    writeln!(
        code,
        r#"
            for(var load=t;load<{}u;load+={lanes}u){{
                let patchId={patch};
                let x=(patchId%{span}u)*2u-1u;
                let iy=(patchId/{span}u%{}u)*2u+load/{size}u-1u;
                let base=patchId/{}u*{}u+p*{STRIP}u+load%{STRIP}u;
                let a0=fetch(base,x,iy);
                let a1=fetch(base,x+1u,iy);
                let a2=fetch(base,x+2u,iy);
                let a3=fetch(base,x+3u,iy);
                data[load]=a0-a2;
                data[load+{}u]=a1+a2;
                data[load+{}u]=a2-a1;
                data[load+{}u]=a1-a3;
            }}
            workgroupBarrier();"#,
        4 * size,
        height,
        height * span,
        h * w * input,
        4 * size,
        8 * size,
        12 * size
    )
    .unwrap();
    // Fuse the vertical transform into the channel reduction.
    for q in 0..STRIP {
        if tile == TILES {
            load_weights(&mut code, q);
        }
        for r in 0..registers {
            let at = r * th * STRIP + q;
            writeln!(code, "let x{q}_{r}=data[u+{at}u]+f*data[v+{at}u];").unwrap();
            for j in 0..4 {
                writeln!(code, "z{r}=fma(vec4<f32>(x{q}_{r}[{j}]),b{q}_{j},z{r});").unwrap();
            }
        }
    }
    code.push_str("workgroupBarrier();}\n");
    // Reassemble each 2×2 output tile in two waves.
    let rows = (shared / (16 * tw)).min(tile);
    debug_assert_eq!(tile % rows, 0);
    let local = format!("(row%{th}u)*{tw}u+l.x+(row/{th}u)*{lanes}u");
    for group in 0..tile / rows {
        code.push_str("{\n");
        for j in 0..rows / th {
            writeln!(code, "data[t+{}u]=z{};", j * lanes, group * (rows / th) + j).unwrap();
        }
        writeln!(
            code,
            "workgroupBarrier();
            let row=t/{tw}u;
            let token=start+row+{}u;
            if(row<{rows}u{guard}){{",
            group * rows,
        )
        .unwrap();
        for r in 0..4 {
            for q in 0..4 {
                writeln!(
                    code,
                    "let c{r}_{q}=data[{local}+{}u];",
                    (r * 4 + q) * tw * th
                )
                .unwrap();
            }
            writeln!(
                code,
                "let v{r}_0=c{r}_0+(c{r}_1+c{r}_2);let v{r}_1=(c{r}_1-c{r}_2)-c{r}_3;"
            )
            .unwrap();
        }
        if h.is_multiple_of(2) && w.is_multiple_of(2) {
            writeln!(
                code,
                "let base=(token/{span}u*{}u+token%{span}u*2u)*{cols}u+col;",
                w * 2
            )
            .unwrap();
        } else {
            writeln!(
                code,
                "let r=token/{span}u;let y0=r%{height}u*2u;let x0=token%{span}u*2u;
            let base=((r/{height}u*{h}u+y0)*{w}u+x0)*{cols}u+col;"
            )
            .unwrap();
        }
        for x in 0..2 {
            writeln!(
                code,
                "var o0{x}=fma(v0_{x}+(v1_{x}+v2_{x}),vec4<f32>(65536.0),bias[col]);
            var o1{x}=fma((v1_{x}-v2_{x})-v3_{x},vec4<f32>(65536.0),bias[col]);"
            )
            .unwrap();
            for r in 0..2 {
                let v = format!("o{r}{x}");
                super::shader::activate(&mut code, &v, "vec4<f32>", c.activation);
                if (r == 1 && h % 2 == 1) || (x == 1 && w % 2 == 1) {
                    writeln!(
                        code,
                        "if(y0+{r}u<{h}u && x0+{x}u<{w}u){{dst[base+{}u]={v};}}",
                        (r * w + x) * cols
                    )
                    .unwrap();
                } else {
                    writeln!(code, "dst[base+{}u]={v};", (r * w + x) * cols).unwrap();
                }
            }
        }
        code.push_str("}workgroupBarrier();}\n");
    }
    code.push('}');
    (code, [(n / OUTPUTS) as u32, tiles.div_ceil(tile) as u32])
}
