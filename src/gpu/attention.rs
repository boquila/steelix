//! One workgroup evaluates a tile of queries without materializing either
//! square matrix. K arrives transposed, so adjacent lanes read adjacent keys.
use crate::backend::{Binary, Op, Plan, Step};
use std::fmt::Write;

const PACKS: usize = 2; // Each vec4 holds four independent query rows.
const ROWS: usize = PACKS * 4;

pub(crate) fn fuse(plan: &mut Plan) {
    if !plan.steps.iter().any(|s| {
        matches!(
            s.op,
            Op::Softmax {
                axis: 128..=320,
                inner: 1
            }
        )
    }) {
        return;
    }
    let producer = plan.producers();
    let uses = plan.uses();
    let mut skip = vec![false; plan.steps.len()];
    for i in 0..plan.steps.len() {
        let out = &plan.steps[i];
        let Op::MatMul { m: t, k, n: 64 } = out.op else {
            continue;
        };
        if !(128..=320).contains(&t) || k != t {
            continue;
        }
        let heads = out.len / (64 * t);
        let source = |step: usize| {
            let id = plan.steps[step].src[0];
            let j = producer[id]?;
            (j < step && uses[id] == 1 && plan.steps[j].len == heads * t * t).then_some(j)
        };
        let Some(norm) = source(i) else { continue };
        if !matches!(plan.steps[norm].op, Op::Softmax { axis, inner: 1 } if axis == t) {
            continue;
        }
        let Some(scores) = source(norm) else { continue };
        let score = &plan.steps[scores];
        // Keep pre-scaled queries/keys as-is. Fold only a *post*-dot
        // scalar, without moving the multiplication into the dot product.
        let (dots, scale) = if let Op::Binary {
            kind: Binary::Mul,
            shape,
            a,
            b,
        } = &score.op
        {
            let Some([factor]) = plan.slots[score.src[1]].initial.as_deref() else {
                continue;
            };
            if !factor.is_finite()
                || b.iter().any(|&v| v != 0)
                || shape
                    .iter()
                    .zip(a)
                    .any(|(&n, &stride)| n > 1 && stride == 0)
            {
                continue;
            }
            let Some(dots) = source(scores) else { continue };
            (dots, *factor)
        } else {
            (scores, 1.)
        };
        let qk = &plan.steps[dots];
        if !matches!(qk.op, Op::MatMul { m, k: 64, n } if m == t && n == t) {
            continue;
        }
        let src = vec![qk.src[0], qk.src[1], out.src[1]];
        if src.iter().any(|&id| plan.slots[id].size != out.len) {
            continue;
        }
        plan.steps[i] = Step {
            op: Op::Attention64 { tokens: t, scale },
            src,
            dst: out.dst,
            len: out.len,
        };
        for j in [norm, scores, dots] {
            skip[j] = true;
        }
    }
    let mut skip = skip.into_iter();
    plan.steps.retain(|_| !skip.next().unwrap());
}

// The supported range spans 2..=5 keys per lane. At most 12 KiB of
// workgroup memory: 8 rows of 320 probabilities plus 8 x 64 partials.
pub(super) fn shader(t: usize, scale: f32, len: usize) -> (String, [u32; 2]) {
    let columns = t.div_ceil(64);
    let blocks = t.div_ceil(ROWS);
    let groups = len / 64 / t * blocks;
    let gx = groups.min(65535);
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage, read> query: array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> key: array<f32>;
    @group(0) @binding(2) var<storage, read> value: array<f32>;
    @group(0) @binding(3) var<storage, read_write> dst: array<f32>;
    var<workgroup> partial: array<vec4<f32>, {}>;
    var<workgroup> weights: array<vec4<f32>, {}>;
    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let tile = g.x+g.y*{gx}u;
        if(tile>={groups}u){{return;}}
        let base=tile/{blocks}u*{t}u;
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
        write!(code, "let q{r}=query[(base+min(row+{r}u,{t}u-1u))*16u+p];").unwrap();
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
    reduce(&mut code, true);
    for r in 0..PACKS {
        write!(code, "let center{r}=partial[{}u];", r * 64).unwrap();
    }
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
    reduce(&mut code, false);
    for r in 0..PACKS {
        for c in 0..columns {
            write!(
                code,
                "if(lane+{}u<{t}u){{weights[{}u+lane]=e{r}_{c}/partial[{}u];}}",
                64 * c,
                t * r + 64 * c,
                64 * r
            )
            .unwrap();
        }
        write!(code, "var v{r}=vec4<f32>(0.0);").unwrap();
    }
    code.push_str("workgroupBarrier();");
    // All queries in the tile use the same value at a given key and channel.
    let bound = t / 8 * 8;
    write!(code, "for(var j=0u;j<{bound}u;j+=8u){{").unwrap();
    for i in 0..8 {
        write!(code, "let a{i}=vec4<f32>(value[(base+j+{i}u)*64u+lane]);").unwrap();
        for r in 0..PACKS {
            write!(code, "v{r}=fma(weights[{}u+j],a{i},v{r});", r * t + i).unwrap();
        }
    }
    code.push('}');
    for i in bound..t {
        write!(code, "let a{i}=vec4<f32>(value[(base+{i}u)*64u+lane]);").unwrap();
        for r in 0..PACKS {
            write!(code, "v{r}=fma(weights[{}u],a{i},v{r});", r * t + i).unwrap();
        }
    }
    for r in 0..ROWS {
        write!(
            code,
            "if(row+{r}u<{t}u){{dst[(base+row+{r}u)*64u+lane]=v{}[{}];}}",
            r / 4,
            r % 4
        )
        .unwrap();
    }
    code.push('}');
    (code, [gx as u32, groups.div_ceil(gx) as u32])
}

fn reduce(code: &mut String, maximum: bool) {
    let combine = if maximum { "max(a,b)" } else { "a+b" };
    code.push_str("workgroupBarrier();for(var s=32u;s>0u;s/=2u){if(lane<s){");
    for r in 0..PACKS {
        write!(
            code,
            "{{let i={}u+lane;let a=partial[i];let b=partial[i+s];partial[i]={combine};}}",
            r * 64
        )
        .unwrap();
    }
    code.push_str("}workgroupBarrier();}");
}
