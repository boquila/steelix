//! Normalize a row in one 32-lane subgroup. Keep each vector in a
//! register and match the reduction order of the portable WGPU kernels.
use super::{Kernel, Op, Source, sum};
use crate::gpu::{
    heads,
    runs::{self, Residual},
};
use std::fmt::Write;

const ROW: &str = "
    @compute @workgroup_size(32)
    fn main(@builtin(workgroup_id) group:vec3<u32>,
            @builtin(subgroup_invocation_id) lane:u32){
        let row=group.x;";

pub(super) fn program(kernel: &Kernel<'_>) -> Option<(Source, [u32; 2])> {
    let step = match kernel {
        Kernel::Standard(s) | Kernel::NormResidual(s, _) | Kernel::Rotated(s, _) => *s,
        _ => return None,
    };
    let width = match step.op {
        Op::LayerNorm { width, .. }
        | Op::RmsNorm { width, .. }
        | Op::RotaryEmbedding { width, .. } => width,
        _ => return None,
    };
    let rows = step.len.checked_div(width)?;
    if !step.len.is_multiple_of(width) || !(1..=65535).contains(&rows) {
        return None;
    }
    let text = match (&step.op, kernel) {
        (Op::LayerNorm { epsilon, .. }, Kernel::Standard(_))
            if width.is_multiple_of(128) && (128..=2048).contains(&width) =>
        {
            layer(width, *epsilon)
        }
        (Op::RmsNorm { epsilon, .. }, Kernel::Standard(_) | Kernel::NormResidual(_, _))
            if width.is_multiple_of(256) && (256..=2048).contains(&width) =>
        {
            let side = if let Kernel::NormResidual(_, side) = kernel {
                Some(*side)
            } else {
                None
            };
            rms(width, *epsilon, rows, side)
        }
        (
            Op::RotaryEmbedding {
                heads,
                width: 256,
                positions,
            },
            Kernel::Rotated(_, heads::Transform::Normalized { epsilon }),
        ) => rotary(*heads, *positions, *epsilon),
        _ => return None,
    };
    Some((
        Source {
            text,
            clear_workgroup: false,
            subgroups: true,
        },
        [rows as u32, 1],
    ))
}

// A vector spans four adjacent lanes of the 128-lane portable sum.
// Combine the lanes first, then the four remaining terms with gaps 2 and 1.
fn moment(code: &mut String, name: &str) {
    sum(code, name);
    write!(
        code,
        "let all_{name}=({name}.x+{name}.z)+({name}.y+{name}.w);"
    )
    .unwrap();
}

fn layer(width: usize, epsilon: f32) -> String {
    let cols = width / 4;
    let mut code = format!(
        "
        @group(0) @binding(0) var<storage, read> a:array<vec4<f32>>;
        @group(0) @binding(1) var<storage, read> scale:array<vec4<f32>>;
        @group(0) @binding(2) var<storage, read> bias:array<vec4<f32>>;
        @group(0) @binding(3) var<storage, read_write> dst:array<vec4<f32>>;
        {ROW}
        let base=row*{cols}u+lane;
        var mu=vec4<f32>(0.0);"
    );
    for off in (0..cols).step_by(32) {
        write!(code, "let x{off}=a[base+{off}u];mu+=x{off};").unwrap();
    }
    moment(&mut code, "mu");
    write!(code, "let center=all_mu/{width}.0;var sq=vec4<f32>(0.0);").unwrap();
    for off in (0..cols).step_by(32) {
        write!(
            code,
            "let d{off}=x{off}-vec4<f32>(center); sq+=d{off}*d{off};"
        )
        .unwrap();
    }
    moment(&mut code, "sq");
    write!(
        code,
        "let inv=inverseSqrt(all_sq/{width}.0+bitcast<f32>({}u));",
        epsilon.to_bits()
    )
    .unwrap();
    for off in (0..cols).step_by(32) {
        write!(
            code,
            "dst[base+{off}u]=d{off}*inv*scale[lane+{off}u]+bias[lane+{off}u];"
        )
        .unwrap();
    }
    code.push('}');
    code
}

// Preserve the two independent sums of the portable 64-lane kernel
// before adding across the subgroup. A residual may read compact rows.
fn rms(width: usize, epsilon: f32, rows: usize, side: Option<Residual>) -> String {
    let cols = width / 4;
    let (others, dst, origin) = if side.is_some() {
        (
            "@group(0) @binding(2) var<storage,read> skip:array<vec4<f32>>;
          @group(0) @binding(3) var<storage,read> runs:array<u32>;",
            4,
            format!("runs[{}u+row]", runs::inverse_offset(rows)),
        )
    } else {
        ("", 2, "row".to_owned())
    };
    let mut code = format!(
        "
        @group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
        @group(0) @binding(1) var<storage,read> scale:array<vec4<f32>>;
        {others}
        @group(0) @binding({dst}) var<storage,read_write> dst:array<vec4<f32>>;
        {ROW}
        let base={origin}*{cols}u+lane;
        let outbase=row*{cols}u+lane;
        var low=0.0; var high=0.0;"
    );
    for off in (0..cols).step_by(32) {
        let name = if off % 64 == 0 { "low" } else { "high" };
        write!(
            code,
            "let x{off}=a[base+{off}u];{name}+=dot(x{off},x{off});"
        )
        .unwrap();
    }
    code.push_str("var value=low+high;");
    sum(&mut code, "value");
    write!(
        code,
        "let inv=inverseSqrt(value/{width}.0+bitcast<f32>({}u));",
        epsilon.to_bits()
    )
    .unwrap();
    for off in (0..cols).step_by(32) {
        let out = format!("outbase+{off}u");
        let product = format!("fma(x{off}*inv,scale[lane+{off}u],vec4<f32>(-0.0))");
        let result = match side {
            Some(Residual::Left) => format!("skip[{out}]+{product}"),
            Some(Residual::Right) => format!("{product}+skip[{out}]"),
            None => format!("x{off}*inv*scale[lane+{off}u]"),
        };
        write!(code, "dst[{out}]={result};").unwrap();
    }
    code.push('}');
    code
}

fn rotary(heads: usize, positions: usize, epsilon: f32) -> String {
    let last = positions - 1;
    let mut code = format!(
        "
        @group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
        @group(0) @binding(1) var<storage,read> position:array<f32>;
        @group(0) @binding(2) var<storage,read> cosine:array<vec4<f32>>;
        @group(0) @binding(3) var<storage,read> sine:array<vec4<f32>>;
        @group(0) @binding(4) var<storage,read> scale:array<vec4<f32>>;
        @group(0) @binding(5) var<storage,read_write> dst:array<vec4<f32>>;
        {ROW}
        let base=row*64u+lane;
        let x=a[base];
        let y=a[base+32u];
        let pos=clamp(position[row/{heads}u],0.0,f32({last}u));
        let j=min(u32(pos),{last}u)*32u+lane;
        let c=cosine[j];let s=sine[j];
        var value=dot(x,x)+dot(y,y);"
    );
    sum(&mut code, "value");
    // Round each normalized value before multiplying by sine or cosine.
    write!(
        code,
        "
        let inv=inverseSqrt(value/256.0+bitcast<f32>({}u));
        let lo=fma(x*inv,scale[lane],vec4<f32>(-0.0));
        let hi=fma(y*inv,scale[lane+32u],vec4<f32>(-0.0));
        dst[base]=lo*c-hi*s;
        dst[base+32u]=hi*c+lo*s;
    }}",
        epsilon.to_bits()
    )
    .unwrap();
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Step;

    #[test]
    fn subgroup_norm_requires_complete_rows_and_valid_grids() {
        let epsilon = 1e-5;
        let check = |op: Op, rows: usize, width: usize, expected: bool| {
            let step = Step {
                op,
                src: vec![0, 1, 2],
                dst: 3,
                len: rows * width,
            };
            let kernel = Kernel::Standard(&step);
            let dispatch = program(&kernel);
            assert_eq!(dispatch.is_some(), expected);
            if let Some((source, grid)) = dispatch {
                assert_eq!(grid, [rows as u32, 1]);
                assert!(source.subgroups && !source.clear_workgroup);
                super::super::super::Replay::spirv(&source).unwrap();
            }
        };
        for width in [96, 128, 256, 384, 512, 2048, 2176] {
            check(
                Op::LayerNorm { width, epsilon },
                3,
                width,
                (128..=2048).contains(&width),
            );
            check(
                Op::RmsNorm { width, epsilon },
                7,
                width,
                (256..=2048).contains(&width) && width.is_multiple_of(256),
            );
        }
        for rows in [0, 65535, 65536] {
            check(
                Op::RmsNorm {
                    width: 256,
                    epsilon,
                },
                rows,
                256,
                rows == 65535,
            );
        }
    }

    #[test]
    fn fused_norm_bindings_and_partial_rows() {
        let epsilon = 1e-5;
        let mut step = Step {
            op: Op::RmsNorm {
                width: 256,
                epsilon,
            },
            src: vec![0, 1, 2],
            dst: 3,
            len: 257,
        };
        assert!(program(&Kernel::Standard(&step)).is_none());
        let check = |kernel: Kernel<'_>| {
            let (source, grid) = program(&kernel).unwrap();
            assert_eq!(grid, [9, 1]);
            super::super::super::Replay::spirv(&source).unwrap();
        };
        step.len = 9 * 256;
        for side in [Residual::Left, Residual::Right] {
            check(Kernel::NormResidual(&step, side));
        }
        step.op = Op::RotaryEmbedding {
            heads: 3,
            width: 256,
            positions: 32,
        };
        check(Kernel::Rotated(
            &step,
            heads::Transform::Normalized { epsilon },
        ));
    }

    #[test]
    #[ignore = "requires a Vulkan WGPU adapter"]
    fn normalization_matches_portable_rows_on_wgpu() -> crate::Result<()> {
        use crate::{
            backend::{Backend, ImportedPlan, Plan, Slot},
            gpu::Wgpu,
            value::Tensor,
        };
        for width in [512, 640] {
            let rows = 11;
            let len = rows * width;
            let slot = |size| Slot {
                size,
                initial: None,
            };
            let values = |n: usize, d: usize| {
                (0..n)
                    .map(|i| (i * d % 119) as f32 / 64. - 0.5)
                    .collect::<Vec<_>>()
            };
            let constant = |step| Slot {
                size: width,
                initial: Some(values(width, step)),
            };
            let p = Plan {
                slots: vec![slot(len), constant(3), constant(5), slot(len), slot(len)],
                input: 0,
                input_shape: vec![rows, width],
                outputs: vec![3, 4],
                output_shapes: vec![vec![rows, width]; 2],
                steps: vec![
                    Step {
                        op: Op::LayerNorm {
                            width,
                            epsilon: 1e-5,
                        },
                        src: vec![0, 1, 2],
                        dst: 3,
                        len,
                    },
                    Step {
                        op: Op::RmsNorm {
                            width,
                            epsilon: 1e-6,
                        },
                        src: vec![0, 1],
                        dst: 4,
                        len,
                    },
                ],
            };
            let mut portable = Wgpu.compile(&p)?;
            let mut imported = Wgpu.compile_imported(ImportedPlan(p))?;
            let buffer = || Tensor::from_array(([rows, width], vec![f32::NAN; len]));
            let mut expected = [buffer()?, buffer()?];
            let mut actual = [buffer()?, buffer()?];
            for mut x in [values(len, 29), values(len, 33)] {
                x[..width].fill(0.);
                x[width..2 * width].fill(-0.75);
                portable.run(&x, &mut expected)?;
                imported.run(&x, &mut actual)?;
                for (a, e) in actual.iter().zip(&expected) {
                    for (i, (a, e)) in a.as_slice().iter().zip(e.as_slice()).enumerate() {
                        assert!(
                            (a - e).abs() <= 2e-6 * (1. + e.abs()),
                            "element {i}: got {a}, expected {e}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
