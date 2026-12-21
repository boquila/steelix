use crate::backend::{MAX_ELEMENTS, Op, Step, attention::contiguous};

// Collapse adjacent axes on each side of a swap. For example, an NHWC
// to NCHW permutation transposes a matrix of H*W rows and C columns.
fn matrices(step: &Step) -> Option<[usize; 3]> {
    let Op::Permute { shape, strides } = &step.op else {
        return None;
    };
    let product = |dims: &[usize]| dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if shape.len() != strides.len()
        || !(65_536..=MAX_ELEMENTS).contains(&step.len)
        || product(shape)? != step.len
    {
        return None;
    }
    let rows = *strides.last()?;
    let end = strides.iter().rposition(|&s| s == 1)? + 1;
    let cols = product(&shape[end..])?;
    if rows < 16 || cols < 16 {
        return None;
    }
    let mut start = end;
    let mut width = 1;
    while start > 0 && width < rows {
        start -= 1;
        width *= shape[start];
    }
    if width != rows
        || !contiguous(&shape[start..end], &strides[start..end], 1)
        || !contiguous(&shape[end..], &strides[end..], rows)
        || !contiguous(&shape[..start], &strides[..start], rows * cols)
    {
        return None;
    }
    Some([step.len / rows / cols, rows, cols])
}

pub(super) fn tiled(step: &Step) -> Option<(String, [u32; 2])> {
    let [batch, rows, cols] = matrices(step)?;
    let height = rows.div_ceil(32);
    let tiles = height * cols.div_ceil(32);
    let groups = batch * tiles;
    let gy = groups.div_ceil(65_535);
    let gx = groups.div_ceil(gy);
    // Pad the tile by one word per row so lanes reading a column
    // use distinct memory banks. Each lane initializes four words
    // even on the last partial tile, before any lane reads the result.
    let code = format!(
        "
        @group(0) @binding(0) var<storage,read> a:array<u32>;
        @group(0) @binding(1) var<storage,read_write> dst:array<u32>;
        var<workgroup> tile:array<u32,1056>;
        @compute @workgroup_size(32,8)
        fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_id) id:vec3<u32>){{
            let ix=g.x+g.y*{gx}u;
            if(ix>={groups}u){{return;}}
            let base=ix/{tiles}u*{rows}u*{cols}u;
            let r=ix%{height}u*32u;
            let c=ix%{tiles}u/{height}u*32u;
            for(var i=id.y;i<32u;i+=8u){{
                let col=min(c+i,{cols}u-1u);
                let row=min(r+id.x,{rows}u-1u);
                tile[i*33u+id.x]=a[base+col*{rows}u+row];
            }}
            workgroupBarrier();
            for(var i=id.y;i<32u;i+=8u){{
                if(r+i<{rows}u && c+id.x<{cols}u){{
                    dst[base+(r+i)*{cols}u+c+id.x]=tile[id.x*33u+i];
                }}
            }}
        }}"
    );
    Some((code, [gx as u32, gy as u32]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        backend::{Backend, ImportedPlan, Plan, Slot},
        gpu::Wgpu,
        value::Tensor,
    };

    fn permute(shape: &[usize], strides: &[usize]) -> Step {
        Step {
            op: Op::Permute {
                shape: shape.to_vec(),
                strides: strides.to_vec(),
            },
            len: shape.iter().product(),
            src: vec![0],
            dst: 1,
        }
    }

    #[test]
    fn transpose_requires_two_contiguous_axes() {
        let layout = |strides: &[usize]| matrices(&permute(&[2, 21, 25, 67], strides));
        assert_eq!(layout(&[35175, 25, 1, 525]), Some([2, 525, 67]));
        assert_eq!(layout(&[0, 25, 1, 525]), None);
        assert_eq!(layout(&[35175, 25, 1, 524]), None);
        assert_eq!(layout(&[35175, 1, 21, 525]), None);
        assert_eq!(layout(&[35175, 25, 1]), None);
        let big = permute(&[64, 1024, 1024], &[1024 * 1024, 1, 1024]);
        assert_eq!(tiled(&big).unwrap().1, [32_768, 2]);
    }

    #[test]
    #[ignore = "requires a WGPU adapter"]
    fn partial_transpose_tiles_preserve_every_bit_on_wgpu() -> crate::Result<()> {
        const ROWS: usize = 67;
        const COLS: usize = 21 * 25;
        const LEN: usize = 2 * ROWS * COLS;
        let shape = [2, ROWS, 21, 25];
        let step = permute(&shape, &[COLS * ROWS, 1, 25 * ROWS, ROWS]);
        assert_eq!(matrices(&step), Some([2, ROWS, COLS]));
        let plan = Plan {
            slots: vec![
                Slot {
                    size: LEN,
                    initial: None
                };
                2
            ],
            input: 0,
            input_shape: vec![2, 21, 25, ROWS],
            steps: vec![step],
            outputs: vec![1],
            output_shapes: vec![shape.to_vec()],
        };
        for mut exec in [
            Wgpu.compile(&plan)?,
            Wgpu.compile_imported(ImportedPlan(plan))?,
        ] {
            let mut out = [Tensor::from_array((shape, vec![f32::NAN; LEN]))?];
            for seed in [11, 23] {
                let input: Vec<_> = (0..LEN)
                    .map(|i| {
                        if i % 17 == 0 {
                            -0.
                        } else {
                            (i * seed % 997) as f32 - 524.
                        }
                    })
                    .collect();
                exec.run(&input, &mut out)?;
                for (i, piece) in out[0].as_slice().as_chunks::<COLS>().0.iter().enumerate() {
                    for (c, v) in piece.iter().enumerate() {
                        let x = input[(i / ROWS * COLS + c) * ROWS + i % ROWS];
                        assert_eq!(v.to_bits(), x.to_bits());
                    }
                }
            }
        }
        Ok(())
    }
}
