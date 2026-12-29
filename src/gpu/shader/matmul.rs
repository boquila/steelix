use super::{Conv, LARGE_TILE_BYTES, Target, activate};
use crate::gpu::join::Layout;
use crate::gpu::projection::{self, Store, dense};
use std::fmt::Write;

pub(super) fn pair(fp16: bool) -> &'static str {
    if fp16 {
        // Bit expansion keeps half subnormals even on downlevel adapters
        // that do not support unpack2x16float.
        "let bits=vec2<u32>(word,word>>16u);
        let sign=(bits<<vec2<u32>(16u))&vec2<u32>(0x80000000u);
        let mag=bits&vec2<u32>(0x7fffu);
        let bias=select(vec2<u32>(0x38000000u),vec2<u32>(0x70000000u),mag>=vec2<u32>(0x7c00u));
        let normal=(mag<<vec2<u32>(13u))+bias;
        let subnormal=bitcast<vec2<u32>>(vec2<f32>(mag)*(1.0/16777216.0));
        let pair=bitcast<vec2<f32>>(sign|select(normal,subnormal,mag<vec2<u32>(1024u)));"
    } else {
        "let pair=bitcast<vec2<f32>>(vec2<u32>(word<<16u,word&0xffff0000u));"
    }
}

// Each pair holds two columns 16 positions apart. Reduce eight strips
// along K, preserving the original FP32 values and accumulation type.
pub(super) fn half_panels(k: usize, n: usize, len: usize, fp16: bool) -> (String, [u32; 2]) {
    let panels = n.div_ceil(32);
    let groups = len / n * panels;
    let gx = groups.min(65535);
    let pair = pair(fp16);
    let code = format!(
        "
        @group(0) @binding(0) var<storage,read> x:array<f32>;
        @group(0) @binding(1) var<storage,read> w:array<u32>;
        @group(0) @binding(2) var<storage,read_write> dst:array<f32>;
        var<workgroup> partial:array<vec2<f32>,128>;
        @compute @workgroup_size(128)
        fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){{
            let i=g.x+g.y*{gx}u;
            if i>={groups}u {{ return; }}
            let row=i/{panels}u;let base=(i%{panels}u)*{k}u;
            var sum=vec2<f32>(0.);
            for(var j=lane/16u;j<{k}u;j+=8u){{
                let word=w[(base+j)*16u+lane%16u];
                {pair}
                sum=fma(vec2<f32>(x[row*{k}u+j]),pair,sum);
            }}
            partial[lane]=sum;
            for(var span=64u;span>=16u;span/=2u){{
                workgroupBarrier();
                if lane<span {{partial[lane]+=partial[lane+span];}}
            }}
            if lane<16u {{
                let col=i%{panels}u*32u+lane;
                if col<{n}u {{dst[row*{n}u+col]=partial[lane].x;}}
                if col+16u<{n}u {{dst[row*{n}u+col+16u]=partial[lane].y;}}
            }}
        }}"
    );
    (code, [gx as u32, groups.div_ceil(gx) as u32])
}

// Each lane unpacks one word of a column. Consecutive lanes read
// consecutive words of both the projection and the input row.
pub(super) fn blocks(
    k: usize,
    n: usize,
    bits: usize,
    block: usize,
    zero_points: bool,
    len: usize,
) -> (String, [u32; 2]) {
    let per_word = 32 / bits;
    let words = k.div_ceil(per_word);
    let lanes = words.next_power_of_two().clamp(32, 128);
    let mask = (1u32 << bits) - 1;
    let groups = k.div_ceil(block);
    let stride = block / per_word;
    let gx = len.min(65535);
    let (z, zero, output) = if zero_points {
        (
            "@group(0) @binding(3) var<storage,read> zeros:array<f32>;",
            "zeros[group]".to_string(),
            4,
        )
    } else {
        ("", format!("{}.0", 1 << (bits - 1)), 3)
    };
    let fold = super::reduction::fold(lanes, 1, "partial", false);
    let (ty, acc, calc, finish) = if k.is_multiple_of(per_word) {
        let mut calc = String::new();
        for i in (0..per_word).step_by(4) {
            let [a, b, c, d] = [i, i + 1, i + 2, i + 3].map(|j| j * bits);
            write!(
                calc,
                "{{
                let q=(vec4<u32>(word)>>vec4<u32>({a}u,{b}u,{c}u,{d}u))&vec4<u32>({mask}u);
                let weight=(vec4<f32>(q)-vec4<f32>(zero))*scale;
                sum=fma(x[(row*{k}u+j*{per_word}u+{i}u)/4u],weight,sum);
            }}"
            )
            .unwrap();
        }
        ("vec4<f32>", "vec4<f32>(0.)", calc, "dot(sum,vec4<f32>(1.))")
    } else {
        (
            "f32",
            "0.0",
            format!(
                "
            for(var p=0u;p<{per_word}u;p++){{
                let idx=j*{per_word}u+p;
                if idx<{k}u {{
                    let q=f32((word>>(p*{bits}u))&{mask}u);
                    sum+=x[row*{k}u+idx]*((q-zero)*scale);
                }}
            }}"
            ),
            "sum",
        )
    };
    let code = format!(
        "
        @group(0) @binding(0) var<storage,read> x:array<{ty}>;
        @group(0) @binding(1) var<storage,read> w:array<u32>;
        @group(0) @binding(2) var<storage,read> scales:array<f32>;
        {z}
        @group(0) @binding({output}) var<storage,read_write> dst:array<f32>;
        var<workgroup> partial:array<f32,{lanes}>;
        @compute @workgroup_size({lanes})
        fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){{
            let i=g.x+g.y*{gx}u;
            if i>={len}u {{ return; }}
            let row=i/{n}u;let base=(i%{n}u)*{groups}u;
            var sum={acc};
            for(var j=lane;j<{words}u;j+={lanes}u){{
                let group=base+j/{stride}u;
                let zero={zero};let scale=scales[group];
                let word=w[base*{stride}u+j];
                {calc}
            }}
            partial[lane]={finish};
            {fold}
            if lane==0u {{ dst[i]=partial[0]; }}
        }}"
    );
    (code, [gx as u32, len.div_ceil(gx) as u32])
}

// Compute up to 64 output channels per workgroup. Stage 16 columns of A and
// 16 rows of B in shared memory, prefetching the next pair into registers.
// Clamp the last partial tile within its own matrix so every invocation
// reaches both barriers, then skip stores for rows outside that matrix.
pub(super) fn tiled(
    shape: [usize; 3],
    len: usize,
    conv: Option<Conv>,
    maximum: bool,
    target: Target<'_>,
) -> Option<(String, [u32; 2])> {
    if let Some(c) = conv
        && (!shape[2].is_multiple_of(4)
            || (!c.input[3].is_multiple_of(4) && c.stride != c.kernel && shape[1] >= 64))
    {
        return unaligned(c, shape[0], shape[1], shape[2]);
    }
    panels(shape, len, conv, maximum, Input::Ordinary, target)
}

// An incomplete input or output vec4 can straddle pixel boundaries.
// Stage scalar image lanes and gather four filter columns per thread.
// Disjoint patches already have a vector loader in panels().
fn unaligned(c: Conv, m: usize, k: usize, n: usize) -> Option<(String, [u32; 2])> {
    let grid = [n.div_ceil(32), m.div_ceil(32)];
    if m < 64 || n < 16 || k < 64 || grid.into_iter().any(|d| d > 65_535) {
        return None;
    }
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, _] = c.output;
    let [sy, sx] = c.stride;
    let [py, px] = c.pad;
    let kw = c.kernel[1];
    let mut code = format!(
        "
        @group(0) @binding(0) var<storage,read> a:array<f32>;
        @group(0) @binding(1) var<storage,read> b:array<f32>;
        @group(0) @binding(2) var<storage,read> bias:array<f32>;
        @group(0) @binding(3) var<storage,read_write> dst:array<f32>;
        var<workgroup> left:array<array<f32,8>,32>;
        var<workgroup> right:array<array<vec4<f32>,8>,8>;
        fn pixel(row:u32,i:u32)->f32{{
            let tap=i/{ic}u;
            let y=(row/{ow}u%{oh}u)*{sy}u+tap/{kw}u-{py}u;
            let x=row%{ow}u*{sx}u+tap%{kw}u-{px}u;
            if(row>={m}u || i>={k}u || y>={h}u || x>={w}u){{return 0.;}}
            return a[((row/{oh}u/{ow}u*{h}u+y)*{w}u+x)*{ic}u+i%{ic}u];
        }}
        @compute @workgroup_size(8,8)
        fn main(@builtin(local_invocation_id) l:vec3<u32>, @builtin(workgroup_id) g:vec3<u32>){{
            let row=g.y*32u+l.y;
            let start=g.x*32u+l.x*4u;
            let j=min(start+vec4<u32>(0,1,2,3),vec4<u32>({n}u-1u));
            var z0=vec4<f32>(bias[j.x],bias[j.y],bias[j.z],bias[j.w]);
            var z1=z0;var z2=z0;var z3=z0;
            for(var p=0u;p<{k}u;p+=8u){{
                for(var r=0u;r<32u;r+=8u){{
                    left[l.y+r][l.x]=pixel(row+r,p+l.x);
                }}
                let offset=(p+l.y)*{n}u;
                var weights=vec4<f32>(0.);
                if(p+l.y<{k}u){{
                    weights=vec4<f32>(b[offset+j.x],b[offset+j.y],b[offset+j.z],b[offset+j.w]);
                }}
                right[l.y][l.x]=weights;
                workgroupBarrier();"
    );
    for i in 0..8 {
        // A padded +0 product can turn a negative-zero sum into +0.
        // Skip the entire unused suffix with one uniform test per panel.
        if i != 0 && i == k % 8 {
            writeln!(code, "if(p+{i}u<{k}u){{").unwrap();
        }
        writeln!(code, "let w{i}=right[{i}][l.x];").unwrap();
        for r in 0..4 {
            writeln!(
                code,
                "z{r}=fma(vec4<f32>(left[l.y+{}u][{i}]),w{i},z{r});",
                r * 8
            )
            .unwrap();
        }
    }
    if !k.is_multiple_of(8) {
        code.push('}');
    }
    code.push_str("workgroupBarrier();}");
    for r in 0..4 {
        activate(&mut code, &format!("z{r}"), "vec4<f32>", c.activation);
        writeln!(
            code,
            "if(row+{}u<{m}u){{let out_base=(row+{}u)*{n}u+start;",
            r * 8,
            r * 8
        )
        .unwrap();
        for lane in 0..4 {
            writeln!(
                code,
                "if(start+{lane}u<{n}u){{dst[out_base+{lane}u]=z{r}[{lane}];}}"
            )
            .unwrap();
        }
        code.push('}');
    }
    code.push('}');
    Some((code, grid.map(|d| d as u32)))
}

pub(super) fn gated(c: Conv, inputs: usize) -> (String, [u32; 2]) {
    let [batch, h, w, k] = c.input;
    let n = c.output[3];
    let m = batch * h * w;
    panels(
        [m, k, n],
        m * n,
        Some(c),
        false,
        Input::Gate(inputs),
        Target::default(),
    )
    .expect("gate fusion checked the pointwise grid")
}

pub(super) fn joined(c: Conv, parts: Layout) -> (String, [u32; 2]) {
    let [batch, h, w, k] = c.input;
    let n = c.output[3];
    let m = batch * h * w;
    panels(
        [m, k, n],
        m * n,
        Some(c),
        false,
        Input::Joined(parts),
        Target::default(),
    )
    .expect("join fusion checked the pointwise grid")
}

#[derive(Clone, Copy)]
enum Input {
    Ordinary,
    Gate(usize),
    Joined(Layout),
}

fn panels(
    [m, k, n]: [usize; 3],
    len: usize,
    conv: Option<Conv>,
    maximum: bool,
    input: Input,
    target: Target<'_>,
) -> Option<(String, [u32; 2])> {
    // For narrow convolution outputs, let a group cover exactly one
    // output row's channels. Fewer invocations cooperatively stage A.
    let narrow =
        !maximum && conv.is_some_and(|c| c.input[3].is_multiple_of(16)) && matches!(n, 16 | 32);
    // A sliding 3x3 window can end inside a 16-channel panel. The
    // loader addresses each vec4 by tap, including the final short panel.
    let sliding = conv.is_some_and(|c| {
        c.kernel == [3, 3]
            && c.input[3] >= 16
            && c.input[3].is_multiple_of(4)
            && !c.input[3].is_multiple_of(16)
            && n >= 16
    });
    let gate_inputs = if let Input::Gate(n) = input { n } else { 0 };
    // Tall matrices can fill the device with complete column panels
    // even when each dot product only needs a few depth tiles.
    let tall =
        conv.is_none() && !maximum && m >= 4096 && k.is_multiple_of(32) && n.is_multiple_of(64);
    let min_k = if tall || matches!(input, Input::Joined(_)) {
        32
    } else {
        128
    };
    // Deep convolutions can reuse the same input across many channels
    // even when a small feature map supplies fewer than 64 rows.
    let min_m = if k >= 128
        && n >= 128
        && n.is_multiple_of(32)
        && conv
            .is_some_and(|c| c.input[3].is_multiple_of(16) && matches!(c.kernel, [1, 1] | [3, 3]))
    {
        32
    } else {
        64
    };
    if m < min_m || k < min_k || (n < 64 && !narrow && !sliding) || !n.is_multiple_of(4) {
        return None;
    }
    // Narrow inputs can still supply entire tiles if the kernel splits
    // the image into disjoint patches. Flatten the patch, not the image.
    let patch = conv.filter(|c| !sliding && !c.input[3].is_multiple_of(16));
    if let Some(c) = patch {
        if c.stride != c.kernel
            || c.pad != [0, 0]
            || c.output[1] * c.kernel[0] != c.input[1]
            || c.output[2] * c.kernel[1] != c.input[2]
            || !k.is_multiple_of(4)
        {
            return None;
        }
    } else if !sliding && !k.is_multiple_of(16) {
        return None;
    }
    let cols = n / 4;
    let depth = k / 16 * 4;
    let pointwise = !maximum && conv.is_some_and(|c| c.kernel == [1, 1]);
    let deep = pointwise && k >= 256;
    let (height, tw, rows) = if maximum {
        (16, 16, 4)
    } else if k >= 256
        && (pointwise || conv.is_some_and(|c| c.kernel == [3, 3]))
        && m >= 4096
        && n >= 64
        && (1..=32).contains(&(n % 64))
        && n.div_ceil(32) <= 65_535
    {
        // Skip the unused half of a short final panel.
        (8, 8, 8)
    } else if gate_inputs > 0 && n >= 64 && len >= 256 * 32 * 64 {
        // Share scaled inputs across 64 columns. Cover more rows per lane
        // while retaining at least 256 independent groups of pixels.
        (4, 16, if len >= 256 * 48 * 64 { 12 } else { 8 })
    } else if m < 64 {
        // Keep more groups busy on short maps.
        (4, 8, 2)
    } else if deep && m.div_ceil(16) * n.div_ceil(64) <= 512 {
        // A small number of deep tiles can leave the device idle.
        (4, if narrow { cols } else { 8 }, 4)
    } else {
        let tw = if narrow {
            cols
        } else if sliding && n <= 32 {
            8
        } else {
            16
        };
        let rows = if pointwise && m >= 1536 && n >= 512 && len >= 2 * 1024 * 1024 {
            12
        } else if conv.is_some()
            && patch.is_none()
            && gate_inputs == 0
            && (n >= 64 || sliding)
            && len >= 256 * 64 * 64
        {
            8
        } else {
            4
        };
        (8, tw, rows)
    };
    let tile = height * rows;
    let lanes = height * tw;
    let left_len = tile * 4;
    let right_len = 16 * tw;
    // Make each tile axis explicit in shared memory. The unrolled
    // multiply then varies only the lane index on each read. Lanes fill
    // both panels at clamped edges too, so no workgroup clear is needed.
    assert!(left_len % lanes == 0 && right_len % lanes == 0);
    let blocks = m.div_ceil(tile);
    let gx = cols.div_ceil(tw);
    let gy = blocks * (len / m / n);
    // Fall back to the flat dispatch for very long or very wide matrices.
    if gx > 65535 || gy > 65535 {
        return None;
    }
    if conv.is_none() && !maximum && dense(k, n) {
        return projection(m, k, n, len, Store::Dense, Weights::F32, target);
    }
    if maximum && m.is_multiple_of(64) && n >= 4096 {
        return projection(m, k, n, len, Store::Maximum, Weights::F32, target);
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
    let (gate_decl, residual_decl, destination) = if let Input::Joined(parts) = input {
        let second = "@group(0) @binding(3) var<storage,read> piece1:array<vec4<f32>>;";
        if parts.widths[2] == 0 {
            (second, "", 4)
        } else {
            (
                second,
                "@group(0) @binding(4) var<storage,read> piece2:array<vec4<f32>>;",
                5,
            )
        }
    } else if gate_inputs > 0 {
        let residual = if gate_inputs == 5 {
            "@group(0) @binding(4) var<storage,read> skip:array<vec4<f32>>;"
        } else {
            ""
        };
        (
            "@group(0) @binding(3) var<storage,read> scale:array<vec4<f32>>;",
            residual,
            gate_inputs,
        )
    } else {
        ("", "", destination)
    };
    let mut input_type = "vec4<f32>";
    let mut gather = String::new();
    let read = if let Input::Joined(parts) = input {
        // Each 16-channel panel lies entirely in one source. Clamp the
        // row first, then map its pixel back to the original image.
        let [x, y, z] = parts.widths.map(|v| v / 4);
        let first = if parts.resize {
            let width = conv.unwrap().input[2];
            format!("(row/{width}u/2u*{}u+row%{width}u/2u)", width / 2)
        } else {
            "row".to_owned()
        };
        let second = format!("return piece1[row*{y}u+(col-{x}u)];");
        let rest = if z > 0 {
            let start = x + y;
            format!("if(col<{start}u){{{second}}}return piece2[row*{z}u+(col-{start}u)];")
        } else {
            second
        };
        format!("if(col<{x}u){{return a[{first}*{x}u+col];}}{rest}")
    } else if gate_inputs > 0 {
        let c = conv.unwrap();
        let pixels = c.input[1] * c.input[2];
        format!(
            "let factor=scale[(row/{pixels}u)*{depth}u+col];
            return a[row*{depth}u+col]*factor;"
        )
    } else if let Some(c) = patch {
        let [kh, kw] = c.kernel;
        let ow = c.output[2];
        let span = kw * c.input[3];
        let stride = c.input[2] * c.input[3];
        if span.is_multiple_of(4) {
            let span = span / 4;
            let stride = stride / 4;
            format!(
                "let y=row/{ow}u*{kh}u+col/{span}u;
                let x=row%{ow}u*{span}u+col%{span}u;
                return a[y*{stride}u+x];"
            )
        } else {
            // A vector may straddle two discontiguous rows of the patch.
            input_type = "f32";
            gather = format!(
                "fn pixel(row:u32,i:u32)->f32{{
                let y=row/{ow}u*{kh}u+i/{span}u;
                let x=row%{ow}u*{span}u+i%{span}u;
                return a[y*{stride}u+x];}}"
            );
            "let i=col*4u;
             return vec4<f32>(pixel(row,i),pixel(row,i+1u),pixel(row,i+2u),pixel(row,i+3u));"
                .to_owned()
        }
    } else if let Some(c) = conv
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
        // An early return here can make optimized FXC drop components of a
        // prefetched vector. Keep the read in bounds, then mask padding.
        format!(
            "let tap=col/{channels}u;
            let y=(row/{ow}u%{oh}u)*{sy}u+tap/{kw}u-{py}u;
            let x=row%{ow}u*{sx}u+tap%{kw}u-{px}u;
            let valid=(y<{h}u)&(x<{w}u);
            let pos=select(0u,(row/{oh}u/{ow}u*{h}u+y)*{w}u+x,valid);
            return select(vec4<f32>(0.0),a[pos*{channels}u+col%{channels}u],valid);"
        )
    } else {
        format!("return a[row*{depth}u+col];")
    };
    let (column, tail) = if narrow {
        ("let j=l.x;".to_owned(), "")
    } else if cols.is_multiple_of(tw) {
        (format!("let j=g.x*{tw}u+l.x;"), "")
    } else {
        (
            format!("let col=g.x*{tw}u+l.x;let j=min(col,{cols}u-1u);"),
            "if(col!=j){return;}",
        )
    };
    let swizzle = n >= 4096 && gy > 1;
    let order = if swizzle { "id.yxz" } else { "id" };
    let mut registers = format!("var z0={init};");
    for row in 1..rows {
        write!(registers, "var z{row}=z0;").unwrap();
    }
    // Clamping a spatial gather to one image bounds the batch index in load().
    // Otherwise complete convolution tiles can share a shader across batches.
    let full = conv.is_some_and(|c| c.kernel == [1, 1] || c.input[0] > 1)
        && gy == blocks
        && m.is_multiple_of(tile);
    let origin = if full {
        format!("let batch=0u;let start=g.y*{tile}u;")
    } else {
        format!("let batch=g.y/{blocks}u;let start=g.y%{blocks}u*{tile}u;")
    };
    let input_row = |offset: usize| {
        let row = format!("start+(t+{offset}u)/4u");
        if full {
            row
        } else {
            format!("min({row},{m}u-1u)")
        }
    };
    let first = if full {
        input_row(0)
    } else {
        format!("batch*{m}u+{}", input_row(0))
    };
    let mut extra_load = String::new();
    let mut extra_store = String::new();
    let mut prefetch = String::new();
    for offset in (lanes..left_len).step_by(lanes) {
        write!(
            extra_load,
            "let row{offset}={};
            var x{offset}=load(row{offset},t%4u);",
            input_row(offset)
        )
        .unwrap();
        let row = format!("(t+{offset}u)/4u");
        write!(
            extra_store,
            "left[{row}/{height}u][{row}%{height}u][t%4u]=x{offset};"
        )
        .unwrap();
        write!(prefetch, "x{offset}=load(row{offset},t%4u+pn);").unwrap();
    }
    for row in (height..16).step_by(height) {
        write!(extra_load, "var v{row}=b[wbase+{row}u*{cols}u];").unwrap();
        write!(extra_store, "right[l.y+{row}u][l.x]=v{row};").unwrap();
        write!(prefetch, "v{row}=b[wbase+(4u*pn+{row}u)*{cols}u];").unwrap();
    }
    let mut code = format!("
            @group(0) @binding(0) var<storage,read> a:array<{input_type}>;
            @group(0) @binding(1) var<storage,read> b:array<vec4<f32>>;
            {bias_decl}{gate_decl}{residual_decl}
            @group(0) @binding({destination}) var<storage,read_write> dst:array<vec4<f32>>;
            {gather}
            fn load(row:u32,col:u32)->vec4<f32>{{{read}}}
            var<workgroup> left: array<array<array<vec4<f32>,4>,{height}>,{rows}>;
            var<workgroup> right: array<array<vec4<f32>,{tw}>,16>;
            @compute @workgroup_size({tw},{height}) fn main(@builtin(local_invocation_id) l:vec3<u32>, @builtin(workgroup_id) id:vec3<u32>){{
                let g={order};
                {origin}
                {column}
                let t=l.y*{tw}u+l.x;
                let row={first};
                {registers}
                let wbase=(batch*{k}u+l.y)*{cols}u+j;
                var av=load(row,t%4u);
                var bv=b[wbase];
                {extra_load}
                for(var p=0u;p<{depth}u;p+=4u){{
                    left[t/4u/{height}u][t/4u%{height}u][t%4u]=av;
                    right[l.y][l.x]=bv;
                    {extra_store}
                    let pn=min(p+4u,{depth}u-4u);
                    av=load(row,t%4u+pn);
                    bv=b[wbase+4u*pn*{cols}u];
                    {prefetch}
                    workgroupBarrier();");
    // Unroll the 16 products in input order. Each lane accumulates
    // four adjacent columns in each of its output rows.
    for i in 0..4 {
        for r in 0..rows {
            write!(code, "let x{i}_{r}=left[{r}][l.y][{i}];").unwrap();
        }
        for q in 0..4 {
            write!(code, "let w{i}_{q}=right[{}][l.x];", i * 4 + q).unwrap();
            for r in 0..rows {
                write!(code, "z{r}=fma(vec4<f32>(x{i}_{r}[{q}]),w{i}_{q},z{r});").unwrap();
            }
        }
    }
    code.push_str("workgroupBarrier();}");
    if maximum {
        // Reuse right after the last barrier to reduce 64 scores per
        // column. All lanes finish the reduction before discarding tails.
        code.push_str(
            "right[l.y][l.x]=max(max(z0,z1),max(z2,z3));workgroupBarrier();
        for(var stride=8u;stride>=1u;stride/=2u){
            if(l.y<stride){right[l.y][l.x]=max(right[l.y][l.x],right[l.y+stride][l.x]);}
            workgroupBarrier();
        }",
        );
        code.push_str(tail);
        write!(code, "if(l.y==0u){{dst[g.y*{cols}u+j]=right[0][l.x];}}").unwrap();
    } else {
        code.push_str(tail);
        // Finish a partial depth panel in registers, keeping the input
        // order and never prefetching beyond the last weight.
        if depth < k / 4 {
            write!(code, "for(var p={depth}u;p<{}u;p++){{", k / 4).unwrap();
            for r in 0..rows {
                let pos = format!("start+l.y+{}u", r * height);
                let read = if full {
                    pos
                } else {
                    format!("min({pos},{m}u-1u)")
                };
                write!(code, "let x{r}=load({read},p);").unwrap();
            }
            for q in 0..4 {
                write!(code, "let w{q}=b[(p*4u+{q}u)*{cols}u+j];").unwrap();
                for r in 0..rows {
                    write!(code, "z{r}=fma(vec4<f32>(x{r}[{q}]),w{q},z{r});").unwrap();
                }
            }
            code.push('}');
        }
        for r in 0..rows {
            if let Some(c) = conv {
                activate(&mut code, &format!("z{r}"), "vec4<f32>", c.activation);
            }
            let add = if gate_inputs == 5 { "+skip[o]" } else { "" };
            write!(code, "let r{r}=start+l.y+{}u;", r * height).unwrap();
            if full {
                write!(code, "{{let o=r{r}*{cols}u+j;dst[o]=z{r}{add};}}").unwrap();
            } else {
                write!(
                    code,
                    "if(r{r}<{m}u){{let o=(batch*{m}u+r{r})*{cols}u+j;dst[o]=z{r}{add};}}"
                )
                .unwrap();
            }
        }
    }
    code.push('}');
    let grid = [gx as u32, gy as u32];
    Some((code, if swizzle { [grid[1], grid[0]] } else { grid }))
}

// An invocation computes four columns. When the row stride is uneven,
// space the columns apart so adjacent invocations read adjacent scalars.
// Keep unused rows and columns in their own batch and skip their stores.
pub(super) fn heads(m: usize, k: usize, n: usize, len: usize) -> (String, [u32; 2]) {
    let vector = n.is_multiple_of(4);
    let rows = if vector { 2 } else { 4 };
    let width = if vector { 1 } else { 4 };
    let ty = if vector { "vec4<f32>" } else { "f32" };
    let cols = if vector { n / 4 } else { n };
    let blocks = m.div_ceil(rows);
    let lanes = cols.div_ceil(width);
    let count = len / m / n * blocks * lanes;
    let gx = count.div_ceil(128).min(65535);
    let gy = count.div_ceil(128 * gx);
    let mut code = format!(
        "
      @group(0) @binding(0) var<storage,read> a:array<f32>;
      @group(0) @binding(1) var<storage,read> b:array<{ty}>;
      @group(0) @binding(2) var<storage,read_write> dst:array<{ty}>;
      @compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3<u32>){{
          let i=id.x+id.y*{}u;if(i>={count}u){{return;}}
          let batch=i/{lanes}u/{blocks}u;
          let start=i/{lanes}u%{blocks}u*{rows}u;
          let col=i%{lanes}u;",
        gx * 128
    );
    for r in 0..rows {
        write!(code, "let p{r}=(batch*{m}u+min(start+{r}u,{m}u-1u))*{k}u;").unwrap();
    }
    for c in 0..width {
        write!(code, "let off{c}=min(col+{}u,{cols}u-1u);", c * lanes).unwrap();
        for r in 0..rows {
            write!(code, "var z{r}_{c}={ty}(0.0);").unwrap();
        }
    }
    // Handle leftover tokens after the unrolled loop in the same order.
    let product = |code: &mut String, q: usize, p: &str| {
        for c in 0..width {
            write!(code, "let w{q}_{c}=b[(batch*{k}u+{p}{q}u)*{cols}u+off{c}];").unwrap();
            for r in 0..rows {
                write!(
                    code,
                    "z{r}_{c}=fma({ty}(a[p{r}+{p}{q}u]),w{q}_{c},z{r}_{c});"
                )
                .unwrap();
            }
        }
    };
    let bound = k / 4 * 4;
    write!(code, "for(var p=0u;p<{bound}u;p+=4u){{").unwrap();
    for q in 0..4 {
        product(&mut code, q, "p+");
    }
    code.push('}');
    for q in bound..k {
        product(&mut code, q, "");
    }
    for r in 0..rows {
        for c in 0..width {
            write!(code,"if(start+{r}u<{m}u && col+{}u<{cols}u){{dst[(batch*{m}u+start+{r}u)*{cols}u+off{c}]=z{r}_{c};}}",c*lanes).unwrap();
        }
    }
    code.push('}');
    (code, [gx as u32, gy as u32])
}

pub(super) enum Weights {
    F32,
    Bfloat16,
}

// Compact tiles must match the indirect dispatch geometry. Pooled
// tiles each cover one complete 64-row window.
pub(super) fn projection(
    m: usize,
    k: usize,
    n: usize,
    len: usize,
    store: Store,
    weights: Weights,
    target: Target<'_>,
) -> Option<(String, [u32; 2])> {
    let bfloat = matches!(weights, Weights::Bfloat16);
    let swiglu = matches!(store, Store::SwiGlu);
    let gate = swiglu || matches!(store, Store::PackedGate);
    let compact = store.compact();
    let pool = matches!(store, Store::Maximum);
    // Expanding a tall matrix reuses each input across more columns.
    // Two gate panels share the same space as one wide weight panel.
    let (tm, tn, th, tk) = if target.workgroup_bytes >= LARGE_TILE_BYTES
        && !compact
        && !pool
        && m >= 384
        && n > k
        && n.is_multiple_of(128)
        && k.is_multiple_of(32)
    {
        (64, if gate { 64 } else { 128 }, 8, 32)
    } else if compact || gate {
        (
            projection::ROWS,
            projection::COLUMNS,
            8,
            if gate { 16 } else { 32 },
        )
    } else if pool {
        // Each group owns a complete window. Keep a 16-deep tile
        // available for reductions whose depth ends between panels.
        (64, 64, 8, if k.is_multiple_of(32) { 32 } else { 16 })
    } else if n.is_multiple_of(128) && m.div_ceil(64) * (n / 128) >= 64 {
        // For tall matrices, a square tile reuses each weight across
        // twice as many rows and halves the number of barriers. Shorter
        // matrices benefit from sharing inputs across more columns.
        if m >= 768 {
            // Tall, narrow results have few column tiles. Share the
            // rows between more lanes when the inner loop is long.
            let height = if m >= 1536 && n <= 512 && k > n {
                16
            } else {
                8
            };
            (64, 64, height, 32)
        } else {
            (32, 128, 4, 16)
        }
    } else if m <= 256 && n <= 1536 {
        // Short sequences stage compressed weights, so a group can
        // cover twice the columns at the same shared memory cost.
        (16, if bfloat { 64 } else { 32 }, 8, 32)
    } else if m >= 1536 || (m >= 512 && n >= 1024 && k >= 1024) {
        (32, 64, 4, 16)
    } else {
        (32, 64, 8, 32)
    };
    let tw = tn / 4;
    let lanes = th * tw;
    let rows = tm / th;
    // Every lane initializes the same number of entries before any reads.
    // On the compact path lane zero publishes the count with a uniform
    // load before any whole workgroup can return.
    assert_eq!(tm * tk % (4 * lanes), 0);
    assert_eq!(tn * tk % (4 * lanes), 0);
    let step = tk / 4;
    let pitch = n / 4;
    let depth = k / 4;
    let blocks = m.div_ceil(tm);
    let gx = n.div_ceil(tn);
    let gy = blocks * (len / m / n);
    if gx > 65_535 || gy > 65_535 {
        return None;
    }
    let swizzle = projection::swizzled(n);
    let order = if swizzle { "id.yxz" } else { "id" };
    // For tall matrices each weight is reused by many lanes. Decode
    // it once during the load. Short matrices benefit more from keeping
    // both the prefetch registers and shared memory compact.
    let (weight, decode) = if bfloat {
        ("vec2<u32>", "fn upper(v:vec2<u32>)->vec4<f32>{
            return bitcast<vec4<f32>>(vec4<u32>(v.x & 0xffff0000u,v.x<<16u,v.y & 0xffff0000u,v.y<<16u));
        }")
    } else {
        ("vec4<f32>", "")
    };
    let (cache, read, expand) = if bfloat && m <= 256 {
        (weight, "", "upper")
    } else if bfloat {
        ("vec4<f32>", "upper", "")
    } else {
        (weight, "", "")
    };
    let (map, output) = match store {
        Store::Activated(kind) => return Some(super::reduction::activated(m, k, n, kind)),
        Store::SwiGlu => (
            "@group(0) @binding(3) var<storage,read> gate_bias:array<vec4<f32>>;
             @group(0) @binding(4) var<storage,read> up_bias:array<vec4<f32>>;",
            5,
        ),
        Store::PackedGate => (
            "@group(0) @binding(3) var<storage,read> runs:array<u32>;",
            4,
        ),
        Store::Compact | Store::PackedInput | Store::PackedOutput | Store::PackedBoth => (
            "@group(0) @binding(2) var<storage,read> runs:array<u32>;",
            3,
        ),
        Store::Dense | Store::Maximum => ("", 2),
        Store::Residual { .. } => (
            "@group(0) @binding(2) var<storage,read> bias:array<vec4<f32>>;
             @group(0) @binding(3) var<storage,read> skip:array<vec4<f32>>;",
            4,
        ),
        Store::Bias { .. } | Store::Gelu(_) => (
            "@group(0) @binding(2) var<storage,read> bias:array<vec4<f32>>;",
            3,
        ),
    };
    let (scale, output) = if matches!(store, Store::Residual { scaled: true }) {
        (
            "@group(0) @binding(4) var<storage,read> extra:array<vec4<f32>>;",
            5,
        )
    } else {
        ("", output)
    };
    let activation = if matches!(store, Store::PackedGate) {
        format!(
            "{}fn gelu(x:f32)->f32{{return {};}}",
            super::ROUND4,
            super::ops::TANH_GELU
        )
    } else if let Store::Gelu(kind) = store {
        format!(
            "fn gelu(v:f32)->f32{{{}}}",
            super::ops::erf(kind, "return ")
        )
    } else {
        String::new()
    };
    // Load both tiles in contiguous lane order. For the dot products,
    // a pair of lanes takes eight columns, then the next pair takes
    // the same columns in a different row. Adjacent rows of A share
    // a depth index, so store them side by side in workgroup memory.
    debug_assert_eq!(tw % 2, 0);
    let lane_coords = format!("let l=vec2<u32>(t/{}u*2u+t%2u,t/2u%{th}u);", th * 2);
    let left = format!("array<array<vec4<f32>,{tm}>,{step}>");
    let panel = if gate {
        format!(
            "@group(0) @binding(2) var<storage,read> extra:array<{weight}>;\n        var<workgroup> second:array<array<{cache},{tw}>,{tk}>;"
        )
    } else {
        String::new()
    };
    let mut code=format!("
      @group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
      @group(0) @binding(1) var<storage,read> b:array<{weight}>;\n      {decode}
      {map}{scale}
      {activation}{panel}
      @group(0) @binding({output}) var<storage,read_write> dst:array<vec4<f32>>;
      var<workgroup> left: {left};
      var<workgroup> right: array<array<{cache},{tw}>,{tk}>;
      @compute @workgroup_size({tw},{th}) fn main(@builtin(local_invocation_index) t:u32, @builtin(workgroup_id) id:vec3<u32>){{
          {lane_coords}
          let g={order};
          let batch=g.y/{blocks}u;
          let start=g.y%{blocks}u*{tm}u;
          let j=g.x*{tw}u+l.x;");
    if compact && !target.widths.is_empty() {
        code.push_str("let runCount=runs[0];");
    } else if compact {
        code.insert_str(0, "var<workgroup> total:u32;");
        code.push_str(
            "if(t==0u){total=runs[0];}
            let runCount=workgroupUniformLoad(&total);
            if(start>=runCount){return;}",
        );
    }
    let mut writes = String::new();
    let mut prefetch = String::new();
    for r in 0..rows {
        write!(code, "var z{r}=vec4<f32>(0.0);").unwrap();
        if gate {
            write!(code, "var y{r}=vec4<f32>(0.0);").unwrap();
        }
    }
    for a in 0..tm * step / lanes {
        let offset = a * lanes;
        let local = format!("(t+{offset}u)/{step}u");
        let row = if matches!(store, Store::PackedInput | Store::PackedBoth) {
            format!("min(start+{local},runCount-1u)")
        } else if compact {
            format!("runs[1u+min(start+{local},runCount-1u)]")
        } else {
            format!("batch*{m}u+min(start+{local},{m}u-1u)")
        };
        write!(
            code,
            "let p{a}=({row})*{depth}u+t%{step}u;var av{a}=a[p{a}];"
        )
        .unwrap();
        write!(writes, "left[t%{step}u][{local}]=av{a};").unwrap();
        write!(prefetch, "av{a}=a[p{a}+pn];").unwrap();
    }
    for b in 0..tn * step / lanes {
        write!(
            code,
            "let w{b}=(batch*{k}u+(t+{}u)/{tw}u)*{pitch}u+min(g.x*{tw}u+t%{tw}u,{pitch}u-1u); var bv{b}={read}(b[w{b}]);",
            b * lanes,
        )
        .unwrap();
        write!(writes, "right[t/{tw}u+{}u][t%{tw}u]=bv{b};", b * th).unwrap();
        write!(prefetch, "bv{b}={read}(b[w{b}+4u*pn*{pitch}u]);").unwrap();
        if gate {
            write!(code, "var cv{b}={read}(extra[w{b}]);").unwrap();
            write!(writes, "second[t/{tw}u+{}u][t%{tw}u]=cv{b};", b * th).unwrap();
            write!(prefetch, "cv{b}={read}(extra[w{b}+4u*pn*{pitch}u]);").unwrap();
        }
    }
    write!(code,"for(var p=0u;p<{depth}u;p+={step}u){{{writes}let pn=min(p+{step}u,{depth}u-{step}u);{prefetch}workgroupBarrier();").unwrap();
    for i in 0..step {
        for r in 0..rows {
            write!(code, "let x{i}_{r}=left[{i}][l.y+{}u];", r * th).unwrap();
        }
        for q in 0..4 {
            write!(code, "let val{i}_{q}={expand}(right[{}][l.x]);", i * 4 + q).unwrap();
            if gate {
                write!(code, "let u{i}_{q}={expand}(second[{}][l.x]);", i * 4 + q).unwrap();
            }
            for r in 0..rows {
                if gate {
                    write!(code, "y{r}=fma(vec4<f32>(x{i}_{r}[{q}]),u{i}_{q},y{r});").unwrap();
                }
                write!(code, "z{r}=fma(vec4<f32>(x{i}_{r}[{q}]),val{i}_{q},z{r});").unwrap();
            }
        }
    }
    code.push_str("workgroupBarrier();}");
    if swiglu {
        // Both biases follow the full K reduction. Preserve the explicit
        // sigmoid, then the two multiplies, including their operand order.
        code.push_str("let gb=gate_bias[j];let ub=up_bias[j];let one=vec4<f32>(1.0);");
        for r in 0..rows {
            write!(
                code,
                "{{let idx=start+l.y+{}u;
                if(idx<{m}u){{
                    let v=z{r}+gb;
                    let up=y{r}+ub;
                    let sigmoid=one/(one+exp(-v));
                    dst[idx*{pitch}u+j]=(v*sigmoid)*up;
                }}}}",
                r * th
            )
            .unwrap();
        }
    } else if gate {
        for r in 0..rows {
            write!(
                code,
                "{{let idx=start+l.y+{}u;
                if(idx<runCount){{
                    let o=idx*{pitch}u+j;
                    let v=rounded(z{r},id.z);
                    let activated=vec4<f32>(gelu(v.x),gelu(v.y),gelu(v.z),gelu(v.w));
                    dst[o]=rounded(activated,id.z)*y{r};
                }}}}",
                r * th
            )
            .unwrap();
        }
    } else if matches!(store, Store::PackedOutput | Store::PackedBoth) {
        for r in 0..rows {
            write!(
                code,
                "{{let idx=start+l.y+{}u;if(idx<runCount){{dst[idx*{pitch}u+j]=z{r};}}}}",
                r * th
            )
            .unwrap();
        }
    } else if compact {
        // A lane owns the same four columns throughout a complete run.
        // Write them directly from registers, even for a single unique row.
        for r in 0..rows {
            write!(
                code,
                "let idx{r}=start+l.y+{}u;
                if(idx{r}<runCount){{
                    let stop=runs[2u+idx{r}];
                    for(var i=runs[1u+idx{r}];i<stop;i++){{
                        dst[i*{pitch}u+j]=z{r};
                    }}
                }}",
                r * th
            )
            .unwrap();
        }
    } else if pool {
        // A group covers one 64-row window. Each lane reduces eight rows
        // locally. One lane per column then reads the eight partials,
        // keeping the same reduction order with one shared barrier.
        debug_assert_eq!((th, rows), (8, 8));
        write!(
            code,
            "let amax=max(max(z0,z1),max(z2,z3));
            let bmax=max(max(z4,z5),max(z6,z7));
            right[l.y][l.x]=max(amax,bmax);
            workgroupBarrier();
            if(l.y==0u && j<{pitch}u){{
                let a=max(right[0][l.x],right[4][l.x]);
                let b=max(right[2][l.x],right[6][l.x]);
                let c=max(right[1][l.x],right[5][l.x]);
                let d=max(right[3][l.x],right[7][l.x]);
                dst[g.y*{pitch}u+j]=max(max(a,b),max(c,d));
            }}"
        )
        .unwrap();
    } else {
        // Bias belongs after the last FMA. All dense tiles span whole
        // columns, so one bias vector is safe even on the final row tile.
        if !matches!(store, Store::Dense) {
            code.push_str("let shift=bias[j];");
        }
        for r in 0..rows {
            write!(code, "let r{r}=start+l.y+{}u;if(r{r}<{m}u){{", r * th).unwrap();
            match store {
                Store::Residual { scaled } => {
                    // Same operation order as the standalone BiasResidual.
                    let product = if scaled { "sum*extra[j]" } else { "sum" };
                    write!(
                        code,
                        "let o=r{r}*{pitch}u+j;let sum=z{r}+shift;let value={product};
                         dst[o]=value+skip[o];"
                    )
                    .unwrap();
                }
                _ => {
                    match store {
                        Store::Bias { first: true } => write!(code, "z{r}=shift+z{r};").unwrap(),
                        Store::Bias { first: false } => write!(code, "z{r}=z{r}+shift;").unwrap(),
                        Store::Gelu(_) => {
                            write!(
                                code,
                                "let v=z{r}+shift;z{r}=vec4<f32>(gelu(v.x),gelu(v.y),gelu(v.z),gelu(v.w));"
                            )
                            .unwrap();
                        }
                        _ => {}
                    }
                    write!(code, "dst[(batch*{m}u+r{r})*{pitch}u+j]=z{r};").unwrap();
                }
            }
            code.push('}');
        }
    }
    code.push('}');
    Some((
        code,
        if swizzle {
            [gy as u32, gx as u32]
        } else {
            [gx as u32, gy as u32]
        },
    ))
}

// A short projection may have too few workgroups to keep the device
// busy. Give each channel a lane and fetch its weights in strips. Keep
// the original accumulation order even with independently batched weights.
pub(super) fn project(
    m: usize,
    k: usize,
    n: usize,
    rows: usize,
    conv: Option<super::Activation>,
) -> (String, [u32; 2]) {
    const STRIP: usize = 32;
    let (bias, output, init) = if conv.is_some() {
        (
            "@group(0) @binding(2) var<storage, read> bias:array<f32>;",
            3,
            "bias[col]",
        )
    } else {
        ("", 2, "0.0")
    };
    let offset = if rows == m {
        String::new()
    } else {
        format!("id.y/{m}u*{k}u+")
    };
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage, read> a:array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> b:array<f32>;
    {bias}
    @group(0) @binding({output}) var<storage, read_write> dst:array<f32>;
    @compute @workgroup_size(32) fn main(@builtin(global_invocation_id) id:vec3<u32>){{
        let col=id.x;
        if(col>={n}u){{return;}}
        let base=id.y*{}u;
        var z={init};
        for(var p=0u;p<{k}u;p+={STRIP}u){{
            let w=({offset}p)*{n}u+col;",
        k / 4
    );
    for j in 0..STRIP / 4 {
        write!(code, "let x{j}=a[base+p/4u+{j}u];").unwrap();
    }
    for j in 0..STRIP {
        write!(code, "let w{j}=b[w+{}u];", j * n).unwrap();
    }
    for j in 0..STRIP {
        write!(code, "z=fma(x{}[{}],w{j},z);", j / 4, j % 4).unwrap();
    }
    code.push('}');
    if let Some(kind) = conv {
        activate(&mut code, "z", "f32", kind);
    }
    write!(code, "dst[id.y*{n}u+col]=z;}}").unwrap();
    (code, [n.div_ceil(32) as u32, rows as u32])
}

#[cfg(test)]
mod tests {
    use super::{Target, tiled};

    #[test]
    fn oversized_tiles_fall_back_to_flat_dispatch() {
        for groups in [65_535, 65_536] {
            let m = groups * 32;
            let n = groups * 64;
            let limit = groups == 65_535;
            assert_eq!(
                tiled([m, 128, 64], m * 64, None, false, Target::default()).is_some(),
                limit
            );
            assert_eq!(
                tiled([128, 128, n], 128 * n, None, false, Target::default()).is_some(),
                limit
            );
            // Multiple independent matrices also contribute to grid height.
            assert!(tiled([m, 128, 64], 2 * m * 64, None, false, Target::default()).is_none());
        }
    }
}
