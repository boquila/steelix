use super::super::runs::{Residual, inverse_offset};
use std::fmt::Write;

pub(super) fn rms(
    width: usize,
    epsilon: f32,
    len: usize,
    skip: Option<Residual>,
) -> (String, [u32; 2]) {
    let rows = len / width;
    let gx = rows.min(65535);
    let (ty, cols, square) = if width.is_multiple_of(4) {
        ("vec4<f32>", width / 4, "dot(x,x)")
    } else {
        ("f32", width, "x*x")
    };
    let rms_fold = super::reduction::fold(64, 1, "scratch", false);
    let (bindings, out, origin, store) = if let Some(side) = skip {
        let sum = match side {
            Residual::Left => "skip[o]+y",
            Residual::Right => "y+skip[o]",
        };
        // One group per original row reads a compact projection and
        // its own residual. The first run always starts at row zero.
        // Load -0 from that offset so DX12 cannot fold the FMA into
        // the residual add and change rounding or the sign of zero.
        (
            format!(
                "@group(0) @binding(2) var<storage,read> skip:array<{ty}>;
                 @group(0) @binding(3) var<storage,read> runs:array<u32>;"
            ),
            4,
            format!("runs[{}u+row]", inverse_offset(rows)),
            format!(
                "let neg_zero=bitcast<f32>(0x80000000u | runs[1u]);
                 let y=fma(a[base+j]*inv,scale[j],{ty}(neg_zero));
                 let o=row*{cols}u+j;
                 dst[o]={sum};"
            ),
        )
    } else {
        (
            String::new(),
            2,
            "row".to_owned(),
            "dst[base+j]=a[base+j]*inv*scale[j];".to_owned(),
        )
    };
    let code = format!(
        "
    @group(0) @binding(0) var<storage,read> a:array<{ty}>;
    @group(0) @binding(1) var<storage,read> scale:array<{ty}>;
    {bindings}
    @group(0) @binding({out}) var<storage,read_write> dst:array<{ty}>;
    var<workgroup> scratch:array<f32,64>;
    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let row=g.x+g.y*{gx}u;
        if(row>={rows}u){{return;}}
        let base={origin}*{cols}u;
        var sum=0.0;
        for(var j=lane;j<{cols}u;j+=64u){{
            let x=a[base+j];sum+={square};
        }}
        scratch[lane]=sum;
        {rms_fold}
        let inv=inverseSqrt(scratch[0]/{width}.0+bitcast<f32>({}u));
        for(var j=lane;j<{cols}u;j+=64u){{
            {store}
        }}
    }}",
        epsilon.to_bits()
    );
    (code, [gx as u32, rows.div_ceil(gx) as u32])
}

// Each group owns one query and one strip of output channels. Stream long
// rows in blocks, rescaling the running average and denominator to the new peak
// at each block. No temporary tensor grows with the number of tokens.
pub(super) fn attention(
    [batch, tokens, heads, kv_heads, width]: [usize; 5],
    scale: f32,
    compact: bool,
    causal: Option<(usize, usize, f32)>,
) -> (String, [u32; 2]) {
    let (ty, cols, sum) = if width.is_multiple_of(4) {
        ("vec4<f32>", width / 4, "dot(acc,vec4<f32>(1.0))")
    } else {
        ("f32", width, "acc")
    };
    let lanes = match causal.map_or(tokens, |p| p.0) {
        0..=32 if causal.is_some() => 32,
        0..=64 => 64,
        _ => 128,
    };
    let wide = causal.is_none() && width == 256 && tokens <= lanes;
    // Wide queries and keys are read as vec4. Give each lane an equal
    // share of the value row even when the workgroup has 128 lanes.
    let (value_type, out_cols) = if wide && lanes == 128 {
        ("vec2<f32>", width / 2)
    } else {
        (ty, cols)
    };
    let strips = out_cols.div_ceil(lanes);
    let groups = batch * tokens * heads * strips;
    let gx = groups.min(65535);

    // At most (8 + 1) * 128 floats = 4.5 KiB of workgroup storage.
    let scratch = if wide { lanes * 8 } else { lanes };
    let repeats = heads / kv_heads;
    let step = if causal.is_some() { 1 } else { kv_heads };
    let pitch = step * cols;
    let value_pitch = step * out_cols;
    let (index, first, limit, score, weight) = if let Some((total, window, softcap)) = causal {
        let score = if softcap > 0. {
            format!(
                "let cap=bitcast<f32>({}u);score=cap*tanh({sum}*factor/cap);",
                softcap.to_bits()
            )
        } else {
            format!("score={sum}*factor;")
        };
        (
            format!(
                "let offset=(b*{kv_heads}u+head/{repeats}u)*{total}u;
                if lane==0u {{scratch[0]=clamp(bias[b]+1.,0.,{total}.0);}}
                let valid=u32(workgroupUniformLoad(&scratch[0]));
                let end=max(valid,{tokens}u)-{tokens}u+t+1u;
                let first=end-min(end,{window}u);"
            ),
            "first",
            "end".into(),
            format!("{score}if start+lane>=valid {{score=0.;}}"),
            "select(0.,e/denom,start+lane<valid)",
        )
    } else {
        (
            format!(
                "let offset=b*{tokens}u*{kv_heads}u+head/{repeats}u;
                let mask=((b*{heads}u+head)*{tokens}u+t)*{tokens}u;"
            ),
            "0u",
            format!("{tokens}u"),
            format!("score={sum}*factor+bias[mask+start+lane];"),
            "e/denom",
        )
    };
    // Keep every key and value in its original place and visit in the
    // original order. Only equal queries with equal biases share an output.
    let (map, output, query_row, store) = if compact {
        (
            "@group(0) @binding(4) var<storage,read> runs:array<u32>;var<workgroup> total:u32;",
            5,
            format!(
                "if(lane==0u){{total=runs[0];}}
                let runCount=workgroupUniformLoad(&total);
                let idx=tile/{strips}u/{heads}u;
                if(idx>=runCount){{return;}}
                let firstRow=runs[1u+idx];
                let row=firstRow*{heads}u+tile/{strips}u%{heads}u;"
            ),
            format!(
                "let endRow=runs[2u+idx];
                for(var i=firstRow;i<endRow;i++){{
                    dst[(i*{heads}u+head)*{out_cols}u+col]=out;
                }}"
            ),
        )
    } else {
        (
            "",
            4,
            format!("let row=tile/{strips}u;"),
            format!("dst[row*{out_cols}u+col]=out;"),
        )
    };
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage,read> query:array<{ty}>;
    @group(0) @binding(1) var<storage,read> key:array<{ty}>;
    @group(0) @binding(2) var<storage,read> value:array<{value_type}>;
    @group(0) @binding(3) var<storage,read> bias:array<f32>;
    {map}
    @group(0) @binding({output}) var<storage,read_write> dst:array<{value_type}>;
    var<workgroup> scratch:array<f32,{scratch}>;
    var<workgroup> weights:array<f32,{lanes}>;
    @compute @workgroup_size({lanes})
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let tile=g.x+g.y*{gx}u;
        if(tile>={groups}u){{return;}}
        {query_row}
        let col=tile%{strips}u*{lanes}u+lane;
        let b=row/{heads}u/{tokens}u;
        let head=row%{heads}u;
        let t=row/{heads}u%{tokens}u;
        let qbase=row*{cols}u;
        {index}
        let kv=offset*{cols}u;
        let factor=bitcast<f32>({}u);
        var peak=bitcast<f32>(0xff7fffffu);
        var norm=0.0;
        var out={value_type}(0.0);
        for(var start={first};start<{limit};start+={lanes}u){{
            let count=min({limit}-start,{lanes}u);
            var score=bitcast<f32>(0xff7fffffu);",
        scale.to_bits()
    );
    if wide {
        wide_scores(&mut code, tokens, lanes, pitch);
    } else {
        write!(
            code,
            "if(lane<count){{
                let base=kv+(start+lane)*{pitch}u;
                var acc={ty}(0.0);
                for(var j=0u;j<{cols}u;j++){{
                    acc=fma(query[qbase+j],key[base+j],acc);
                }}
                {score}
            }}"
        )
        .unwrap();
    }
    let unroll = if wide { 8 } else { 4 };
    let max_fold = super::reduction::fold(lanes, 1, "scratch", true);
    let sum_fold = super::reduction::fold(lanes, 1, "scratch", false);
    write!(
        code,
        "scratch[lane]=score;
        {max_fold}
        let next=max(peak,scratch[0]);
        let rescale=exp(peak-next);
        peak=next;
        let e=select(0.0,exp(score-peak),lane<count);
        workgroupBarrier();
        scratch[lane]=e;
        {sum_fold}
        let prior=norm*rescale;
        norm=prior+scratch[0];
        let denom=select(1.0,norm,norm>0.0);
        weights[lane]={weight};
        workgroupBarrier();
        if(col<{out_cols}u){{
            out*=prior/denom;
            let base=offset*{out_cols}u+start*{value_pitch}u+col;
            var j=0u;
            for(;j+{unroll}u<=count;j+={unroll}u){{"
    )
    .unwrap();
    for i in 0..unroll {
        write!(
            code,
            "out=fma({value_type}(weights[j+{i}u]),value[base+(j+{i}u)*{value_pitch}u],out);"
        )
        .unwrap();
    }
    write!(
        code,
        "}}
            for(;j<count;j++){{out=fma({value_type}(weights[j]),value[base+j*{value_pitch}u],out);}}
        }}
        workgroupBarrier();
    }}
    if(col<{out_cols}u){{{store}}}
    }}"
    )
    .unwrap();
    (code, [gx as u32, groups.div_ceil(gx) as u32])
}

// Eight adjacent lanes fetch eight adjacent vectors from the same key.
// Each lane reuses its query vectors for eight different keys. The final
// partial group duplicates valid dot products but never reads padded bias.
fn wide_scores(code: &mut String, tokens: usize, lanes: usize, pitch: usize) {
    for i in 0..8 {
        write!(
            code,
            "let p{i}=kv+min(lane/8u+{}u,{tokens}u-1u)*{pitch}u;
             var z{i}=vec4<f32>(0.0);",
            i * lanes / 8
        )
        .unwrap();
    }
    code.push_str("for(var j=lane%8u;j<64u;j+=8u){let x=query[qbase+j];");
    for i in 0..8 {
        write!(code, "z{i}=fma(x,key[p{i}+j],z{i});").unwrap();
    }
    code.push('}');
    for i in 0..8 {
        write!(
            code,
            "scratch[lane+{}u]=dot(z{i},vec4<f32>(1.0));",
            i * lanes
        )
        .unwrap();
    }
    // One lane now owns the eight partial sums of one score. Read the
    // whole tree before any lane reuses scratch for the maximum.
    code.push_str(
        "workgroupBarrier();
        let base=lane*8u;
        if(lane<count){
            let x=(scratch[base]+scratch[base+4u])+(scratch[base+2u]+scratch[base+6u]);
            let y=(scratch[base+1u]+scratch[base+5u])+(scratch[base+3u]+scratch[base+7u]);
            score=(x+y)*factor+bias[mask+lane];
        }
        workgroupBarrier();",
    );
}
