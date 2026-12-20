use std::fmt::Write;

pub(super) fn rms(width: usize, epsilon: f32, len: usize) -> (String, [u32; 2]) {
    let rows = len / width;
    let gx = rows.min(65535);
    let (ty, cols, square) = if width.is_multiple_of(4) {
        ("vec4<f32>", width / 4, "dot(x,x)")
    } else {
        ("f32", width, "x*x")
    };
    let code = format!(
        "
    @group(0) @binding(0) var<storage,read> a:array<{ty}>;
    @group(0) @binding(1) var<storage,read> scale:array<{ty}>;
    @group(0) @binding(2) var<storage,read_write> dst:array<{ty}>;
    var<workgroup> scratch:array<f32,64>;
    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let row=g.x+g.y*{gx}u;
        if(row>={rows}u){{return;}}
        let base=row*{cols}u;
        var sum=0.0;
        for(var j=lane;j<{cols}u;j+=64u){{
            let x=a[base+j];sum+={square};
        }}
        scratch[lane]=sum;
        workgroupBarrier();
        for(var s=32u;s>0u;s/=2u){{
            if(lane<s){{scratch[lane]+=scratch[lane+s];}}
            workgroupBarrier();
        }}
        let inv=inverseSqrt(scratch[0]/{width}.0+bitcast<f32>({}u));
        for(var j=lane;j<{cols}u;j+=64u){{
            dst[base+j]=a[base+j]*inv*scale[j];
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
    batch: usize,
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    scale: f32,
    compact: bool,
) -> (String, [u32; 2]) {
    let (ty, cols, sum) = if width.is_multiple_of(4) {
        ("vec4<f32>", width / 4, "dot(acc,vec4<f32>(1.0))")
    } else {
        ("f32", width, "acc")
    };
    let lanes = if tokens <= 64 { 64 } else { 128 };
    let strips = cols.div_ceil(lanes);
    let groups = batch * tokens * heads * strips;
    let gx = groups.min(65535);
    let wide = width == 256 && tokens <= lanes;
    // At most (8 + 1) * 128 floats = 4.5 KiB of workgroup storage.
    let scratch = if wide { lanes * 8 } else { lanes };
    let repeats = heads / kv_heads;
    let pitch = kv_heads * cols;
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
                    dst[(i*{heads}u+head)*{cols}u+col]=out;
                }}"
            ),
        )
    } else {
        (
            "",
            4,
            format!("let row=tile/{strips}u;"),
            "dst[qbase+col]=out;".to_owned(),
        )
    };
    let mut code = format!(
        "
    @group(0) @binding(0) var<storage,read> query:array<{ty}>;
    @group(0) @binding(1) var<storage,read> key:array<{ty}>;
    @group(0) @binding(2) var<storage,read> value:array<{ty}>;
    @group(0) @binding(3) var<storage,read> bias:array<f32>;
    {map}
    @group(0) @binding({output}) var<storage,read_write> dst:array<{ty}>;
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
        let kv=(b*{tokens}u*{kv_heads}u+head/{repeats}u)*{cols}u;
        let mask=((b*{heads}u+head)*{tokens}u+t)*{tokens}u;
        let factor=bitcast<f32>({}u);
        var peak=bitcast<f32>(0xff7fffffu);
        var norm=0.0;
        var out={ty}(0.0);
        for(var start=0u;start<{tokens}u;start+={lanes}u){{
            let count=min({tokens}u-start,{lanes}u);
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
                score={sum}*factor+bias[mask+start+lane];
            }}"
        )
        .unwrap();
    }
    let half = lanes / 2;
    write!(
        code,
        "scratch[lane]=score;
        workgroupBarrier();
        for(var s={half}u;s>0u;s/=2u){{
            if(lane<s){{scratch[lane]=max(scratch[lane],scratch[lane+s]);}}
            workgroupBarrier();
        }}
        let next=max(peak,scratch[0]);
        let rescale=exp(peak-next);
        peak=next;
        let e=select(0.0,exp(score-peak),lane<count);
        workgroupBarrier();
        scratch[lane]=e;
        workgroupBarrier();
        for(var s={half}u;s>0u;s/=2u){{
            if(lane<s){{scratch[lane]+=scratch[lane+s];}}
            workgroupBarrier();
        }}
        let prior=norm*rescale;
        norm=prior+scratch[0];
        let denom=select(1.0,norm,norm>0.0);
        weights[lane]=e/denom;
        workgroupBarrier();
        if(col<{cols}u){{
            out*=prior/denom;
            let base=kv+start*{pitch}u+col;
            var j=0u;
            for(;j+4u<=count;j+=4u){{"
    )
    .unwrap();
    for i in 0..4 {
        write!(
            code,
            "out=fma({ty}(weights[j+{i}u]),value[base+(j+{i}u)*{pitch}u],out);"
        )
        .unwrap();
    }
    write!(
        code,
        "}}
            for(;j<count;j++){{out=fma({ty}(weights[j]),value[base+j*{pitch}u],out);}}
        }}
        workgroupBarrier();
    }}
    if(col<{cols}u){{{store}}}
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
    code.push_str(
        "workgroupBarrier();
        for(var s=4u;s>0u;s/=2u){
            if(lane%8u<s){",
    );
    for i in 0..8 {
        write!(
            code,
            "{{let j=lane+{}u;scratch[j]+=scratch[j+s];}}",
            i * lanes
        )
        .unwrap();
    }
    code.push_str(
        "}workgroupBarrier();}
        if(lane<count){score=scratch[lane*8u]*factor+bias[mask+lane];}
        workgroupBarrier();",
    );
}
