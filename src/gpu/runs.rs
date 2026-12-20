//! Discover adjacent equal rows once, then reuse their projections through
//! proven row-preserving operations. No padding token or mask is assumed.
use super::{Command, Kernel};
use crate::backend::{Binary, Op, Plan, Slot, Step, attention::contiguous};

pub(super) struct Schedule {
    first: usize,
    rotary: usize,
    seed: usize,
    rows: usize,
    heads: usize,
    hidden: usize,
    tokens: usize,
    selected: Vec<usize>,
}

pub(super) fn schedule(p: &Plan) -> Option<Schedule> {
    let first = p
        .steps
        .iter()
        .position(|s| matches!(s.op, Op::MultiHeadAttention { .. }))?;
    let Op::MultiHeadAttention {
        batch,
        tokens,
        heads,
        width,
        ..
    } = p.steps[first].op
    else {
        unreachable!()
    };
    let rows = batch * tokens;
    let hidden = heads * width;
    if !(384..=4096).contains(&rows)
        || !rows.is_multiple_of(128)
        || !hidden.is_multiple_of(4)
        || hidden > 8192
        || tokens > 256
        || heads > 32
    {
        return None;
    }
    let bias = p.steps[first].src[3];
    let rotary = p.steps[..first]
        .iter()
        .rposition(|s| matches!(s.op, Op::RotaryEmbedding { .. }))?;
    let pos = p.steps[rotary].src[1];
    // The first residual after attention provides a fully materialized seed.
    // Position and bias producers must already have finished their last write.
    let seed = (first + 1..p.steps.len()).find(|&i| {
        let s = &p.steps[i];
        matches!(
            s.op,
            Op::Binary {
                kind: Binary::Add,
                ..
            }
        ) && s.len == rows * hidden
    })?;
    let root = p.steps[seed].dst;
    let last = p.producers();
    // Avoid extending lifetimes of temporary mask or position buffers across
    // the seed. Constants and returned outputs stay resident anyway.
    let live = |id: usize| {
        p.slots[id].initial.is_some()
            || p.outputs.contains(&id)
            || p.steps[seed + 1..].iter().any(|s| s.src.contains(&id))
    };
    if !live(pos)
        || !live(bias)
        || p.slots[pos].size != rows
        || p.slots[bias].size != rows * heads * tokens
        || p.slots[root].size != rows * hidden
        || [root, pos, bias]
            .iter()
            .any(|&id| last[id].is_some_and(|i| i > seed))
    {
        return None;
    }
    // Before buffer reuse each slot denotes a logical value. A nonzero
    // width proves that all rows within each run are identical in this slot.
    let mut same = vec![0; p.slots.len()];
    same[root] = hidden;
    let mut selected = Vec::new();
    for (i, s) in p.steps.iter().enumerate().skip(seed + 1) {
        let x = s.src.first().map_or(0, |&id| same[id]);
        same[s.dst] = 0;
        if x == 0 || last[s.dst] != Some(i) || s.len != p.slots[s.dst].size {
            continue;
        }
        same[s.dst] = match &s.op {
            Op::MatMul { m, k, n }
                if *m == rows
                    && *k == x
                    && s.len == rows * n
                    && *k >= 384
                    && k.is_multiple_of(32)
                    && (256..=65536).contains(n)
                    && n.is_multiple_of(64)
                    && p.slots[s.src[1]].initial.is_some() =>
            {
                selected.push(i);
                *n
            }
            Op::RmsNorm { width, .. } if x.is_multiple_of(*width) && s.len == rows * x => x,
            Op::RotaryEmbedding { heads, width, .. }
                if s.src[1] == pos && x == heads * width && s.len == rows * x =>
            {
                x
            }
            Op::Binary { shape, a, b, .. }
                if same[s.src[1]] == x
                    && s.len == rows * x
                    && contiguous(shape, a, 1)
                    && contiguous(shape, b, 1) =>
            {
                x
            }
            Op::Map(_) | Op::Unary(_) if s.len == rows * x => x,
            // Each query in the run sees the same sequence of K and V
            // positions. They need not be equal to each other.
            Op::MultiHeadAttention {
                batch: b,
                tokens: t,
                heads: h,
                width: w,
                ..
            } if (*b, *t, *h) == (batch, tokens, heads)
                && x == heads * w
                && s.src[3] == bias
                && s.len == rows * x =>
            {
                selected.push(i);
                x
            }
            _ => 0,
        };
    }
    if selected.len() < 8 {
        return None;
    }
    Some(Schedule {
        first,
        rotary,
        seed,
        rows,
        heads,
        hidden,
        tokens,
        selected,
    })
}

pub(super) fn lower<'a>(
    steps: &'a [Step],
    slots: &mut Vec<Slot>,
    schedule: Option<Schedule>,
    rotated: Vec<(usize, super::heads::Transform)>,
) -> Vec<Command<'a>> {
    let mut commands: Vec<_> = steps
        .iter()
        .map(|s| {
            let mut command = Command::new(s);
            if let Op::Conv(c) = &s.op
                && matches!(s.src.len(), 4 | 5)
            {
                command.kernel = Kernel::Gated(c, s.src.len());
            }
            command
        })
        .collect();
    for (i, layout) in rotated {
        commands[i].kernel = Kernel::Rotated(&steps[i], layout);
    }
    let Some(Schedule {
        first,
        rotary,
        seed,
        rows,
        heads,
        hidden,
        tokens,
        selected,
    }) = schedule
    else {
        return commands;
    };
    // These small buffers span the entire stack of projections. Add them
    // after reuse so they can't pin a much larger expired activation.
    let flags = slots.len();
    for size in [rows, rows + 2] {
        slots.push(Slot {
            size,
            initial: None,
        });
    }
    for i in selected {
        commands[i].src.to_mut().push(flags + 1);
        commands[i].kernel = Kernel::Compact(&steps[i]);
    }
    let inputs = [steps[seed].dst, steps[rotary].src[1], steps[first].src[3]];
    commands.splice(
        seed + 1..seed + 1,
        map(inputs, flags, rows, tokens, heads, hidden),
    );
    commands
}

pub(super) fn map(
    inputs: [usize; 3],
    flags: usize,
    rows: usize,
    tokens: usize,
    heads: usize,
    hidden: usize,
) -> [Command<'static>; 2] {
    [
        Command {
            kernel: Kernel::RowStarts {
                rows,
                tokens,
                heads,
                hidden,
            },
            src: inputs.to_vec().into(),
            dst: flags,
        },
        Command {
            kernel: Kernel::RowIndex { rows },
            src: vec![flags].into(),
            dst: flags + 1,
        },
    ]
}

// Use integer loads to distinguish all input bits, including signed zeros.
// Never merge across a sample boundary, even when the queries match.
pub(super) fn starts(
    rows: usize,
    tokens: usize,
    heads: usize,
    hidden: usize,
) -> (String, [u32; 2]) {
    let cols = hidden / 4;
    let code = format!(
        "
    @group(0) @binding(0) var<storage, read> data:array<vec4<u32>>;
    @group(0) @binding(1) var<storage, read> pos:array<u32>;
    @group(0) @binding(2) var<storage, read> bias:array<u32>;
    @group(0) @binding(3) var<storage, read_write> flags:array<u32>;
    var<workgroup> changed:atomic<u32>;
    @compute @workgroup_size(128)
    fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){{
        let row=g.x;
        let seq=row/{tokens}u;
        let query=row%{tokens}u;
        if(query==0u){{
            if(lane==0u){{flags[row]=1u;}}
            return;
        }}
        if(lane==0u){{atomicStore(&changed,u32(pos[row]!=pos[row-1u]));}}
        workgroupBarrier();
        var diff=false;
        for(var j=lane;j<{cols}u;j+=128u){{
            let i=row*{cols}u+j;
            diff=diff||any(data[i]!=data[i-{cols}u]);
        }}
        for(var j=lane;j<{heads}u*{tokens}u;j+=128u){{
            let head=seq*{heads}u+j/{tokens}u;
            let i=(head*{tokens}u+query)*{tokens}u+j%{tokens}u;
            diff=diff||bias[i]!=bias[i-{tokens}u];
        }}
        if(diff){{atomicStore(&changed,1u);}}
        workgroupBarrier();
        if(lane==0u){{flags[row]=atomicLoad(&changed);}}
    }}"
    );
    (code, [rows as u32, 1])
}

// Prefix scan once per inference. The index holds the run count, original
// row starts and an end sentinel, so every run has a half-open range.
pub(super) fn index(rows: usize) -> (String, [u32; 2]) {
    let chunk = rows / 128;
    let code = format!(
        "
    @group(0) @binding(0) var<storage, read> flags:array<u32>;
    @group(0) @binding(1) var<storage, read_write> runs:array<u32>;
    var<workgroup> sums:array<u32,128>;
    @compute @workgroup_size(128)
    fn main(@builtin(local_invocation_index) lane:u32){{
        let start=lane*{chunk}u;
        let stop=start+{chunk}u;
        var count=0u;
        for(var i=start;i<stop;i++){{count+=flags[i];}}
        for(var s=1u;s<128u;s*=2u){{
            sums[lane]=count;
            workgroupBarrier();
            if(lane>=s){{count+=sums[lane-s];}}
            workgroupBarrier();
        }}
        if(lane==127u){{runs[0]=count;runs[1u+count]={rows}u;}}
        for(var j=stop;j>start;j--){{
            let i=j-1u;
            if(flags[i]!=0u){{runs[count]=i;count--;}}
        }}
    }}"
    );
    (code, [1, 1])
}
