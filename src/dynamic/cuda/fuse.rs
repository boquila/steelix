//! Rewrite private intermediates before encoding. The device keeps
//! ordinary instructions for shape-dependent alternatives.
use super::{Command, Outlet, Program, Result, Value, encoding, ensure};
use crate::dynamic::{Data, Step, attr, reduction};

pub(super) fn encode(
    program: Program,
    values: &[Value],
    inputs: &[Outlet],
) -> Result<encoding::Encoding> {
    let mut program = program;
    fuse_squared_distances(&mut program, values)?;
    fuse_affine_snake(&mut program, values.len());
    let chains = attention_chains(&program);
    let sampling: Vec<_> = program
        .steps
        .iter()
        .enumerate()
        .filter_map(|(i, step)| farthest(step, values).map(|p| (i, p)))
        .collect();
    let (fixed, boundaries) = reusable_prefix(&program, values);
    let mut encoded = encoding::encode("CUDA", program, values, inputs)?;
    schedule_attention(&mut encoded.commands, &chains);
    // Keep the original loop body for shapes outside the tile.
    // The high bit selects a short descriptor after the output list.
    for (i, params) in sampling {
        let cmd = &mut encoded.commands[i];
        ensure!(
            encoded.code.len() < 1 << 29,
            "CUDA command buffer too large"
        );
        let at = (1 << 31) | encoded.code.len() as u32;
        encoded.code.push(cmd.stages.start);
        encoded.code.extend(params);
        cmd.stages = at..at + 1;
    }
    schedule_prefix(&mut encoded, fixed, &boundaries)?;
    for cmd in &mut encoded.commands {
        if let Some(word) = inline_releases(cmd.args[3], &encoded.code) {
            cmd.args[3] = word;
        }
    }
    Ok(encoded)
}

// The last use of each intermediate must be its only consumer. The
// device rechecks ranks and dimensions on every replay. The ordinary
// launches remain available when a different input needs them.
fn attention_chains(program: &Program) -> Vec<usize> {
    let mut chains = Vec::new();
    let mut i = 0;
    while i + 4 <= program.steps.len() {
        let [qk, mul, soft, pv] = &program.steps[i..i + 4] else {
            unreachable!()
        };
        let private = |from: &Step, to: &Step| {
            from.outputs.len() == 1
                && to.inputs[0] == from.outputs[0]
                && !to.inputs[1..].contains(&from.outputs[0])
                && to.release.contains(&from.outputs[0])
        };
        if qk.node.op == "MatMul"
            && qk.inputs.len() == 2
            && mul.node.op == "Mul"
            && mul.inputs.len() == 2
            && soft.node.op == "Softmax"
            && soft.inputs.len() == 1
            && attr(&soft.node, "axis", -1) == -1
            && pv.node.op == "MatMul"
            && pv.inputs.len() == 2
            && pv.outputs.len() == 1
            && private(qk, mul)
            && private(mul, soft)
            && private(soft, pv)
        {
            chains.push(i);
            i += 4;
        } else {
            i += 1;
        }
    }
    chains
}

fn schedule_attention(commands: &mut [Command], chains: &[usize]) {
    for &i in chains {
        // The third prepare argument is otherwise unused. The first
        // command gets the final MatMul's PC, and the next three carry
        // a marker allowing their private compute to be skipped.
        let end = commands[i + 3].args[0];
        commands[i].kernel = "attention";
        commands[i].args[2] = end;
        commands[i].stages = end..end + 1;
        for c in &mut commands[i + 1..=i + 3] {
            c.args[2] = u32::MAX;
        }
    }
}

// Reserve a third ReduceSum operand for the right side of a fused
// difference. The ordinary data and optional axes slots keep their ABI.
// Check original arities before rewriting any program, including loop bodies.
pub(super) fn fuse_squared_distances(program: &mut Program, values: &[Value]) -> Result<()> {
    let steps = &mut program.steps;
    for step in &mut *steps {
        ensure!(
            step.node.op != "ReduceSum" || step.inputs.len() <= 2,
            "unexpected ReduceSum inputs"
        );
        if let Some(body) = &mut step.body {
            fuse_squared_distances(body, values)?;
        }
    }
    let mut i = 0;
    while let Some([sub, pow, sum]) = steps.get_mut(i..i + 3) {
        // Adjacent producers are private exactly when their immediate
        // consumers release them. Program outputs never appear in release.
        if sub.node.op == "Sub"
            && pow.node.op == "Pow"
            && sum.node.op == "ReduceSum"
            && let &[a, b] = sub.inputs.as_slice()
            && let &[delta] = sub.outputs.as_slice()
            && let &[x, power] = pow.inputs.as_slice()
            && let &[square] = pow.outputs.as_slice()
            && x == delta
            && pow.release == [delta]
            && values[power].shape.is_empty()
            && matches!(&values[power].data, Data::F(v) if v.as_slice() == [2.])
            && sum.inputs.first() == Some(&square)
            && sum.inputs.get(1) != Some(&square)
            && sum.release.contains(&square)
        {
            let axes = sum.inputs.get(1).copied().unwrap_or(0);
            sum.inputs = vec![a, axes, b];
            sum.release.retain(|&slot| slot != square);
            sum.release.append(&mut sub.release);
            steps.drain(i..i + 2);
        }
        i += 1;
    }
    Ok(())
}

// Recognize a maximin sampling loop by tracing its four returns. The device
// checks the carried shapes and the two invariant tensors on each invocation.
// Constants and captures may have other users. Every executable step inside
// the loop must be accounted for, even an unused step that could report errors.
pub(super) fn farthest(step: &Step, values: &[Value]) -> Option<[u32; 3]> {
    fn take<const N: usize>(todo: &mut Vec<&Step>, slot: usize, op: &str) -> Option<[usize; N]> {
        let i = todo
            .iter()
            .position(|s| s.outputs == [slot] && s.node.op == op)?;
        let s = todo[i];
        let n = &s.node;
        let only = |keys: &[&str]| {
            n.attrs.iter().enumerate().all(|(i, a)| {
                keys.contains(&a.name.as_str()) && !n.attrs[..i].iter().any(|b| b.name == a.name)
            })
        };
        let axis = attr(n, "axis", 0);
        let valid = match op {
            "ScatterElements" => {
                only(&["axis", "reduction"]) && matches!(axis, 0 | -1) && reduction(n) == b"none"
            }
            "Gather" => only(&["axis"]) && matches!(axis, 0 | -2),
            "Cast" => only(&["to"]) && attr(n, "to", 0) == 7,
            "ConstantOfShape" => only(&["value"]),
            "Reshape" => only(&["allowzero"]) && attr(n, "allowzero", 0) == 0,
            "ReduceSum" => {
                only(&["keepdims", "noop_with_empty_axes"])
                    && attr(n, "keepdims", 1) == 0
                    && matches!(attr(n, "noop_with_empty_axes", 0), 0 | 1)
            }
            "ArgMax" => {
                only(&["axis", "keepdims", "select_last_index"])
                    && matches!(axis, 0 | -1)
                    && attr(n, "keepdims", 1) == 0
                    && attr(n, "select_last_index", 0) == 0
            }
            _ => n.attrs.is_empty(),
        };
        if !valid || s.body.is_some() || s.kernel.row.is_some() || s.kernel.conv.is_some() {
            return None;
        }
        let inputs = s.inputs.as_slice().try_into().ok()?;
        todo.swap_remove(i);
        Some(inputs)
    }

    if step.node.op != "Loop"
        || step.inputs.len() != 5
        || step.outputs.len() != 3
        || step.node.attrs.len() > 1
        || step.node.attrs.iter().any(|a| a.name != "body")
    {
        return None;
    }
    let body = step.body.as_ref()?;
    let [iteration, condition, indices, current, minimum]: [usize; 5] =
        body.inputs.as_slice().try_into().ok()?;
    let [again, list, next, updated]: [usize; 4] = body.outputs.as_slice().try_into().ok()?;
    let mut todo: Vec<_> = body.steps.iter().collect();
    let constant = |id: usize| {
        let v = values.get(id)?;
        (!matches!(v.data, Data::Missing)).then_some(v)
    };
    let invariant = |id| {
        id != 0 && id < values.len() && (body.captures.contains(&id) || constant(id).is_some())
    };
    let integer = |id| {
        let v = constant(id)?;
        (v.shape.as_slice() == [1]).then_some(v.int().ok()?)
    };

    // At loop entry the condition is true, even for a counted loop.
    let [again] = take(&mut todo, again, "Identity").unwrap_or([again]);
    if again != condition {
        let v = constant(again)?;
        if !v.shape.is_empty() || !v.condition().ok()? {
            return None;
        }
    }
    let [prior, squared] = take::<2>(&mut todo, updated, "Min")?;
    let [points, axes, center] = take::<3>(&mut todo, squared, "ReduceSum")?;
    if prior != minimum
        || !invariant(points)
        || !matches!(integer(axes)?, 1 | -1)
        || take::<2>(&mut todo, center, "Gather")? != [points, current]
    {
        return None;
    }

    // Scatter the current index before choosing its successor. Scalar
    // indices and updates each become a single-element vector.
    let [base, position, item] = take::<3>(&mut todo, list, "ScatterElements")?;
    let vector = |todo: &mut Vec<&Step>, id| {
        if let Some([source, dims]) = take::<2>(todo, id, "Reshape") {
            matches!(integer(dims)?, 1 | -1).then_some(source)
        } else {
            let [source, axes] = take::<2>(todo, id, "Unsqueeze")?;
            matches!(integer(axes)?, 0 | -1).then_some(source)
        }
    };
    if base != indices || vector(&mut todo, item)? != current {
        return None;
    }
    let mut index = vector(&mut todo, position)?;
    if let Some([zeros, offset]) = take::<2>(&mut todo, index, "Add") {
        let [dims, fill] = take::<2>(&mut todo, zeros, "ConstantOfShape")?;
        if integer(fill)? != 0 || take::<1>(&mut todo, dims, "Shape")? != [current] {
            return None;
        }
        index = offset;
    }
    let [source] = take(&mut todo, index, "Cast").unwrap_or([index]);
    if source != iteration {
        return None;
    }

    // The mask affects only selection. The unmasked minimum is carried.
    let [mut scores] = take::<1>(&mut todo, next, "ArgMax")?;
    if let Some([source, dims]) = take::<2>(&mut todo, scores, "Reshape") {
        if integer(dims)? != -1 {
            return None;
        }
        scores = source;
    }
    let (mask, sentinel) = if scores == updated {
        (0, 0.0f32)
    } else {
        let [mask, yes, no] = take::<3>(&mut todo, scores, "Where")?;
        if !invariant(mask) || yes != updated {
            return None;
        }
        let neg = take::<1>(&mut todo, no, "Neg");
        let [mut fill] = neg.unwrap_or([no]);
        if let Some([dims, value]) = take::<2>(&mut todo, fill, "ConstantOfShape") {
            if take::<1>(&mut todo, dims, "Shape")? != [updated] {
                return None;
            }
            fill = value;
        }
        let v = constant(fill)?;
        let &[x] = v.floats().ok()? else { return None };
        if !matches!(v.shape.as_slice(), [] | [1]) || x.is_nan() {
            return None;
        }
        (mask, if neg.is_some() { -x } else { x })
    };
    todo.is_empty().then_some([
        u32::try_from(points).ok()?,
        u32::try_from(mask).ok()?,
        sentinel.to_bits(),
    ])
}

// The session fixes input shapes, but each replay may change any input value.
// Follow values as well as shapes: a shape instruction produces fixed data
// even on a changing feed. Evaluators still run, including their error checks.
pub(super) fn reusable_prefix(
    program: &Program,
    values: &[Value],
) -> (usize, Vec<(usize, Vec<u32>)>) {
    let mut fixed: Vec<_> = values
        .iter()
        .map(|v| !matches!(v.data, Data::Missing))
        .collect();
    let mut len = 0;
    for step in &program.steps {
        let known = |id: usize| id == 0 || fixed[id];
        let arg = |j: usize| step.inputs.get(j).is_none_or(|&id| known(id));
        let op = step.node.op.as_str();
        let constant = op == "Shape" || step.inputs.iter().copied().all(known);
        // Only operands whose payload is inspected by device preparation
        // need to be fixed. Absent optional operands use slot zero.
        let reusable = match op {
            "Reshape" | "Squeeze" | "Unsqueeze" | "Expand" | "Split" | "Tile" | "STFT"
            | "ReduceSum" | "ReduceMin" | "ReduceMax" | "ReduceMean" | "ReduceL2" => arg(1),
            "ConstantOfShape" => arg(0),
            "Slice" => (1..=4).all(arg),
            "Pad" => arg(1) && arg(3),
            "Range" => constant,
            "Resize" if step.inputs.get(3).is_some_and(|&id| id != 0) => arg(3),
            "Resize" => arg(2),
            // Shape also writes its dimensions and must rematerialize them
            // in instruction order. Other preparations here only set metadata.
            "Shape" | "MatMul" | "Gemm" | "LayerNormalization" | "BatchNormalization"
            | "ArgMax" | "Softmax" | "Add" | "And" | "Cast" | "Clip" | "Concat" | "Cos" | "Div"
            | "Equal" | "Erf" | "Flatten" | "Floor" | "Gather" | "GatherElements" | "Greater"
            | "GreaterOrEqual" | "Identity" | "LeakyRelu" | "Less" | "LessOrEqual" | "Max"
            | "Min" | "Mod" | "Mul" | "Neg" | "Not" | "Or" | "Pow" | "Relu" | "Sigmoid" | "Sin"
            | "Sub" | "Transpose" | "Trilu" | "Where" | "Atan" | "Exp" | "Round" | "Sqrt"
            | "Tanh" | "LSTM" | "Conv" | "ConvTranspose" | "Snake" => true,
            "TopK" | "CumSum" => arg(1),
            "ScatterElements" | "ScatterND" => true,
            // These operators always run their ordinary allocation path.
            // The downstream plan is conditional on the new output count.
            "Unique" | "NonZero" => true,
            // Loop bodies and any new operator
            // require an explicit review of their preparation side effects.
            _ => false,
        };
        if !reusable || step.body.is_some() {
            break;
        }
        for &slot in &step.outputs {
            fixed[slot] = constant;
        }
        len += 1;
    }
    let guard = |s: &Step| matches!(s.node.op.as_str(), "Unique" | "NonZero");
    while len > 0 && guard(&program.steps[len - 1]) {
        len -= 1;
    }
    // A compacting index operation evaluates new values and allocates from
    // the real free list. Recover that list just before it, and again where
    // the remaining graph resumes ordinary dynamic execution.
    let mut live = std::collections::BTreeSet::new();
    let mut boundaries = Vec::new();
    let mut used = 1usize;
    for (i, step) in program.steps[..len].iter().enumerate() {
        // begin() retires the preceding step. The current final readers
        // are still live. Include every alias in the snapshot.
        if i != 0 {
            for id in &program.steps[i - 1].release {
                live.remove(id);
            }
        }
        live.extend(step.outputs.iter().copied());
        if !guard(step) && (i + 1 == len || guard(&program.steps[i + 1])) {
            // At most one more free span than live allocations. Bound the
            // entire plan even on graphs with many alternating compactions.
            used += 3 + 4 * live.len();
            if used > 7 * values.len() {
                return (0, vec![]);
            }
            boundaries.push((i, live.iter().map(|&id| id as u32).collect()));
        }
    }
    (len, boundaries)
}

// Most commands store their task slot directly. Bit 29 indicates
// a descriptor in the program for a checkpoint or a fused operation.
fn schedule_prefix(
    encoded: &mut encoding::Encoding,
    fixed: usize,
    boundaries: &[(usize, Vec<u32>)],
) -> Result<()> {
    let slots = (encoded.state.len() - 4) / 12;
    if fixed < 32 || fixed >= slots {
        return Ok(());
    }
    let mut offset = slots + 1;
    let mut checkpoints = boundaries.iter().peekable();
    for (i, c) in encoded.commands[..fixed].iter_mut().enumerate() {
        // Unique and NonZero execute their normal stages. Only they have
        // a global scan at stage 15.
        if c.kernel == "sort_index" && c.stages.contains(&15) {
            continue;
        }
        let task = i as u32 + 2;
        let checkpoint = checkpoints.next_if(|(end, _)| *end == i);
        if checkpoint.is_none() && c.args[2] == 0 {
            c.args[2] = (1 << 30) | task;
            continue;
        }
        ensure!(
            encoded.code.len() < 1 << 29,
            "CUDA command buffer too large"
        );
        let at = encoded.code.len() as u32;
        encoded.code.extend([task, c.args[2]]);
        if let Some((_, live)) = checkpoint {
            let last = if i + 1 == fixed { 1 << 31 } else { 0 };
            encoded
                .code
                .extend([offset as u32 | last, live.len() as u32]);
            encoded.code.extend_from_slice(live);
            offset += 3 + 4 * live.len();
        } else {
            encoded.code.push(0);
        }
        c.args[2] = (1 << 30) | (1 << 29) | at;
    }
    Ok(())
}

// A channel-wise affine transform before a periodic activation can share
// one traversal, including when several independent branches interleave.
// Both temporary values must be private. Keep input order and rounding.
pub(super) fn fuse_affine_snake(program: &mut Program, slots: usize) {
    use crate::dynamic::math::RowOp;
    if !program
        .steps
        .iter()
        .any(|s| matches!(s.kernel.row, Some(RowOp::Snake)))
    {
        return;
    }
    let mut producer = vec![usize::MAX; slots];
    let mut readers = vec![0usize; slots];
    for (i, s) in program.steps.iter().enumerate() {
        for &id in s.reads() {
            readers[id] += 1;
        }
        if let &[out] = s.outputs.as_slice() {
            producer[out] = i;
        }
    }
    let mut remove = vec![false; slots];
    let mut moved = vec![0; slots];
    for i in 0..program.steps.len() {
        let (earlier, rest) = program.steps.split_at_mut(i);
        let snake = &mut rest[0];
        let source = |id: usize, op: &str| {
            earlier
                .get(producer[id])
                .filter(|s| readers[id] == 1 && s.node.op == op && s.kernel.row.is_none())
        };
        if matches!(snake.kernel.row, Some(RowOp::Snake))
            && let &[sum, f, gain] = snake.inputs.as_slice()
            && let Some(add) = source(sum, "Add")
            && let &[product, bias] = add.inputs.as_slice()
            && let Some(mul) = source(product, "Mul")
            && let &[a, x] = mul.inputs.as_slice()
            && snake.release.contains(&sum)
            && add.release.contains(&product)
        {
            snake.inputs = vec![a, x, bias, f, gain];
            remove[sum] = true;
            remove[product] = true;
            for id in [a, x, bias] {
                moved[id] = i;
            }
        }
    }
    // A branch that originally consumed an operand earlier may become
    // its last reader. Defer that release, including shared operands.
    for i in 0..program.steps.len() {
        let (head, tail) = program.steps.split_at_mut(i + 1);
        head[i].release.retain(|&id| {
            if remove[id] {
                return false;
            }
            if moved[id] > i {
                tail[moved[id] - i - 1].release.push(id);
                return false;
            }
            true
        });
    }
    program
        .steps
        .retain(|s| !matches!(s.outputs.as_slice(), &[id] if remove[id]));
}

// PCs use fewer than 29 bits. The high bit marks up to two 15-bit
// release slots, with zero padding. Keep prev == 0 for arena reset.
// Loop bodies still use the original release lists in the instruction stream.
pub(super) fn inline_releases(prev: u32, code: &[u32]) -> Option<u32> {
    let words = code.get(prev.checked_sub(1)? as usize..)?;
    let [_, inputs, outputs, count @ 0..=2, ..] = words else {
        return None;
    };
    // encoding::instruction writes a 23-word header followed by slot lists.
    let first = 23u32.checked_add(*inputs)?.checked_add(*outputs)?;
    let ids = words.get(first as usize..)?.get(..*count as usize)?;
    let mut word = 1 << 31;
    for (i, &id) in ids.iter().enumerate() {
        if !(1..=0x7fff).contains(&id) {
            return None;
        }
        word |= id << (15 * i);
    }
    Some(word)
}
