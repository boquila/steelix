//! Device-independent dynamic graph encoding. All offsets are 32-bit
//! words except the destination byte offset returned for each upload.
use super::*;

// The order defines the index, math and elementwise ranges in dispatch.wgsl.
#[rustfmt::skip]
pub(super) const OPS: &[&str] = &[
    "Unique", "ScatterElements", "ScatterND", "CumSum", "NonZero", "TopK", "MatMul",
    "Gemm", "LayerNormalization", "BatchNormalization", "ReduceSum", "ReduceMin", "ReduceMax",
    "ReduceL2", "ReduceMean", "ArgMax", "Softmax", "Add", "And",
    "Cast", "Clip", "Concat", "ConstantOfShape", "Cos", "Div",
    "Equal", "Erf", "Expand", "Flatten", "Floor", "Gather",
    "GatherElements", "Greater", "GreaterOrEqual", "Identity", "LeakyRelu", "Less",
    "LessOrEqual", "Max", "Min", "Mod", "Mul", "Neg",
    "Not", "Or", "Pad", "Pow", "Range", "Relu",
    "Reshape", "Shape", "Sigmoid", "Sin", "Slice", "Split",
    "Squeeze", "Sub", "Tile", "Transpose", "Trilu", "Unsqueeze",
    "Where", "Loop", "Atan", "Exp", "Round", "Sqrt", "Tanh", "LSTM", "Conv", "ConvTranspose", "STFT", "Resize", "Snake",
];

fn attributes(step: &Step) -> Result<[u32; 19]> {
    let node = &step.node;
    let get = |key: &str, default| -> Result<u32> {
        Ok(
            i32::try_from(attr(node, key, default)).with_context(|| format!("invalid {key}"))?
                as u32,
        )
    };
    let flag = |key: &str, default| -> Result<u32> {
        let value = get(key, default)?;
        ensure!(value <= 1, "invalid {key} flag");
        Ok(value)
    };
    let mut a = [0; 19];
    let op = node.op.as_str();
    if let Some(math::RowOp::Standardize(axis, epsilon)) = step.kernel.row {
        a[0] = axis as u32;
        a[5] = epsilon.to_bits();
        return Ok(a);
    }
    if let Some(c) = &step.kernel.conv {
        a[..8].copy_from_slice(&[
            c.groups as u32,
            c.kernel as u32,
            c.stride as u32,
            c.dilation as u32,
            c.pad as u32,
            c.pitch as u32,
            c.crop as u32,
            c.delta as u32,
        ]);
        return Ok(a);
    }
    if op == "LSTM" {
        a[0] = lstm::direction(node)?;
        return Ok(a);
    }
    if op == "STFT" {
        a[0] = flag("onesided", 1)?;
        return Ok(a);
    }
    if op == "Resize" {
        a[0] = node.resize_mode(false)? as u32;
        return Ok(a);
    }
    ensure!(
        get("training_mode", 0)? == 0 && get("stash_type", 1)? == 1,
        "unsupported {op} attributes"
    );
    a[0] = get(
        "axis",
        match op {
            "LayerNormalization" | "Softmax" | "TopK" => -1,
            "Flatten" => 1,
            _ => 0,
        },
    )?;
    a[1] = flag("keepdims", 1)?;
    a[2] = get("to", 0)?;
    a[3] = match reduction(node) {
        b"none" => 0,
        b"min" => 1,
        b"max" => 2,
        b"add" => 3,
        b"mul" => 4,
        _ => bail!("unsupported scatter reduction"),
    };
    a[4] = flag("largest", 1)?;
    a[5] = float_attr(node, "epsilon", 1e-5).to_bits();
    a[6] = float_attr(node, "alpha", 0.01).to_bits();
    for (i, key) in [
        "exclusive",
        "reverse",
        "select_last_index",
        "upper",
        "allowzero",
        "noop_with_empty_axes",
        "fmod",
        "sorted",
    ]
    .iter()
    .enumerate()
    {
        a[7] |= flag(key, i64::from(matches!(*key, "upper" | "sorted")))? << i;
    }
    if node.attrs.iter().any(|a| a.name == "axis") {
        a[7] |= 256;
    }
    if op == "Pad" {
        a[7] |= match node.string("mode", b"constant") {
            b"constant" => 0,
            b"reflect" => 512,
            _ => bail!("unsupported padding mode"),
        };
    }
    // Clamp Shape bounds before packing ONNX's signed 64-bit sentinels.
    a[8] = attr(node, "start", 0).clamp(-8, 8) as u32;
    a[9] = attr(node, "end", 8).clamp(-8, 8) as u32;
    if let Some(list) = node
        .attrs
        .iter()
        .find(|a| matches!(a.name.as_str(), "perm" | "axes" | "split"))
    {
        ensure!(list.ints.len() <= 8, "too many axes");
        a[10] = list.ints.len() as u32;
        // An omitted permutation reverses axes. An empty one requires a scalar.
        if op == "Transpose" && list.name == "perm" && list.ints.is_empty() {
            a[7] |= 1 << 10;
        }
        for (out, &v) in a[11..].iter_mut().zip(&list.ints) {
            *out = i32::try_from(v).context("invalid axis or split size")? as u32;
        }
    }
    Ok(a)
}

pub(super) struct Command {
    pub(super) args: [u32; 4],
    pub(super) kernel: &'static str,
    pub(super) stages: std::ops::Range<u32>,
}

pub(super) fn operator(step: &Step) -> &str {
    match step.kernel.row {
        Some(math::RowOp::Standardize(..)) => "LayerNormalization",
        Some(math::RowOp::Snake) => "Snake",
        None => step.node.op.as_str(),
    }
}

pub(super) fn instruction(
    backend: &str,
    code: &mut Vec<u32>,
    step: &Step,
    previous: u32,
) -> Result<Command> {
    let op = operator(step);
    let id = OPS
        .iter()
        .position(|&s| s == op)
        .with_context(|| format!("unsupported {backend} operation {op}"))? as u32;
    let pc = code.len() as u32;
    let n = step.inputs.len();
    let m = step.outputs.len();
    ensure!(
        match op {
            "TopK" => m == 2,
            "Unique" => m <= 4,
            "LSTM" => m <= 3,
            "LayerNormalization" => m == 1 && (n >= 2 || step.kernel.row.is_some()),
            "Snake" => m == 1 && step.kernel.row.is_some(),
            "Loop" | "Split" => true,
            _ => m == 1,
        },
        "invalid output count for {op}"
    );
    // Opcode, arity, release count, 19 attributes, then input/output/release slots.
    code.extend([id, n as u32, m as u32, step.release.len() as u32]);
    code.extend(attributes(step)?);
    fn ids(v: &[usize]) -> impl Iterator<Item = u32> {
        v.iter().map(|&i| i as u32)
    }
    for v in [&step.inputs, &step.outputs, &step.release] {
        code.extend(ids(v));
    }
    let (kernel, stages) = match op {
        "Gemm" | "MatMul" => ("tiled", 0..1),
        "Conv" | "ConvTranspose" => ("convolve", 0..1),
        "LSTM" => ("recur", 0..1),
        "STFT" => ("spectrum", 0..1),
        "Resize" => ("resize", 0..1),
        "Softmax" | "LayerNormalization" => ("normalize", 0..1),
        "Unique" => ("sort_index", 0..17),
        "NonZero" => ("sort_index", 13..17),
        "TopK" => ("sort_index", 0..14),
        "ScatterElements" | "ScatterND" => ("sort_index", 1..4),
        "Identity" | "Shape" | "Flatten" | "Reshape" | "Unsqueeze" | "Squeeze" => ("", 0..0),
        "Loop" => {
            let body = step.body.as_ref().context("missing loop body")?;
            ensure!(!body.steps.is_empty(), "empty {backend} loop body");
            code.extend(ids(&body.inputs));
            code.extend(ids(&body.outputs));
            for s in &body.steps {
                ensure!(
                    !matches!(
                        s.node.op.as_str(),
                        "Loop"
                            | "Conv"
                            | "ConvTranspose"
                            | "LSTM"
                            | "STFT"
                            | "Resize"
                            | "LayerNormalization"
                            | "Softmax"
                            | "TopK"
                            | "Unique"
                            | "NonZero"
                    ),
                    "unsupported {backend} loop operation {}",
                    s.node.op
                );
                instruction(backend, code, s, 0)?;
            }
            (
                "iterate",
                body.steps.len() as u32..body.steps.len() as u32 + 1,
            )
        }
        _ => ("compute", 0..1),
    };
    Ok(Command {
        args: [pc, id, 0, previous],
        kernel,
        stages,
    })
}

fn words(v: &Value) -> usize {
    v.len()
        * if matches!(v.data, Data::I(_) | Data::D(_)) {
            2
        } else {
            1
        }
}

// State begins with error, heap, free-list head and task count. Each
// tensor then has base, length, rank, kind and eight dimensions.
pub(super) struct Encoding {
    pub(super) commands: Vec<Command>,
    pub(super) publish: [u32; 4],
    pub(super) code: Vec<u32>,
    pub(super) state: Vec<u32>,
    pub(super) input_len: usize,
    #[cfg(any(not(target_family = "wasm"), test))]
    pub(super) weight_words: usize,
    pub(super) heap: usize,
}

pub(super) fn encode(
    backend: &str,
    program: Program,
    values: &[Value],
    inputs: &[Outlet],
) -> Result<Encoding> {
    let mut commands = Vec::new();
    let mut code = Vec::new();
    let mut previous = 0;
    for step in &program.steps {
        let c = instruction(backend, &mut code, step, previous)?;
        previous = c.args[0] + 1;
        commands.push(c);
    }
    let publish = [code.len() as u32, program.outputs.len() as u32, 0, 0];
    code.extend(program.outputs.iter().map(|&i| i as u32));
    let mut state = vec![0u32; 4 + 12 * values.len()];
    let mut input_len = 0;
    for (&slot, input) in program.inputs.iter().zip(inputs) {
        let t = &mut state[4 + 12 * slot..][..12];
        t[0] = input_len as u32;
        t[1] = size(input.shape())? as u32;
        t[2] = input.shape().len() as u32;
        t[3] = if input.is_i64() { 7 } else { 1 };
        for (d, &v) in t[4..].iter_mut().zip(input.shape()) {
            *d = v as u32;
        }
        input_len += input_words(input);
    }
    drop(program);
    let weight_words: usize = values.iter().map(words).sum();
    let heap = (input_len + weight_words).next_multiple_of(4);
    Ok(Encoding {
        commands,
        publish,
        code,
        state,
        input_len,
        #[cfg(any(not(target_family = "wasm"), test))]
        weight_words,
        heap,
    })
}

impl Encoding {
    // Drain before uploading state. Constants fill their descriptors as
    // they are consumed, releasing each source after its transfer.
    pub(super) fn constants(
        &mut self,
        values: Vec<Value>,
    ) -> Result<impl Iterator<Item = (u64, Data)>> {
        self.state[1] = self.heap.try_into()?;
        let mut offset = self.input_len;
        let constants = values
            .into_iter()
            .zip(self.state[4..].as_chunks_mut::<12>().0)
            .filter_map(move |(v, t)| {
                t[3] = match &v.data {
                    Data::Missing => return None,
                    Data::F(_) => 1,
                    Data::I(_) => 7,
                    Data::B(_) => 9,
                    Data::D(_) => 11,
                };
                t[0] = offset as u32;
                t[1] = v.len() as u32;
                t[2] = v.shape.len() as u32;
                for (d, &v) in t[4..].iter_mut().zip(&v.shape) {
                    *d = v as u32;
                }
                let start = offset as u64 * 4;
                offset += words(&v);
                Some((start, v.data))
            });
        Ok(constants)
    }
}

pub(super) fn unpack<'a>(data: &'a Data, flags: &'a mut Vec<u32>) -> Result<&'a [u8]> {
    Ok(match data {
        Data::F(a) => bytemuck::cast_slice(a),
        Data::I(a) => bytemuck::cast_slice(a),
        Data::D(a) => bytemuck::cast_slice(a),
        Data::B(a) => {
            flags.clear();
            flags.extend(a.iter().map(|&b| u32::from(b)));
            bytemuck::cast_slice(flags)
        }
        Data::Missing => unreachable!(),
    })
}

pub(super) fn status(
    backend: &str,
    commands: &[Command],
    ports: &[Port],
    words: &[u32],
    outputs: &mut [Tensor],
) -> Result<u32> {
    decode(backend, commands, ports, words, outputs, |out, range| {
        out.typed = OutputData::Float;
        out.data
            .extend_from_slice(bytemuck::cast_slice(&words[range]));
    })
}

pub(super) fn decode(
    backend: &str,
    commands: &[Command],
    ports: &[Port],
    mut words: &[u32],
    outputs: &mut [Tensor],
    float: impl Fn(&mut Tensor, std::ops::Range<usize>),
) -> Result<u32> {
    let total = words.len();
    ensure!(!words.is_empty(), "missing {backend} status");
    if words[0] >= 1 << 29 {
        return Ok(words[0]);
    }
    if words[0] != 0 {
        let pc = words[0] - 1;
        let cmd = commands
            .iter()
            .rev()
            .find(|c| c.args[0] <= pc)
            .context("invalid program counter")?;
        bail!(
            "{backend} {} at {} failed (word {pc})",
            OPS[cmd.args[1] as usize],
            cmd.args[0]
        );
    }
    words = &words[1..];
    ensure!(
        outputs.len() == ports.len(),
        "invalid {backend} output count"
    );
    for (out, port) in outputs.iter_mut().zip(ports) {
        ensure!(words.len() >= 11, "missing {backend} output header");
        let (kind, rank, len) = (words[0], words[1] as usize, words[2] as usize);
        let width = if kind == 1 { 1 } else { 2 };
        ensure!(
            rank <= 8 && len <= (words.len() - 11) / width,
            "invalid {backend} output extent"
        );
        out.shape.clear();
        out.shape
            .extend(words[3..3 + rank].iter().map(|&d| d as usize));
        ensure!(
            port.accepts(&out.shape)
                && size(&out.shape)? == len
                && ElementType::try_from(kind as i32)? == port.ty,
            "invalid {backend} output {}",
            port.name
        );
        words = &words[11..];
        out.data.clear();
        if kind == 1 {
            let start = total - words.len();
            float(out, start..start + len);
            words = &words[len..];
        } else {
            if !matches!(out.typed, OutputData::Int64(_)) {
                out.typed = OutputData::Int64(Vec::new());
            }
            let OutputData::Int64(v) = &mut out.typed else {
                unreachable!()
            };
            v.clear();
            v.extend(
                words[..2 * len]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| i64::from(p[0]) | (i64::from(p[1]) << 32)),
            );
            out.data.extend(v.iter().map(|&i| i as f32));
            words = &words[2 * len..];
        }
    }
    Ok(0)
}

#[test]
fn dynamic_status_reuses_float_and_integer_output_storage() -> Result<()> {
    let ports = [
        Port {
            name: "x".into(),
            ty: ElementType::Float32,
            dims: vec![None],
        },
        Port {
            name: "ids".into(),
            ty: ElementType::Int64,
            dims: vec![Some(1), None],
        },
    ];
    let mut out = ports
        .each_ref()
        .map(|p| Tensor::buffer(&Outlet::typed(p.name.clone(), p.shape(), p.ty)));
    let mut warm = None;
    for (pass, n) in [17usize, 1, 0, 9, 17].into_iter().enumerate() {
        let mut words = [0u32; 1 + 22 + 3 * 17];
        let second = 12 + n;
        let end = second + 11 + 2 * n;
        let count = n as u32;
        words[1..5].copy_from_slice(&[1, 1, count, count]);
        words[second..second + 5].copy_from_slice(&[7, 2, count, 1, count]);
        let id = |i: usize| {
            let offset = (100 * pass + i) as i64;
            if i.is_multiple_of(2) {
                i64::MIN + offset
            } else {
                i64::MAX - offset
            }
        };
        for i in 0..n {
            words[12 + i] = ((pass + i) as f32).to_bits();
            let j = second + 11 + 2 * i;
            words[j] = id(i) as u32;
            words[j + 1] = (id(i) >> 32) as u32;
        }
        if pass == 1 {
            // A truncated second result must not poison the next valid one.
            assert!(status("GPU", &[], &ports, &words[..end - 1], &mut out).is_err());
        }
        assert_eq!(status("GPU", &[], &ports, &words[..end], &mut out)?, 0);
        assert_eq!(out[0].shape(), [n]);
        assert_eq!(out[1].shape(), [1, n]);
        assert!(
            out[0]
                .as_slice()
                .iter()
                .copied()
                .eq((0..n).map(|i| (pass + i) as f32))
        );
        let OutputData::Int64(ids) = &out[1].typed else {
            panic!("missing INT64 values")
        };
        assert!(ids.iter().copied().eq((0..n).map(id)));
        assert!(
            out[1]
                .as_slice()
                .iter()
                .copied()
                .eq(ids.iter().map(|&v| v as f32))
        );
        let storage = (
            out.each_ref()
                .map(|v| (v.shape.as_ptr(), v.data.as_ptr(), v.data.capacity())),
            ids.as_ptr(),
            ids.capacity(),
        );
        assert_eq!(*warm.get_or_insert(storage), storage);
    }
    Ok(())
}

#[test]
fn dynamic_words_match_device_layout() -> Result<()> {
    let node = |op: &str| Node {
        op: op.into(),
        ..Default::default()
    };
    let mut first = Step::new(node("NonZero"), vec![1], vec![2], None);
    first.release.push(1);
    let second = Step::new(node("Add"), vec![2, 3], vec![4], None);
    let program = Program {
        scratch: Scratch::default(),
        inputs: vec![1],
        outputs: vec![4],
        captures: vec![],
        steps: vec![first, second],
    };
    let inputs = [Outlet::typed("x".into(), vec![3], ElementType::Float32)];
    let mut values = vec![Value::new(Shape::new(), Data::Missing); 5];
    values[3] = Value::new(Shape::new(), vec![i64::MAX]);
    let mut p = encode("GPU", program, &values, &inputs)?;
    let first = &p.commands[0];
    assert_eq!(first.args, [0, 4, 0, 0]);
    assert_eq!(first.kernel, "sort_index");
    assert_eq!(first.stages, 13..17);
    assert_eq!(p.commands[1].args, [26, 17, 0, 1]);
    assert_eq!(&p.code[..4], &[4, 1, 1, 1]);
    assert_eq!(p.code[11], 136); // default upper and sorted bits
    assert_eq!(&p.code[23..26], &[1, 2, 1]);
    assert_eq!(&p.code[49..], &[2, 3, 4, 4]);
    assert_eq!(p.publish, [52, 1, 0, 0]);
    assert_eq!((p.input_len, p.weight_words, p.heap), (3, 2, 8));
    {
        let mut constants = p.constants(values)?;
        let (offset, data) = constants.next().unwrap();
        assert_eq!(offset, 12); // unaligned INT64 uses two consecutive words
        assert_eq!(unpack(&data, &mut Vec::new())?, i64::MAX.to_ne_bytes());
        assert!(constants.next().is_none());
    }
    assert_eq!(p.state.len(), 4 + 12 * 5);
    assert_eq!(&p.state[..4], &[0, 8, 0, 0]);
    assert_eq!(&p.state[16..21], &[0, 3, 1, 1, 3]);
    assert_eq!(&p.state[40..44], &[3, 1, 0, 7]);
    Ok(())
}

#[test]
fn attributes_reject_truncation_and_overlapping_flags() {
    for (name, i, ints) in [
        ("axis", 1 << 32, vec![]),
        ("axes", 0, vec![i64::MAX]),
        ("perm", 0, vec![i64::MIN]),
        ("exclusive", 2, vec![]),
        ("reverse", -1, vec![]),
    ] {
        let node = Node {
            op: "CumSum".into(),
            attrs: vec![crate::onnx::Attr {
                name: name.into(),
                i,
                ints,
                ..Default::default()
            }],
            ..Default::default()
        };
        let step = Step::new(node, vec![1, 2], vec![3], None);
        assert!(attributes(&step).is_err(), "{name}");
    }
}
