use crate::model::{Graph, Model, description};
use std::{
    cmp::Reverse,
    collections::BTreeMap,
    io::{self, Write},
};

pub fn write(
    out: &mut impl Write,
    model: &Model,
    graph: &Graph,
    bytes: u64,
    full: bool,
) -> io::Result<()> {
    let name = clean(&graph.name);
    writeln!(out, "Graph             {name}  (ONNX IR {})", model.ir)?;
    writeln!(out, "ONNX file         {bytes} bytes")?;
    if !model.producer.is_empty() {
        let producer = format!("{} {}", model.producer, model.version);
        writeln!(out, "Producer          {}", clean(producer.trim()))?;
    }
    for opset in &model.opsets {
        let domain = if opset.domain.is_empty() {
            "ai.onnx"
        } else {
            &opset.domain
        };
        writeln!(out, "Opset             {} {}", clean(domain), opset.version)?;
    }

    initializers(out, graph)?;
    let inputs: Vec<_> = graph.inputs().collect();
    for (heading, values) in [
        ("Inputs", inputs),
        ("Outputs", graph.outputs.iter().collect()),
    ] {
        writeln!(out, "\n{heading} ({})", values.len())?;
        for v in values {
            writeln!(out, "  {}  {}", clean(&v.name), clean(&description(v)))?;
        }
    }

    operators(out, graph)?;
    if !model.metadata.is_empty() {
        writeln!(out, "\nMetadata")?;
        for (key, value) in &model.metadata {
            writeln!(out, "  {} = {}", preview(key, full), preview(value, full))?;
        }
    }
    Ok(())
}

fn initializers(out: &mut impl Write, graph: &Graph) -> io::Result<()> {
    let values = graph
        .weights
        .iter()
        .chain(graph.sparse.iter().map(|s| &s.values));
    let external = values
        .clone()
        .chain(graph.sparse.iter().map(|s| &s.indices))
        .filter(|t| t.location == 1)
        .count();
    let count = values.clone().try_fold(0_u64, |sum, t| {
        let n = t
            .dims
            .iter()
            .try_fold(1_u64, |n, &d| n.checked_mul(d.try_into().ok()?))?;
        sum.checked_add(n)
    });
    writeln!(
        out,
        "Initializers      {} ({} sparse)",
        values.count(),
        graph.sparse.len()
    )?;
    let count = count.map_or_else(|| "?".into(), |n| n.to_string());
    writeln!(out, "Stored values     {count}")?;
    writeln!(out, "External tensors  {external}")
}

fn operators(out: &mut impl Write, graph: &Graph) -> io::Result<()> {
    let mut ops = BTreeMap::new();
    for node in &graph.nodes {
        *ops.entry(node.operator()).or_insert(0_usize) += 1;
    }
    writeln!(
        out,
        "\nOperators ({} total, {} distinct)",
        graph.nodes.len(),
        ops.len()
    )?;
    let mut rows: Vec<_> = ops.into_iter().collect();
    rows.sort_by_key(|(_, n)| Reverse(*n));
    let peak = rows.first().map_or(1, |(_, n)| *n);
    for (op, n) in rows {
        let bar = "#".repeat((24 * n).div_ceil(peak));
        writeln!(out, "  {bar:<24} {n:>5}  {}", clean(&op))?;
    }

    Ok(())
}

fn clean(s: &str) -> String {
    let mut text = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_control() {
            text.extend(c.escape_debug());
        } else {
            text.push(c);
        }
    }
    text
}

fn preview(s: &str, full: bool) -> String {
    if !full && let Some((end, _)) = s.char_indices().nth(96) {
        return format!("{}… (--full)", clean(&s[..end]));
    }
    clean(s)
}
