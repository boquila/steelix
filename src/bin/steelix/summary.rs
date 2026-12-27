use crate::model::{Graph, Initializer, Model, Node, description, element};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    io::{self, Write},
};

struct Stats<'a> {
    operators: Vec<(&'a Node, usize)>,
    bytes: Option<u64>,
    external: usize,
    files: BTreeSet<&'a str>,
    unknown_locations: usize,
    largest: Vec<(u64, Initializer<'a>)>,
}

fn stats(graph: &Graph) -> Stats<'_> {
    let mut ops = BTreeMap::new();
    let mut pending = vec![graph];
    while let Some(g) = pending.pop() {
        for node in &g.nodes {
            ops.entry((node.operator_domain(), &node.op))
                .or_insert((node, 0_usize))
                .1 += 1;
            pending.extend(node.attributes.iter().flat_map(|a| a.graphs()));
        }
    }
    let mut operators: Vec<_> = ops.into_values().collect();
    operators.sort_by_key(|(_, n)| Reverse(*n));

    let mut bytes = Some(0_u64);
    let mut external = 0;
    let mut files = BTreeSet::new();
    let mut unknown_locations = 0;
    let mut largest = Vec::with_capacity(6);
    for w in graph.initializers() {
        external += w.external_tensors();
        for array in std::iter::once(w.values).chain(w.indices) {
            if let Some(file) = array.external_file() {
                files.insert(file);
            } else if array.location == 1 {
                unknown_locations += 1;
            }
        }
        let size = w.bytes();
        bytes = bytes.and_then(|total| total.checked_add(size?));
        if let Some(n) = size {
            largest.push((n, w));
            largest.sort_unstable_by_key(|(n, w)| (Reverse(*n), &w.values.name));
            largest.truncate(5);
        }
    }
    Stats {
        operators,
        bytes,
        external,
        files,
        unknown_locations,
        largest,
    }
}

pub fn write(
    out: &mut impl Write,
    model: &Model,
    graph: &Graph,
    bytes: u64,
    full: bool,
) -> io::Result<()> {
    let name = clean(&graph.name);
    writeln!(out, "Graph             {name}  (ONNX IR {})", model.ir)?;
    writeln!(out, "ONNX file         {}", size(bytes))?;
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

    for (label, text) in [
        ("Model notes", &model.description),
        ("Graph notes", &graph.description),
    ] {
        if !text.is_empty() {
            writeln!(out, "{label:<18}{}", preview(text, full))?;
        }
    }
    let stats = stats(graph);
    initializers(out, graph, &stats)?;
    if !stats.files.is_empty() {
        writeln!(out, "Declared files    {}", stats.files.len())?;
        for file in stats.files.iter().take(if full { usize::MAX } else { 5 }) {
            writeln!(out, "  {}", preview(file, full))?;
        }
        if !full && stats.files.len() > 5 {
            writeln!(out, "  … {} more (--full)", stats.files.len() - 5)?;
        }
    }
    if stats.unknown_locations != 0 {
        writeln!(out, "Unknown locations  {}", stats.unknown_locations)?;
    }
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

    if let Some(&(peak, _)) = stats.largest.first() {
        writeln!(out, "\nLargest initializers (known size)")?;
        for &(bytes, w) in &stats.largest {
            let bar = bar(bytes, peak);
            writeln!(
                out,
                "  {bar:<24} {:>12}  {}  {} {:?}",
                size(bytes),
                clean(&w.values.name),
                element(w.values.elem),
                w.shape
            )?;
        }
    }
    operators(out, graph, &stats)?;
    if !model.metadata.is_empty() {
        writeln!(out, "\nMetadata")?;
        for (key, value) in &model.metadata {
            writeln!(out, "  {} = {}", preview(key, full), preview(value, full))?;
        }
    }
    Ok(())
}

fn initializers(out: &mut impl Write, graph: &Graph, stats: &Stats<'_>) -> io::Result<()> {
    let count = graph.weight_count();
    writeln!(
        out,
        "Initializers      {} ({} sparse)",
        graph.weights.len() + graph.sparse.len(),
        graph.sparse.len()
    )?;
    let count = count.map_or_else(|| "?".into(), |n| n.to_string());
    writeln!(out, "Stored values     {count}")?;
    let bytes = stats.bytes.map_or_else(|| "?".into(), size);
    writeln!(out, "Initializer data  {bytes}")?;
    writeln!(out, "External tensors  {}", stats.external)
}

fn size(bytes: u64) -> String {
    if bytes < 1024 * 1024 {
        format!("{bytes} bytes")
    } else {
        format!("{bytes} bytes ({:.1} MiB)", bytes as f64 / 1_048_576.)
    }
}

fn bar(value: u64, peak: u64) -> String {
    let width = (24 * u128::from(value)).div_ceil(u128::from(peak.max(1)));
    "#".repeat(width as usize)
}

fn operators(out: &mut impl Write, graph: &Graph, stats: &Stats<'_>) -> io::Result<()> {
    let total: usize = stats.operators.iter().map(|(_, n)| n).sum();
    writeln!(
        out,
        "\nOperators ({total} total, {} distinct)",
        stats.operators.len()
    )?;
    let nested = total - graph.nodes.len();
    if nested > 0 {
        writeln!(out, "  Subgraph nodes    {nested}")?;
    }
    let peak = stats.operators.first().map_or(1, |(_, n)| *n);
    for &(node, n) in &stats.operators {
        let bar = bar(n as u64, peak as u64);
        writeln!(out, "  {bar:<24} {n:>5}  {}", clean(&node.operator()))?;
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
