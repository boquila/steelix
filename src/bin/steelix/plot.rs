use crate::{
    declaration::Value,
    model::{Graph, description, element},
};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::{self, Write},
};

pub struct Focus<'a> {
    nodes: HashSet<usize>,
    tensors: HashSet<&'a str>,
    highlight: Option<&'a str>,
}

// Resolve the selection before opening the destination file. Tensor names
// take priority because node names are optional and need not be unique.
pub fn focus<'a>(graph: &'a Graph, name: &'a str) -> Result<Focus<'a>> {
    ensure!(!name.is_empty(), "expected a non-empty focus name");
    let mut nodes = HashSet::new();
    for (i, node) in graph.nodes.iter().enumerate() {
        if node.inputs.iter().chain(&node.outputs).any(|s| s == name) {
            nodes.insert(i);
        }
    }
    let mut highlight = None;
    let mut tensors = HashSet::new();
    if !nodes.is_empty()
        || graph
            .inputs
            .iter()
            .chain(&graph.outputs)
            .chain(&graph.intermediate)
            .any(|v| v.name == name)
        || graph.initializers().any(|w| w.values.name == name)
    {
        highlight = Some(name);
        tensors.insert(name);
    } else {
        nodes.extend(
            graph
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.name == name)
                .map(|(i, _)| i),
        );
        ensure!(
            !nodes.is_empty(),
            "unknown tensor or node {name:?}. List names with summary --json --full"
        );
        ensure!(
            nodes.len() == 1,
            "multiple nodes named {name:?}. Choose a tensor name instead"
        );
    }
    for &i in &nodes {
        let node = &graph.nodes[i];
        tensors.extend(node.inputs.iter().chain(&node.outputs).map(String::as_str));
    }
    Ok(Focus {
        nodes,
        tensors,
        highlight,
    })
}

pub fn write(out: &mut impl Write, graph: &Graph, focus: Option<&Focus<'_>>) -> io::Result<()> {
    writeln!(
        out,
        r##"digraph steelix {{
  rankdir=LR
  node [shape=box, style="rounded,filled", fontname="Helvetica", color="#C9DCD1", fillcolor="#F3F9F5"]
  edge [color="#45745B"]"##
    )?;
    // Give each tensor one generated ID, even when many operators use it.
    // Model strings are always quoted labels, never graph syntax.
    let mut labels = BTreeMap::new();
    let nodes = graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(i, _)| focus.is_none_or(|f| f.nodes.contains(i)));
    let visible = |v: &&Value| focus.is_none_or(|f| f.tensors.contains(v.name.as_str()));
    for (_, node) in nodes.clone() {
        for name in node
            .inputs
            .iter()
            .chain(&node.outputs)
            .filter(|s| !s.is_empty())
        {
            labels.insert(name, ("", String::new()));
        }
    }
    for v in graph.intermediate.iter().filter(visible) {
        labels.insert(&v.name, ("", description(v)));
    }
    for v in graph.inputs().filter(visible) {
        labels.insert(&v.name, ("Input", description(v)));
    }
    for w in graph.initializers() {
        if focus.is_none_or(|f| f.tensors.contains(w.values.name.as_str())) {
            let kind = if w.indices.is_some() {
                "Sparse"
            } else {
                "Weight"
            };
            labels.insert(
                &w.values.name,
                (kind, format!("{} {:?}", element(w.values.elem), w.shape)),
            );
        }
    }
    for v in graph.outputs.iter().filter(visible) {
        let kind = match labels.get(&v.name) {
            Some(("Input", _)) => "Input / output",
            Some(("Weight" | "Sparse", _)) => "Weight / output",
            _ => "Output",
        };
        labels.insert(&v.name, (kind, description(v)));
    }
    let mut ids = HashMap::new();
    for (i, (name, (kind, shape))) in labels.into_iter().enumerate() {
        ids.insert(name, i);
        let label = format!("{kind} {}\n{shape}", name).trim().to_owned();
        let style = if focus.and_then(|f| f.highlight) == Some(name.as_str()) {
            "color=\"#1CB459\", penwidth=3, "
        } else {
            ""
        };
        writeln!(out, "  v{i} [{style}label=\"{}\"]", escape(&label))?;
    }
    for (i, node) in nodes {
        let mut label = node.operator();
        if !node.name.is_empty() {
            label.push('\n');
            label.push_str(&node.name);
        }
        if focus.is_some() {
            let settings = node.attributes.iter().filter_map(|attr| {
                let value = attr.value()?;
                let line = format!("\n{}={value}", attr.name());
                (line.len() <= 64).then_some(line)
            });
            label.extend(settings.take(3));
        }
        writeln!(
            out,
            "  n{i} [style=filled, fillcolor=\"#33DA72\", color=\"#1CB459\", label=\"{}\"]",
            escape(label.trim())
        )?;
        for name in node.inputs.iter().filter(|s| !s.is_empty()) {
            writeln!(out, "  v{} -> n{i}", ids[name])?;
        }
        for name in node.outputs.iter().filter(|s| !s.is_empty()) {
            writeln!(out, "  n{i} -> v{}", ids[name])?;
        }
    }
    writeln!(out, "}}")
}

fn escape(label: &str) -> String {
    label
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace(char::is_control, " ")
}
