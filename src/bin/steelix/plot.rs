use crate::model::{Graph, description, element};
use std::{
    collections::{BTreeMap, HashMap},
    io::{self, Write},
};

pub fn write(out: &mut impl Write, graph: &Graph) -> io::Result<()> {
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
    for node in &graph.nodes {
        for name in node
            .inputs
            .iter()
            .chain(&node.outputs)
            .filter(|s| !s.is_empty())
        {
            labels.insert(name, ("", String::new()));
        }
    }
    for v in &graph.intermediate {
        labels.insert(&v.name, ("", description(v)));
    }
    for v in graph.inputs() {
        labels.insert(&v.name, ("Input", description(v)));
    }
    for w in &graph.weights {
        labels.insert(
            &w.name,
            ("Weight", format!("{} {:?}", element(w.elem), w.dims)),
        );
    }
    for s in &graph.sparse {
        labels.insert(
            &s.values.name,
            ("Sparse", format!("{} {:?}", element(s.values.elem), s.dims)),
        );
    }
    for v in &graph.outputs {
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
        writeln!(out, "  v{i} [label=\"{}\"]", escape(&label))?;
    }
    for (i, node) in graph.nodes.iter().enumerate() {
        let label = format!("{}\n{}", node.operator(), node.name);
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
