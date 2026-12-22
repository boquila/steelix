//! Versioned, language-neutral data. Keep unknown values distinct from zero.
use super::stats;
use crate::{
    declaration::Value,
    model::{Graph, Initializer, Model, element},
};
use serde_json::{Value as Json, json};

pub fn report(model: &Model, graph: &Graph, bytes: u64, full: bool) -> Json {
    let stats = stats(graph);
    let mut result = json!({
        "schema_version": 1,
        "file_bytes": bytes,
        "ir_version": model.ir,
        "model_domain": model.domain,
        "model_version": model.model_version,
        "model_description": model.description,
        "producer_name": model.producer,
        "producer_version": model.version,
        "graph_name": graph.name,
        "graph_description": graph.description,
        "metadata": model.metadata,
        "node_count": graph.nodes.len(),
        "initializer_count": graph.weights.len() + graph.sparse.len(),
        "sparse_count": graph.sparse.len(),
        "external_tensors": stats.external,
        "initializer_bytes": stats.bytes,
        "stored_values": graph.weight_count(),
    });
    result["opsets"] = model
        .opsets
        .iter()
        .map(|op| json!({"domain": op.domain, "version": op.version}))
        .collect();
    result["operators"] = stats
        .operators
        .iter()
        .map(|(node, count)| json!({"domain": node.operator_domain(), "op_type": node.op, "count": count}))
        .collect();
    result["inputs"] = graph.inputs().map(tensor).collect();
    result["outputs"] = graph.outputs.iter().map(tensor).collect();
    result["largest_initializers"] = stats.largest.iter().map(|&(_, w)| initializer(w)).collect();
    if full {
        result["initializers"] = graph.initializers().map(initializer).collect();
        result["intermediates"] = graph.intermediate.iter().map(tensor).collect();
        result["nodes"] = graph
            .nodes
            .iter()
            .enumerate()
            .map(|(index, n)| {
                json!({"index": index, "name": n.name, "domain": n.domain, "op_type": n.op,
                "inputs": n.inputs, "outputs": n.outputs})
            })
            .collect();
    }
    result
}

fn tensor(v: &Value) -> Json {
    let ty = v.ty.as_ref().and_then(|ty| ty.tensor.as_ref());
    let shape = ty.and_then(|t| t.shape.as_ref()).map(|shape| {
        shape
            .dims
            .iter()
            .map(|d| match (d.value, d.symbol.as_deref()) {
                (Some(n), None) => Json::from(n),
                (None, Some(s)) if !s.is_empty() => Json::from(s),
                _ => Json::Null,
            })
            .collect::<Json>()
    });
    json!({"name": v.name, "element_type": ty.map(|t| element(t.elem)),
        "element_type_id": ty.map(|t| t.elem), "shape": shape})
}

fn initializer(w: Initializer<'_>) -> Json {
    json!({
        "name": w.values.name,
        "element_type": element(w.values.elem),
        "element_type_id": w.values.elem,
        "shape": w.shape,
        "stored_values": w.values.count(),
        "bytes": w.bytes(),
        "sparse": w.indices.is_some(),
        "external": w.external_tensors() > 0,
    })
}
