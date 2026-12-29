//! Read declared graph I/O without importing operators or decoding weights.
mod declaration;
use declaration::*;

use super::{Session, blocks, open_model};
use crate::{Result, value::ElementType};
use anyhow::{Context, bail, ensure};
use prost::Message;
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

/// Declarations in graph order, excluding initializers listed as inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub metadata: ModelMetadata,
}

/// ONNX model and graph descriptions and custom properties.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelMetadata {
    producer: Option<String>,
    domain: Option<String>,
    version: Option<i64>,
    description: Option<String>,
    name: Option<String>,
    graph_description: Option<String>,
    properties: HashMap<String, String>,
}

impl ModelMetadata {
    pub(super) fn take(model: &mut crate::onnx::Model) -> Self {
        let (name, graph_description) = model
            .graph
            .as_mut()
            .map(|g| (g.name.take(), g.description.take()))
            .unwrap_or_default();
        Self {
            producer: model.producer.take(),
            domain: model.domain.take(),
            version: model.version,
            description: model.description.take(),
            name,
            graph_description,
            properties: std::mem::take(&mut model.properties),
        }
    }

    /// Name of the exporting tool.
    pub fn producer(&self) -> Option<&str> {
        self.producer.as_deref()
    }
    pub fn domain(&self) -> Option<&str> {
        self.domain.as_deref()
    }
    /// Model version assigned by the author.
    pub fn version(&self) -> Option<i64> {
        self.version
    }
    /// Model description.
    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }
    /// Name of the main graph.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    pub fn graph_description(&self) -> Option<&str> {
        self.graph_description.as_deref()
    }
    /// Read an exporter-defined property from `metadata_props`.
    pub fn custom(&self, key: &str) -> Option<String> {
        self.properties.get(key).cloned()
    }
    pub fn custom_keys(&self) -> Result<Vec<String>> {
        Ok(self.properties.keys().cloned().collect())
    }
}

/// An input or output as declared by the ONNX graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub element_type: ElementType,
    /// `None` denotes unknown rank. `Some(vec![])` denotes a scalar.
    pub shape: Option<Vec<Dimension>>,
}

/// A fixed size, a symbolic name or an unspecified size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dimension {
    Known(usize),
    Symbol(String),
    Unknown,
}

impl Session {
    /// Inspect ONNX tensor declarations before choosing concrete input shapes.
    /// Successful inspection does not guarantee that the model can run.
    ///
    /// ```no_run
    /// # fn prepare(bytes: &[u8]) -> steelix::Result<steelix::Session> {
    /// use steelix::{Session, session::Dimension};
    /// let info = Session::inspect_from_memory(bytes)?;
    /// // Resolve a single NCHW image input using defaults for dynamic axes.
    /// let [image] = info.inputs.as_slice() else {
    ///     return Err(steelix::Error::msg("expected one image input"));
    /// };
    /// let mut shape = [1, 3, 224, 224];
    /// if let Some(dims) = &image.shape {
    ///     for (n, dim) in shape.iter_mut().zip(dims) {
    ///         if let Dimension::Known(size) = dim {
    ///             *n = *size;
    ///         }
    ///     }
    /// }
    /// Session::builder()
    ///     .with_input_shapes([(image.name.as_str(), shape)])
    ///     .commit_from_memory(bytes)
    /// # }
    /// ```
    pub fn inspect_from_memory(bytes: &[u8]) -> Result<ModelInfo> {
        inspect(Header::decode(bytes)?)
    }

    /// Like [Self::inspect_from_memory]. Reads the graph in bounded blocks
    /// without opening any external tensor files.
    pub fn inspect_from_file(path: impl AsRef<Path>) -> Result<ModelInfo> {
        let mut file = open_model(path.as_ref())?;
        inspect(blocks::decode(&mut file)?)
    }
}

fn inspect(mut model: Header) -> Result<ModelInfo> {
    ensure!(model.graphs.len() == 1, "expected one ONNX graph");
    let graph = model.graphs.pop().unwrap();
    let mut weights = HashSet::new();
    for w in graph
        .weights
        .into_iter()
        .chain(graph.sparse.into_iter().map(|s| s.values))
    {
        ensure!(
            !w.name.is_empty() && weights.insert(w.name),
            "empty or duplicate initializer name"
        );
    }
    Ok(ModelInfo {
        metadata: ModelMetadata {
            producer: model.producer,
            domain: model.domain,
            version: model.version,
            description: model.description,
            name: graph.name,
            graph_description: graph.description,
            properties: model.properties,
        },
        inputs: tensors(graph.inputs, &weights)?,
        outputs: tensors(graph.outputs, &HashSet::new())?,
    })
}

fn tensors(values: Vec<Value>, skip: &HashSet<String>) -> Result<Vec<TensorInfo>> {
    let mut names = HashSet::new();
    for v in &values {
        ensure!(
            !v.name.is_empty() && names.insert(&v.name),
            "empty or duplicate tensor name"
        );
    }
    let mut tensors = Vec::new();
    for v in values {
        if skip.contains(&v.name) {
            continue;
        }
        let t =
            v.ty.and_then(|ty| ty.tensor)
                .with_context(|| format!("missing tensor type for {}", v.name))?;
        let element_type = ElementType::try_from(t.elem)
            .with_context(|| format!("invalid element type for {}", v.name))?;
        let shape = t
            .shape
            .map(|s| s.dims.into_iter().map(dimension).collect::<Result<_>>())
            .transpose()
            .with_context(|| format!("invalid dimensions for {}", v.name))?;
        tensors.push(TensorInfo {
            name: v.name,
            element_type,
            shape,
        });
    }
    Ok(tensors)
}

fn dimension(d: Dim) -> Result<Dimension> {
    match (d.value, d.symbol) {
        (Some(n), None) => Ok(Dimension::Known(usize::try_from(n)?)),
        (None, Some(s)) if !s.is_empty() => Ok(Dimension::Symbol(s)),
        (None, _) => Ok(Dimension::Unknown),
        _ => bail!("ambiguous dimension"),
    }
}

// Keep the projection separate from the importer. Prost skips NodeProto
// and all TensorProto fields except the initializer name. The shared
// declarations preserve the original dim_param strings.
#[derive(Message)]
struct Header {
    #[prost(string, optional, tag = "2")]
    producer: Option<String>,
    #[prost(string, optional, tag = "4")]
    domain: Option<String>,
    #[prost(int64, optional, tag = "5")]
    version: Option<i64>,
    #[prost(string, optional, tag = "6")]
    description: Option<String>,
    #[prost(message, repeated, tag = "7")]
    graphs: Vec<Graph>,
    #[prost(map = "string, string", tag = "14")]
    properties: HashMap<String, String>,
}
#[derive(Message)]
struct Graph {
    #[prost(string, optional, tag = "2")]
    name: Option<String>,
    #[prost(message, repeated, tag = "5")]
    weights: Vec<Weight>,
    #[prost(string, optional, tag = "10")]
    description: Option<String>,
    #[prost(message, repeated, tag = "11")]
    inputs: Vec<Value>,
    #[prost(message, repeated, tag = "12")]
    outputs: Vec<Value>,
    #[prost(message, repeated, tag = "15")]
    sparse: Vec<Sparse>,
}
#[derive(Message)]
struct Sparse {
    #[prost(message, required, tag = "1")]
    values: Weight,
}
#[derive(Message)]
struct Weight {
    #[prost(string, tag = "8")]
    name: String,
}

#[cfg(test)]
mod tests;
