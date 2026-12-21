//! Read declared graph I/O without importing operators or decoding weights.
use super::{Session, blocks};
use crate::{Result, value::ElementType};
use anyhow::{Context, bail, ensure};
use prost::Message;
use std::{collections::HashSet, fs::File, path::Path};

/// Declarations in graph order, excluding initializers listed as inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub metadata: ModelMetadata,
}

/// Custom properties saved by the exporter in ONNX `metadata_props`.
/// Values are strings. The runtime never interprets them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelMetadata(pub(super) std::collections::HashMap<String, String>);

impl ModelMetadata {
    /// Read a property using the same API as Rust ONNX Runtime.
    pub fn custom(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
    pub fn custom_keys(&self) -> Result<Vec<String>> {
        Ok(self.0.keys().cloned().collect())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub element_type: ElementType,
    /// `None` denotes unknown rank. `Some(vec![])` denotes a scalar.
    pub shape: Option<Vec<Dimension>>,
}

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
        inspect(blocks::decode(&mut File::open(path)?)?)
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
        metadata: ModelMetadata(model.properties),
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
// and all TensorProto fields except the initializer name. Only this path
// needs the original dim_param strings.
#[derive(Message)]
struct Header {
    #[prost(message, repeated, tag = "7")]
    graphs: Vec<Graph>,
    #[prost(map = "string, string", tag = "14")]
    properties: std::collections::HashMap<String, String>,
}
#[derive(Message)]
struct Graph {
    #[prost(message, repeated, tag = "5")]
    weights: Vec<Weight>,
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
#[derive(Message)]
struct Value {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    ty: Option<Type>,
}
#[derive(Message)]
struct Type {
    #[prost(message, optional, tag = "1")]
    tensor: Option<Tensor>,
}
#[derive(Message)]
struct Tensor {
    #[prost(int32, tag = "1")]
    elem: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<Shape>,
}
#[derive(Message)]
struct Shape {
    #[prost(message, repeated, tag = "1")]
    dims: Vec<Dim>,
}
#[derive(Message)]
struct Dim {
    #[prost(int64, optional, tag = "1")]
    value: Option<i64>,
    #[prost(string, optional, tag = "2")]
    symbol: Option<String>,
}

#[cfg(test)]
mod tests;
