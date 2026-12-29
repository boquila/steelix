//! Wire-compatible subset of ONNX's onnx.proto. Prost skips unknown fields.
use prost::Message;
mod initializer;
pub use initializer::Initializer;

#[derive(Clone, Message)]
pub struct Model {
    #[prost(string, optional, tag = "2")]
    pub producer: Option<String>,
    #[prost(string, optional, tag = "4")]
    pub domain: Option<String>,
    #[prost(int64, optional, tag = "5")]
    pub version: Option<i64>,
    #[prost(string, optional, tag = "6")]
    pub description: Option<String>,
    #[prost(message, optional, tag = "7")]
    pub graph: Option<Graph>,
    #[prost(message, repeated, tag = "8")]
    pub opsets: Vec<Opset>,
    #[prost(map = "string, string", tag = "14")]
    pub properties: std::collections::HashMap<String, String>,
}
#[derive(Clone, Message)]
pub struct Opset {
    #[prost(string, tag = "1")]
    pub domain: String,
    #[prost(int64, tag = "2")]
    pub version: i64,
}
#[derive(Clone, Message)]
pub struct Graph {
    #[prost(message, repeated, tag = "1")]
    pub nodes: Vec<Node>,
    #[prost(string, optional, tag = "2")]
    pub name: Option<String>,
    #[prost(message, repeated, tag = "5")]
    pub initializers: Vec<Initializer>,
    #[prost(string, optional, tag = "10")]
    pub description: Option<String>,
    #[prost(message, repeated, tag = "11")]
    pub inputs: Vec<Value>,
    #[prost(message, repeated, tag = "12")]
    pub outputs: Vec<Value>,
}

pub(crate) fn reader_names<'a>(
    nodes: &'a [Node],
    outputs: &'a [Value],
) -> impl Iterator<Item = &'a String> {
    nodes
        .iter()
        .flat_map(|n| &n.input)
        .chain(outputs.iter().map(|o| &o.name))
}

// Count direct readers. A nested graph may also capture values by name.
pub(crate) fn readers<'a>(
    nodes: &'a [Node],
    outputs: &'a [Value],
) -> (std::collections::HashMap<&'a String, usize>, bool) {
    let mut uses = std::collections::HashMap::new();
    for key in reader_names(nodes, outputs) {
        *uses.entry(key).or_insert(0) += 1;
    }
    let nested = nodes.iter().any(|n| n.attrs.iter().any(|a| a.g.is_some()));
    (uses, nested)
}

#[derive(Clone, Message)]
pub struct Node {
    #[prost(string, repeated, tag = "1")]
    pub input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub output: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub op: String,
    #[prost(message, repeated, tag = "5")]
    pub attrs: Vec<Attr>,
    #[prost(string, tag = "7")]
    pub domain: String,
}
#[derive(Clone, Message)]
pub struct Attr {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(float, tag = "2")]
    pub f: f32,
    #[prost(int64, tag = "3")]
    pub i: i64,
    #[prost(bytes, tag = "4")]
    pub s: Vec<u8>,
    #[prost(message, optional, tag = "5")]
    pub t: Option<Tensor>,
    #[prost(message, optional, boxed, tag = "6")]
    pub g: Option<Box<Graph>>,
    #[prost(int64, repeated, tag = "8")]
    pub ints: Vec<i64>,
}
#[derive(Clone, Message)]
pub struct Tensor {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub dtype: i32,
    #[prost(float, repeated, tag = "4")]
    pub floats: Vec<f32>,
    #[prost(int32, repeated, tag = "5")]
    pub int32_data: Vec<i32>,
    #[prost(int64, repeated, tag = "7")]
    pub ints: Vec<i64>,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes = "bytes", tag = "9")]
    pub raw: prost::bytes::Bytes,
    #[prost(double, repeated, tag = "10")]
    pub doubles: Vec<f64>,
    #[prost(message, repeated, tag = "13")]
    pub external: Vec<StringEntry>,
    #[prost(int32, tag = "14")]
    pub location: i32,
}
#[derive(Clone, Message)]
pub struct StringEntry {
    #[prost(string, tag = "1")]
    pub key: String,
    #[prost(string, tag = "2")]
    pub value: String,
}
#[derive(Clone, Message)]
pub struct Value {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub ty: Option<Type>,
}
#[derive(Clone, Message)]
pub struct Type {
    #[prost(message, optional, tag = "1")]
    pub tensor: Option<TensorType>,
}
#[derive(Clone, Message)]
pub struct TensorType {
    #[prost(int32, tag = "1")]
    pub elem: i32,
    #[prost(message, optional, tag = "2")]
    pub shape: Option<Shape>,
}
#[derive(Clone, Message)]
pub struct Shape {
    #[prost(message, repeated, tag = "1")]
    pub dims: Vec<Dim>,
}
#[derive(Clone, Message)]
pub struct Dim {
    #[prost(int64, optional, tag = "1")]
    pub value: Option<i64>,
}
