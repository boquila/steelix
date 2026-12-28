//! Wire-compatible subset of ONNX's onnx.proto. Prost skips unknown fields.
use prost::Message;
mod initializer;
pub use initializer::Initializer;

#[derive(Clone, Message)]
pub struct Model {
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
    #[prost(message, repeated, tag = "5")]
    pub initializers: Vec<Initializer>,
    #[prost(message, repeated, tag = "11")]
    pub inputs: Vec<Value>,
    #[prost(message, repeated, tag = "12")]
    pub outputs: Vec<Value>,
}

// Public outputs and captures in a branch can keep an intermediate live.
pub(crate) fn readers<'a>(
    nodes: &'a [Node],
    outputs: &'a [Value],
) -> (std::collections::HashMap<&'a String, usize>, bool) {
    fn count<'a>(
        nodes: &'a [Node],
        outputs: &'a [Value],
        uses: &mut std::collections::HashMap<&'a String, usize>,
    ) -> bool {
        let mut nested = false;
        for node in nodes {
            for key in &node.input {
                *uses.entry(key).or_default() += 1;
            }
            for graph in node.attrs.iter().filter_map(|a| a.g.as_ref()) {
                nested = true;
                count(&graph.nodes, &graph.outputs, uses);
            }
        }
        for output in outputs {
            *uses.entry(&output.name).or_default() += 1;
        }
        nested
    }
    let mut uses = std::collections::HashMap::new();
    let nested = count(nodes, outputs, &mut uses);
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
    #[prost(message, optional, tag = "6")]
    pub g: Option<Graph>,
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
