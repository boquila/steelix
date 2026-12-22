//! Projection of ONNX ModelProto. Prost skips node attributes and tensor
//! payloads, including external file paths. No operator registry is involved.
use crate::declaration::Value;
use prost::Message;
use std::collections::{BTreeMap, HashSet};

#[derive(Message)]
pub struct Model {
    #[prost(int64, tag = "1")]
    pub ir: i64,
    #[prost(string, tag = "2")]
    pub producer: String,
    #[prost(string, tag = "3")]
    pub version: String,
    #[prost(message, repeated, tag = "7")]
    pub graphs: Vec<Graph>,
    #[prost(message, repeated, tag = "8")]
    pub opsets: Vec<Opset>,
    #[prost(btree_map = "string, string", tag = "14")]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Message)]
pub struct Opset {
    #[prost(string, tag = "1")]
    pub domain: String,
    #[prost(int64, tag = "2")]
    pub version: i64,
}

#[derive(Message)]
pub struct Graph {
    #[prost(message, repeated, tag = "1")]
    pub nodes: Vec<Node>,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(message, repeated, tag = "5")]
    pub weights: Vec<Weight>,
    #[prost(message, repeated, tag = "11")]
    pub inputs: Vec<Value>,
    #[prost(message, repeated, tag = "12")]
    pub outputs: Vec<Value>,
    #[prost(message, repeated, tag = "13")]
    pub intermediate: Vec<Value>,
    #[prost(message, repeated, tag = "15")]
    pub sparse: Vec<Sparse>,
}

#[derive(Message)]
pub struct Node {
    #[prost(string, repeated, tag = "1")]
    pub inputs: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub outputs: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub op: String,
    #[prost(string, tag = "7")]
    pub domain: String,
}

#[derive(Message)]
pub struct Weight {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub elem: i32,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(int32, tag = "14")]
    pub location: i32,
}

#[derive(Message)]
pub struct Sparse {
    #[prost(message, required, tag = "1")]
    pub values: Weight,
    #[prost(message, required, tag = "2")]
    pub indices: Weight,
    #[prost(int64, repeated, tag = "3")]
    pub dims: Vec<i64>,
}

impl Graph {
    pub fn initializers(&self) -> impl Iterator<Item = &Weight> + Clone {
        self.weights
            .iter()
            .chain(self.sparse.iter().map(|s| &s.values))
    }

    pub fn weight_count(&self) -> Option<u64> {
        self.initializers()
            .try_fold(0_u64, |sum, t| sum.checked_add(t.count()?))
    }

    pub fn inputs(&self) -> impl Iterator<Item = &Value> {
        // Older ONNX exports also list initializers as graph inputs.
        let weights: HashSet<_> = self.initializers().map(|w| &w.name).collect();
        self.inputs
            .iter()
            .filter(move |v| !weights.contains(&v.name))
    }
}

impl Node {
    pub fn operator(&self) -> String {
        if self.domain.is_empty() || self.domain == "ai.onnx" {
            self.op.clone()
        } else {
            format!("{}::{}", self.domain, self.op)
        }
    }
}

pub fn description(v: &Value) -> String {
    let Some(tensor) = v.ty.as_ref().and_then(|ty| ty.tensor.as_ref()) else {
        return "?".into();
    };
    let shape = tensor.shape.as_ref().map_or_else(
        || "?".into(),
        |shape| {
            let dims = shape
                .dims
                .iter()
                .map(|d| match (d.value, d.symbol.as_deref()) {
                    (Some(size), None) => size.to_string(),
                    (None, Some(s)) if !s.is_empty() => s.to_owned(),
                    _ => "?".into(),
                })
                .collect::<Vec<_>>();
            format!("[{}]", dims.join(", "))
        },
    );
    format!("{} {shape}", element(tensor.elem))
}

// TensorProto.DataType and the bit width in ONNX raw_data. Strings have
// variable length. Inspection never opens external files to measure them.
const TYPES: &[(&str, u8)] = &[
    ("undefined", 0),
    ("float32", 32),
    ("uint8", 8),
    ("int8", 8),
    ("uint16", 16),
    ("int16", 16),
    ("int32", 32),
    ("int64", 64),
    ("string", 0),
    ("bool", 8),
    ("float16", 16),
    ("float64", 64),
    ("uint32", 32),
    ("uint64", 64),
    ("complex64", 64),
    ("complex128", 128),
    ("bfloat16", 16),
    ("float8e4m3fn", 8),
    ("float8e4m3fnuz", 8),
    ("float8e5m2", 8),
    ("float8e5m2fnuz", 8),
    ("uint4", 4),
    ("int4", 4),
    ("float4e2m1", 4),
    ("float8e8m0", 8),
    ("uint2", 2),
    ("int2", 2),
    ("float6e2m3", 6),
    ("float6e3m2", 6),
];

pub fn element(code: i32) -> String {
    TYPES
        .get(code as usize)
        .map_or_else(|| format!("unknown({code})"), |&(name, _)| name.to_owned())
}

impl Weight {
    fn count(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1_u64, |n, &d| n.checked_mul(d.try_into().ok()?))
    }

    pub fn bytes(&self) -> Option<u64> {
        let &(_, width) = TYPES.get(self.elem as usize)?;
        if width == 0 {
            return None;
        }
        // A partial byte is padded separately for each initializer.
        let bits = u128::from(self.count()?) * u128::from(width);
        bits.div_ceil(8).try_into().ok()
    }
}
