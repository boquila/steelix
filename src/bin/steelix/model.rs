//! Projection of ONNX ModelProto. Skip tensor payloads and keep external
//! locations as labels only. No operator registry is involved.
mod fields;
use crate::declaration::Value;
use fields::{Attribute, External};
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
    #[prost(string, tag = "4")]
    pub domain: String,
    #[prost(int64, optional, tag = "5")]
    pub model_version: Option<i64>,
    #[prost(string, tag = "6")]
    pub description: String,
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
    #[prost(string, tag = "10")]
    pub description: String,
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
    #[prost(message, repeated, tag = "5")]
    pub attributes: Vec<Attribute>,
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
    #[prost(message, repeated, tag = "13")]
    pub external: Vec<External>,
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

// A sparse initializer has a logical shape and two stored arrays. Count only
// the stored values as weights, but include indices in its storage cost.
#[derive(Clone, Copy)]
pub struct Initializer<'a> {
    pub values: &'a Weight,
    pub indices: Option<&'a Weight>,
    pub shape: &'a [i64],
}

impl Initializer<'_> {
    pub fn bytes(self) -> Option<u64> {
        let bytes = self.values.bytes()?;
        match self.indices {
            Some(indices) => bytes.checked_add(indices.bytes()?),
            None => Some(bytes),
        }
    }

    pub fn external_tensors(self) -> usize {
        usize::from(self.values.location == 1)
            + usize::from(self.indices.is_some_and(|t| t.location == 1))
    }
}

impl Graph {
    pub fn initializers(&self) -> impl Iterator<Item = Initializer<'_>> {
        let dense = self.weights.iter().map(|w| Initializer {
            values: w,
            indices: None,
            shape: &w.dims,
        });
        dense.chain(self.sparse.iter().map(|s| Initializer {
            values: &s.values,
            indices: Some(&s.indices),
            shape: &s.dims,
        }))
    }

    pub fn weight_count(&self) -> Option<u64> {
        self.initializers()
            .try_fold(0_u64, |sum, t| sum.checked_add(t.values.count()?))
    }

    pub fn inputs(&self) -> impl Iterator<Item = &Value> {
        // Older ONNX exports also list initializers as graph inputs.
        let weights: HashSet<_> = self.initializers().map(|w| &w.values.name).collect();
        self.inputs
            .iter()
            .filter(move |v| !weights.contains(&v.name))
    }
}

impl Node {
    // Both spellings refer to the standard operator set. Keep the original
    // wire domain for per-node inspection.
    pub fn operator_domain(&self) -> &str {
        if self.domain == "ai.onnx" {
            ""
        } else {
            &self.domain
        }
    }

    pub fn operator(&self) -> String {
        if self.operator_domain().is_empty() {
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
    pub fn external_file(&self) -> Option<&str> {
        if self.location != 1 {
            return None;
        }
        let mut entries = self.external.iter().filter(|e| e.is_location());
        let file = entries.next()?.location()?;
        entries.next().is_none().then_some(file)
    }

    pub fn count(&self) -> Option<u64> {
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
