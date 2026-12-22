//! Declared ONNX tensor types shared with the command-line explorer.
use prost::Message;

#[derive(Message)]
pub(super) struct Value {
    #[prost(string, tag = "1")]
    pub(super) name: String,
    #[prost(message, optional, tag = "2")]
    pub(super) ty: Option<Type>,
}
#[derive(Message)]
pub(super) struct Type {
    #[prost(message, optional, tag = "1")]
    pub(super) tensor: Option<Tensor>,
}
#[derive(Message)]
pub(super) struct Tensor {
    #[prost(int32, tag = "1")]
    pub(super) elem: i32,
    #[prost(message, optional, tag = "2")]
    pub(super) shape: Option<Shape>,
}
#[derive(Message)]
pub(super) struct Shape {
    #[prost(message, repeated, tag = "1")]
    pub(super) dims: Vec<Dim>,
}
#[derive(Message)]
pub(super) struct Dim {
    #[prost(int64, optional, tag = "1")]
    pub(super) value: Option<i64>,
    #[prost(string, optional, tag = "2")]
    pub(super) symbol: Option<String>,
}
