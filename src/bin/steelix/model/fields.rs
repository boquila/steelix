//! Small projections of TensorProto.external_data and NodeProto.attribute.
//! Skip large fields directly on the file reader, before Prost builds a Vec.
use prost::{
    DecodeError, Message,
    bytes::{Buf, BufMut, buf::Take},
    encoding::{DecodeContext, WireType, skip_field},
};

fn payload<B: Buf>(buf: &mut B) -> Result<Take<&mut B>, DecodeError> {
    let len = prost::decode_length_delimiter(&mut *buf)?;
    if len > buf.remaining() {
        // Prost 0.14 exposes no other constructor for custom messages.
        #[allow(deprecated)]
        return Err(DecodeError::new("truncated ONNX field"));
    }
    Ok(buf.take(len))
}

fn bounded_bytes(buf: &mut impl Buf, limit: usize) -> Result<Option<Vec<u8>>, DecodeError> {
    let mut data = payload(buf)?;
    let n = data.remaining();
    if n > limit {
        data.advance(n);
        return Ok(None);
    }
    let mut bytes = vec![0; n];
    data.copy_to_slice(&mut bytes);
    Ok(Some(bytes))
}

#[derive(Message)]
struct Entry {
    #[prost(string, optional, tag = "1")]
    key: Option<String>,
    #[prost(bytes, tag = "2")]
    value: Vec<u8>,
}

#[derive(Default, Debug)]
pub struct External(Entry);

impl External {
    pub fn is_location(&self) -> bool {
        self.0.key.as_deref() == Some("location")
    }

    pub fn location(&self) -> Option<&str> {
        if self.0.value.is_empty() {
            return None;
        }
        std::str::from_utf8(&self.0.value).ok()
    }
}

impl Message for External {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if tag == 2 && wire == WireType::LengthDelimited {
            // The value may precede the key. Retain only a bounded candidate.
            if self.0.key.as_deref().is_some_and(|k| k != "location") {
                return skip_field(wire, tag, buf, ctx);
            }
            self.0.value = bounded_bytes(buf, 64 * 1024)?.unwrap_or_default();
            return Ok(());
        }
        self.0.merge_field(tag, wire, buf, ctx)?;
        if tag == 1 && self.0.key.as_deref() != Some("location") {
            self.0.value = Vec::new();
        }
        Ok(())
    }
    fn encode_raw(&self, out: &mut impl BufMut) {
        self.0.encode_raw(out)
    }
    fn encoded_len(&self) -> usize {
        self.0.encoded_len()
    }
    fn clear(&mut self) {
        self.0.clear()
    }
}

#[derive(Message)]
struct Settings {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(float, optional, tag = "2")]
    float: Option<f32>,
    #[prost(int64, optional, tag = "3")]
    int: Option<i64>,
    #[prost(bytes, optional, tag = "4")]
    text: Option<Vec<u8>>,
    #[prost(message, optional, boxed, tag = "6")]
    graph: Option<Box<super::Graph>>,
    #[prost(float, repeated, tag = "7")]
    floats: Vec<f32>,
    #[prost(int64, repeated, tag = "8")]
    ints: Vec<i64>,
    #[prost(message, repeated, tag = "11")]
    graphs: Vec<super::Graph>,
    #[prost(int32, tag = "20")]
    kind: i32,
}

#[derive(Default, Debug)]
pub struct Attribute {
    data: Settings,
    oversized: bool,
}

impl Attribute {
    pub fn graphs(&self) -> impl Iterator<Item = &super::Graph> {
        self.data
            .graph
            .as_deref()
            .into_iter()
            .chain(&self.data.graphs)
    }

    pub fn label(&self) -> Option<String> {
        if self.oversized {
            return None;
        }
        let d = &self.data;
        let line = |value: &dyn std::fmt::Debug| format!("\n{}={value:?}", d.name);
        let label = match d.kind {
            0 | 1 if d.float.is_some() => line(&d.float?),
            0 | 2 if d.int.is_some() => line(&d.int?),
            0 | 3 if d.text.is_some() => line(&std::str::from_utf8(d.text.as_deref()?).ok()?),
            0 | 6 if d.kind == 6 || !d.floats.is_empty() => line(&d.floats),
            0 | 7 if d.kind == 7 || !d.ints.is_empty() => line(&d.ints),
            _ => return None,
        };
        (label.len() <= 64).then_some(label)
    }

    fn full(&self) -> bool {
        self.data.ints.len() + self.data.floats.len() >= 16
    }
}

impl Message for Attribute {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if tag == 4 && wire == WireType::LengthDelimited {
            self.data.text = bounded_bytes(buf, 256)?;
            return Ok(());
        }
        if matches!(tag, 7 | 8) {
            // Packed and unpacked segments can be mixed in one vector.
            if wire == WireType::LengthDelimited {
                // Keep one buffer type when graph attributes recurse through Settings.
                let mut packed = payload(buf)?;
                let mut data: &mut dyn Buf = &mut packed;
                let item = if tag == 7 {
                    WireType::ThirtyTwoBit
                } else {
                    WireType::Varint
                };
                while data.has_remaining() && !self.full() {
                    self.data.merge_field(tag, item, &mut data, ctx.clone())?;
                }
                if data.has_remaining() {
                    self.oversized = true;
                    data.advance(data.remaining());
                }
                return Ok(());
            }
            if self.full() {
                self.oversized = true;
                return skip_field(wire, tag, buf, ctx);
            }
        }
        self.data.merge_field(tag, wire, buf, ctx)
    }
    fn encode_raw(&self, out: &mut impl BufMut) {
        self.data.encode_raw(out)
    }
    fn encoded_len(&self) -> usize {
        self.data.encoded_len()
    }
    fn clear(&mut self) {
        *self = Self::default()
    }
}
