//! Decode raw FP32 initializers straight into their final aligned allocation.
//! Other fields, including raw data preceding the dtype, use the normal decoder.
use super::Tensor;
use prost::{
    DecodeError, Message,
    bytes::{Buf, BufMut},
    encoding::{DecodeContext, WireType, float},
};

#[derive(Clone, Debug, Default)]
pub struct Initializer {
    pub(crate) tensor: Tensor,
    pub(crate) raw_floats: Vec<f32>,
    // Number of bytes remaining in the decoder at the start of raw_data,
    // and its length. Used only while opening the original ONNX source.
    pub(crate) raw_span: Option<(usize, usize)>,
    // These are populated only by the importer, never by the wire decoder.
    pub(crate) resident: bool,
    // The logical ONNX shape differs from the packed slot's physical size.
    pub(crate) packed: Option<(crate::backend::TableFormat, usize)>,
    // Per-channel multipliers already incorporated into a resident filter.
    pub(crate) scales: Vec<u32>,
    pub(crate) table: Option<std::sync::Arc<crate::import::Table>>,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub(crate) cuda_slot: Option<std::sync::Arc<std::sync::OnceLock<usize>>>,
}

// Large projections can pack 32-column CPU panels in place. Reserve only the
// missing columns, keeping the logical tensor length identical on every backend.
fn initializer_capacity(dims: &[i64], len: usize) -> usize {
    if len >= crate::arena::LARGE_MATRIX
        && let &[k, n] = dims
        && let (Ok(k), Ok(n)) = (usize::try_from(k), usize::try_from(n))
        && k >= 128
        && k.is_multiple_of(32)
        && (1024..=256 * 1024).contains(&n)
        && k.checked_mul(n) == Some(len)
        && let Some(cap) = n
            .checked_next_multiple_of(32)
            .and_then(|v| k.checked_mul(v))
        && cap <= isize::MAX as usize / 4
    {
        return cap;
    }
    len
}

impl Initializer {
    pub(crate) fn template(&mut self) -> Self {
        if self.raw_span.is_none() {
            return self.clone();
        }
        let data = std::mem::take(&mut self.raw_floats);
        let copy = self.clone();
        self.raw_floats = data;
        copy
    }

    pub(crate) fn release(&mut self) {
        self.raw_span = None;
        self.resident = true;
        self.raw_floats = Vec::new();
        self.tensor.floats = Vec::new();
        self.tensor.int32_data = Vec::new();
        self.tensor.raw = Default::default();
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            self.cuda_slot = None;
        }
    }

    pub(crate) fn read_words(data: &mut impl Buf, values: &mut Vec<f32>) {
        while data.has_remaining() {
            let words = data.chunk().as_chunks::<4>().0;
            if words.is_empty() {
                // A float straddles two or more file blocks.
                values.push(data.get_f32_le());
            } else {
                values.extend(words.iter().copied().map(f32::from_le_bytes));
                data.advance(words.len() * 4);
            }
        }
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub(crate) fn replace_raw_matrix(&mut self) -> Option<(usize, usize)> {
        self.raw_floats = Vec::new(); // Last raw_data wins, including a streamed replacement.
        self.raw_span = None;
        self.matrix_dims()
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn matrix_dims(&self) -> Option<(usize, usize)> {
        let t = &self.tensor;
        let &[k, n] = t.dims.as_slice() else {
            return None;
        };
        let (k, n) = (usize::try_from(k).ok()?, usize::try_from(n).ok()?);
        (t.dtype == 1
            && t.location == 0
            && t.external.is_empty()
            && !t.name.is_empty()
            && t.raw.is_empty()
            && t.floats.is_empty()
            && k > 0
            && n > 0)
            .then_some((k, n))
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub(crate) fn inline_matrix(&mut self) -> Option<(&mut Vec<f32>, usize)> {
        let (k, n) = self.matrix_dims()?;
        (k.checked_mul(n) == Some(self.raw_floats.len())).then_some((&mut self.raw_floats, n))
    }

    pub(crate) fn name(&self) -> &str {
        &self.tensor.name
    }

    pub(crate) fn name_mut(&mut self) -> &mut String {
        &mut self.tensor.name
    }

    pub fn into_tensor(mut self) -> Tensor {
        if !self.raw_floats.is_empty() {
            if self.tensor.dtype == 1 {
                self.tensor.floats = self.raw_floats;
            } else {
                // A later duplicate data_type overrides the earlier field.
                self.tensor.raw = self
                    .raw_floats
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
            }
        }
        self.tensor
    }
}

impl From<Tensor> for Initializer {
    fn from(tensor: Tensor) -> Self {
        Self {
            tensor,
            ..Self::default()
        }
    }
}

impl Message for Initializer {
    fn merge_field(
        &mut self,
        tag: u32,
        wire: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if tag == 9 {
            self.raw_floats = Vec::new(); // Last raw_data field wins.
            self.raw_span = None;
        }
        if tag != 9 || wire != WireType::LengthDelimited || self.tensor.dtype != 1 {
            return self.tensor.merge_field(tag, wire, buf, ctx);
        }
        let bytes = prost::decode_length_delimiter(&mut *buf)?;
        if bytes > buf.remaining() || bytes > isize::MAX as usize {
            // Prost 0.14 exposes no other constructor for custom messages.
            #[allow(deprecated)]
            return Err(DecodeError::new("invalid initializer byte length"));
        }
        if !bytes.is_multiple_of(4) {
            self.tensor.raw = buf.copy_to_bytes(bytes);
            return Ok(());
        }
        self.tensor.raw = Default::default();
        // Small constants are cheaper to retain than to seek back to.
        if bytes >= 64 * 1024 {
            self.raw_span = Some((buf.remaining(), bytes));
        }
        let mut data = buf.take(bytes);
        let capacity = initializer_capacity(&self.tensor.dims, bytes / 4);
        let mut values = Vec::with_capacity(crate::arena::weight_capacity(capacity));
        Self::read_words(&mut data, &mut values);
        self.raw_floats = values;
        Ok(())
    }

    fn encode_raw(&self, buf: &mut impl BufMut) {
        self.tensor.encode_raw(buf);
        float::encode_packed(9, &self.raw_floats, buf);
    }
    fn encoded_len(&self) -> usize {
        self.tensor.encoded_len() + float::encoded_len_packed(9, &self.raw_floats)
    }
    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn streamed_replacement_releases_the_previous_raw_field() {
        let tensor = Tensor {
            dims: vec![8, 4],
            dtype: 1,
            name: "weights".into(),
            raw: vec![0; 128].into(),
            ..Default::default()
        };
        let mut weight = Initializer::decode(tensor.encode_to_vec().as_slice()).unwrap();
        assert_eq!(weight.raw_floats.len(), 32);
        assert_eq!(weight.replace_raw_matrix(), Some((8, 4)));
        assert_eq!(weight.raw_floats.capacity(), 0);
    }

    #[test]
    fn split_words_preserve_bits_and_ownership() {
        let bits = [0x80000000u32, 0x7f800000, 0xffc00042, 0x3fc00000, 1];
        let wire = Tensor {
            dims: vec![5],
            dtype: 1,
            name: "weights".into(),
            raw: bits.into_iter().flat_map(u32::to_le_bytes).collect(),
            ..Default::default()
        }
        .encode_to_vec();
        for split in 0..=wire.len() {
            let (left, right) = wire.split_at(split);
            let decoded = Initializer::decode(left.chain(right)).unwrap();
            assert!(decoded.tensor.raw.is_empty());
            assert_eq!(decoded.encode_to_vec(), wire);
            let ptr = decoded.raw_floats.as_ptr();
            let tensor = decoded.into_tensor();
            assert_eq!(tensor.floats.as_ptr(), ptr);
            assert_eq!(
                tensor
                    .floats
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                bits
            );
        }
        assert!(Initializer::decode(&wire[..wire.len() - 1]).is_err());
    }

    #[test]
    fn duplicate_fields_and_late_dtype_preserve_raw_data() {
        let raw = [0x4au8, 8, 1, 2, 3, 4, 5, 6, 7, 8];
        let float = [0x10u8, 1];
        let integer = [0x10u8, 7];
        let cases: [[&[u8]; 3]; 3] = [
            [&raw[..], &float[..], &[]],
            [&float, &raw, &integer],
            [&integer, &raw, &[]],
        ];
        for fields in cases {
            let decoded = Initializer::decode(fields.concat().as_slice())
                .unwrap()
                .into_tensor();
            assert_eq!(&decoded.raw[..], &raw[2..]);
        }
        let wire = [&float[..], &raw, &[0x4a, 4, 0, 0, 128, 63]].concat();
        let decoded = Initializer::decode(&wire[..]).unwrap().into_tensor();
        assert_eq!(decoded.floats, [1.]);
        assert!(decoded.raw.is_empty());
    }

    #[test]
    fn panel_alignment_reserves_space_without_extending_the_tensor() {
        let wire = Tensor {
            dims: vec![32, 32],
            dtype: 1,
            raw: vec![0; 4096].into(),
            ..Default::default()
        }
        .encode_to_vec();
        let decoded = Initializer::decode(&wire[..]).unwrap();
        assert_eq!(decoded.encode_to_vec(), wire);
        let values = decoded.into_tensor().floats;
        assert_eq!(values.len(), 1024);
        assert!(values.capacity() >= 1024 + crate::arena::WEIGHT_PADDING);
    }

    #[test]
    fn only_large_matching_matrices_reserve_spare_columns() {
        let len = 16384 * 1025;
        assert_eq!(initializer_capacity(&[16384, 1025], len), 16384 * 1056);
        for dims in [
            &[16384, 1024][..],
            &[16384, 1025, 1],
            &[-1, 1025],
            &[i64::MAX, 1025],
        ] {
            assert_eq!(initializer_capacity(dims, len), len);
        }
        assert_eq!(initializer_capacity(&[2, 1025], 2050), 2050);
        let unaligned = 16385 * 1025;
        assert_eq!(initializer_capacity(&[16385, 1025], unaligned), unaligned);
    }
}
