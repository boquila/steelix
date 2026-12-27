//! Byte tensors are exact in FP32. Keep projection weights packed when possible.
use super::*;
use prost::bytes::Bytes;

pub(super) fn bytes(t: Tensor, len: usize) -> Result<Bytes> {
    let (lo, hi) = match t.dtype {
        2 => (0, 255),
        3 => (-128, 127),
        9 => (0, 1),
        _ => bail!("expected a byte tensor"),
    };
    ensure!(
        (t.raw.is_empty() || t.int32_data.is_empty())
            && t.floats.is_empty()
            && t.ints.is_empty()
            && t.raw.len() + t.int32_data.len() == len
            && (t.dtype != 9 || t.raw.iter().all(|&b| b <= 1))
            && t.int32_data.iter().all(|x| (lo..=hi).contains(x)),
        "invalid byte initializer"
    );
    Ok(if t.raw.is_empty() {
        t.int32_data.into_iter().map(|x| x as u8).collect()
    } else {
        t.raw
    })
}

impl Builder {
    pub(super) fn quant(&mut self, n: &Node, x: Data) -> Result<Data> {
        let x = self.standard(x)?;
        let len = size(&x.shape)?;
        if n.op == "MatMulInteger" {
            return self.integer_product(n, x);
        }
        let dynamic = n.op == "DynamicQuantizeLinear";
        let decode = n.op == "DequantizeLinear";
        let (scale, zero, signed, width, inner) = if dynamic {
            ensure!(
                n.input.len() == 1
                    && n.output.len() == 3
                    && n.attrs.is_empty()
                    && n.output.iter().all(|s| !s.is_empty())
                    && !self.integral.contains(n.arg(0)?)
                    && self.batch.is_none(),
                "expected one independent float tensor and three quantization outputs"
            );
            let params = self.alloc(vec![2], false)?;
            self.emit(&params, vec![x.id], Op::QuantizationRange { len });
            let mut ids = [0; 2];
            for (from, id) in ids.iter_mut().enumerate() {
                let d = self.alloc(vec![], false)?;
                *id = d.id;
                self.emit(
                    &d,
                    vec![params.id],
                    Op::Copy {
                        rows: 1,
                        width: 1,
                        from,
                        to: 0,
                        src_pitch: 2,
                        dst_pitch: 1,
                    },
                );
                self.values.insert(n.output[from + 1].clone(), d);
            }
            self.bytes.insert(n.output[2].clone(), false);
            self.integral.insert(n.output[2].clone());
            (ids[0], ids[1], false, 1, 1)
        } else {
            ensure!(
                matches!(n.input.len(), 2 | 3)
                    && n.attrs.iter().all(|a| a.name == "axis")
                    && !self.integral.contains(n.arg(1)?)
                    && (if decode {
                        self.bytes.contains_key(n.arg(0)?)
                    } else {
                        !self.integral.contains(n.arg(0)?)
                    }),
                "expected scalar or per-axis byte quantization"
            );
            let s = self.get(n.arg(1)?)?;
            let (width, inner) = if size(&s.shape)? == 1 {
                (1, 1)
            } else {
                let axis = axis(n.int("axis", 1), x.shape.len())?;
                ensure!(s.shape == [x.shape[axis]], "expected one scale per channel");
                (x.shape[axis], size(&x.shape[axis + 1..])?)
            };
            let (zero, signed) = if let Some(key) = n.input.get(2).filter(|s| !s.is_empty()) {
                let d = self.get(key)?;
                let signed = *self.bytes.get(key).context("expected byte zero point")?;
                ensure!(
                    d.shape == s.shape && (!decode || self.bytes.get(n.arg(0)?) == Some(&signed)),
                    "mismatched quantization parameters"
                );
                (d.id, signed)
            } else {
                (self.buffer(vec![0.; width]), false)
            };
            (s.id, zero, signed, width, inner)
        };
        if !decode {
            self.bytes.insert(n.output[0].clone(), signed);
            self.integral.insert(n.output[0].clone());
        }
        let d = self.alloc(x.shape, false)?;
        self.emit(
            &d,
            vec![x.id, scale, zero],
            Op::LinearQuantization {
                width,
                inner,
                signed: (!decode).then_some(signed),
            },
        );
        Ok(d)
    }

    fn integer_product(&mut self, node: &Node, a: Data) -> Result<Data> {
        ensure!(
            matches!(node.input.len(), 2..=4) && node.attrs.is_empty(),
            "expected byte matrices and optional zero points"
        );
        let b = self.standard(self.get(node.arg(1)?)?)?;
        size(&b.shape)?;
        let (shape, [m, k, n]) = matrix_shape(a.shape, &b.shape)?;
        let mut zeros = [0; 2];
        for (i, dst) in zeros.iter_mut().enumerate() {
            let signed = *self
                .bytes
                .get(node.arg(i)?)
                .context("expected byte matrix")?;
            *dst = if let Some(key) = node.input.get(i + 2).filter(|s| !s.is_empty()) {
                let z = self.get(key)?;
                ensure!(
                    self.bytes.get(key) == Some(&signed)
                        && (size(&z.shape)? == 1 || z.shape == [[m, n][i]]),
                    "expected scalar or per-row/per-column zero points"
                );
                z.id
            } else {
                self.buffer(vec![0.])
            };
        }
        let [az, bz] = zeros;
        let row_zero = self.plan.slots[az].size != 1;
        let column_zero = self.plan.slots[bz].size != 1;
        let d = self.alloc(shape, false)?;
        if k.is_multiple_of(4)
            && b.shape.len() == 2
            && !row_zero
            && !self.bytes[node.arg(0)?]
            && let (Ok(w), Ok(z)) = (self.static_data(b.id), self.static_data(bz))
            && let Some(data) = pack(w, z, k, n)
        {
            let weights = self.buffer(data);
            self.emit(
                &d,
                vec![a.id, weights, az],
                Op::PackedMatMulInteger { k, n },
            );
        } else {
            self.emit(
                &d,
                vec![a.id, b.id, az, bz],
                Op::MatMulInteger {
                    m,
                    k,
                    n,
                    row_zero,
                    column_zero,
                },
            );
        }
        Ok(d)
    }
}

// Fold the right zero point into each weight. With the signed column sums
// available, a single correction per output accounts for the left zero point.
fn pack(w: &[f32], zero: &[f32], k: usize, n: usize) -> Option<Vec<f32>> {
    let mut dst = vec![0.; (k / 4 + 1) * n];
    let (groups, sums) = bytemuck::cast_slice_mut::<_, i32>(&mut dst).split_at_mut(k / 4 * n);
    for (row, block) in groups.chunks_exact_mut(n).zip(w.chunks_exact(4 * n)) {
        for j in 0..n {
            let z = zero[if zero.len() == 1 { 0 } else { j }] as i32;
            let mut bytes = [0; 4];
            for i in 0..4 {
                let v = i8::try_from(block[i * n + j] as i32 - z).ok()?;
                sums[j] = sums[j].wrapping_add(i32::from(v));
                bytes[i] = v as u8;
            }
            row[j] = i32::from_le_bytes(bytes);
        }
    }
    Some(dst)
}
