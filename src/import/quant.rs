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

// Encode finite IEEE binary16 values without rounding. A subnormal is an
// integer number of 2^-24 units, including either sign of zero.
fn fp16_bits(v: f32) -> Option<u32> {
    let magnitude = v.abs().to_bits();
    let sign = (v.to_bits() >> 16) & 0x8000;
    if magnitude < (113 << 23) {
        let units = v.abs() * 16_777_216.;
        let bits = units as u32;
        (bits as f32 == units).then_some(sign | bits)
    } else {
        (magnitude < (143 << 23) && magnitude & 8191 == 0)
            .then(|| sign | ((magnitude >> 13) - (112 << 10)))
    }
}

impl Builder {
    // The packed RHS includes its zero point. Only a direct initializer
    // or the implicit zero can be guaranteed unchanged across batches.
    // The left zero point may vary, but must remain a scalar.
    pub(super) fn fixed_quantization(&self, n: &Node, producers: &HashMap<&String, &Node>) -> bool {
        let direct = |key: &String| {
            self.values.get(key).filter(|data| {
                self.bytes.contains_key(key) && self.plan.slots[data.id].initial.is_some()
            })
        };
        let zero = |i: usize| n.input.get(i).filter(|key| !key.is_empty());
        zero(3).is_none_or(|key| direct(key).is_some())
            && zero(2).is_none_or(|key| {
                direct(key).is_some_and(|data| self.plan.slots[data.id].size == 1)
                    || n.input
                        .first()
                        .and_then(|a| producers.get(a))
                        .is_some_and(|op| {
                            op.op == "DynamicQuantizeLinear" && op.output.get(2) == Some(key)
                        })
            })
    }

    // Keep byte matrices packed. When the same FP32 table is transposed
    // for a projection, share the CPU's 32-column panels if every value
    // has an exact representation in the same 16-bit format.
    pub(super) fn table<'a>(
        &mut self,
        name: &String,
        t: &mut Tensor,
        nodes: &'a [Node],
        uses: &HashMap<&String, usize>,
        skip: &mut HashSet<&'a String>,
    ) -> Result<Option<(Data, TableFormat)>> {
        let &[rows, cols] = t.dims.as_slice() else {
            return Ok(None);
        };
        let count = uses.get(name).copied().unwrap_or_default();
        if rows <= 0
            || cols <= 0
            || !matches!((t.dtype, count), (1, 2) | (2 | 3, 1))
            || !nodes.iter().any(|n| match n.op.as_str() {
                "Gather" => {
                    n.input.len() == 2
                        && n.input[0] == *name
                        && matches!(n.int("axis", 0), 0 | -2)
                        && (t.dtype == 1 || cols % 4 == 0)
                }
                "MatMulInteger" => t.dtype != 1 && rows % 4 == 0 && n.input.get(1) == Some(name),
                _ => false,
            })
        {
            return Ok(None);
        }
        let shape = dims(&t.dims)?;
        let len = size(&shape)?;
        if t.dtype != 1 {
            self.integral.insert(name.to_owned());
            let signed = t.dtype == 3;
            self.bytes.insert(name.to_owned(), signed);
            let raw = bytes(std::mem::take(t), len)?;
            return Ok(Some((
                self.packed_blocks(&raw, shape)?,
                TableFormat::Byte { signed },
            )));
        }
        if rows < 16 || t.floats.len() != len {
            return Ok(None);
        }
        let Some(transpose) = nodes.iter().find(|n| {
            n.op == "Transpose"
                && n.input.len() == 1
                && n.input[0] == *name
                && n.output.len() == 1
                && n.list("perm", &[1, 0]) == [1, 0]
        }) else {
            return Ok(None);
        };
        let transposed = &transpose.output[0];
        if uses.get(transposed) != Some(&1)
            || !nodes
                .iter()
                .any(|n| n.op == "MatMul" && n.input.get(1) == Some(transposed))
        {
            return Ok(None);
        }
        let fp16 = t.floats.iter().any(|v| v.to_bits() & 65535 != 0);
        if fp16 && !t.floats.iter().all(|&v| fp16_bits(v).is_some()) {
            return Ok(None);
        }
        let format = TableFormat::Half { fp16 };
        let cols = cols as usize;
        // Pack one panel at a time toward the front of the existing buffer.
        let panels = (rows as usize).div_ceil(32);
        let mut panel = vec![0u32; 16 * cols];
        for i in 0..panels {
            let from = i * 32 * cols;
            let src = &t.floats[from..];
            panel.fill(0);
            for (j, row) in src.chunks_exact(cols).take(32).enumerate() {
                for (k, &v) in row.iter().enumerate() {
                    let bits = if fp16 {
                        fp16_bits(v).unwrap()
                    } else {
                        v.to_bits() >> 16
                    };
                    panel[k * 16 + j % 16] |= bits << (j / 16 * 16);
                }
            }
            t.floats[from / 2..][..16 * cols].copy_from_slice(bytemuck::cast_slice(&panel));
        }
        t.floats.truncate(panels * 16 * cols);
        t.floats.shrink_to_fit();
        let data = Data {
            id: self.buffer(std::mem::take(&mut t.floats)),
            shape,
            nhwc: false,
        };
        self.packed
            .insert(transposed.clone(), (data.clone(), format));
        skip.insert(transposed);
        Ok(Some((data, format)))
    }

    pub(super) fn table_op(&mut self, n: &Node) -> Result<Option<Data>> {
        let key = match n.op.as_str() {
            "Gather" => n.arg(0)?,
            "MatMul" => n.arg(1)?,
            _ => return Ok(None),
        };
        let Some((table, format)) = self.packed.get(key) else {
            return Ok(None);
        };
        let format = *format;
        let id = table.id;
        let &[rows, k] = table.shape.as_slice() else {
            bail!("expected a packed matrix")
        };
        let gather = n.op == "Gather";
        let mut input = self.standard(self.get(n.arg(usize::from(gather))?)?)?;
        if gather {
            size(&input.shape)?;
            input.shape.push(k);
            let d = self.alloc(input.shape, false)?;
            self.emit(
                &d,
                vec![id, input.id],
                Op::PackedGather {
                    width: rows,
                    inner: k,
                    format,
                },
            );
            Ok(Some(d))
        } else {
            let (shape, _) = matrix_shape(input.shape, &[k, rows])?;
            let d = self.alloc(shape, false)?;
            let TableFormat::Half { fp16 } = format else {
                bail!("expected a 16-bit projection")
            };
            self.emit(
                &d,
                vec![input.id, id],
                Op::HalfProjection { k, n: rows, fp16 },
            );
            Ok(Some(d))
        }
    }

    pub(super) fn packed_blocks(&mut self, bytes: &[u8], shape: Dims) -> Result<Data> {
        let (words, tail) = bytes.as_chunks::<4>();
        ensure!(tail.is_empty(), "expected whole packed words");
        let id = self.buffer(words.iter().copied().map(f32::from_le_bytes).collect());
        Ok(Data {
            id,
            shape,
            nhwc: false,
        })
    }

    pub(super) fn block_product(&mut self, node: &Node, a: Data) -> Result<Data> {
        let a = self.standard(a)?;
        let k = usize::try_from(node.int("K", 0))?;
        let n = usize::try_from(node.int("N", 0))?;
        let block = usize::try_from(node.int("block_size", 0))?;
        let bits = usize::try_from(node.int("bits", 4))?;
        let optional = |i: usize| node.input.get(i).filter(|s| !s.is_empty());
        size(&a.shape)?;
        ensure!(
            matches!(node.input.len(), 3..=6)
                && optional(4).is_none()
                && a.shape.last() == Some(&k)
                && n > 0
                && !self.integral.contains(node.arg(0)?)
                && !self.integral.contains(node.arg(2)?)
                && (16..=MAX_ELEMENTS).contains(&block)
                && block.is_power_of_two()
                && matches!(bits, 2 | 4 | 8)
                && block.checked_mul(bits).is_some()
                && node.int("weight_prepacked", 0) == 0
                && (0..=4).contains(&node.int("accuracy_level", 0))
                && node.attrs.iter().all(|a| matches!(
                    a.name.as_str(),
                    "K" | "N" | "bits" | "block_size" | "accuracy_level" | "weight_prepacked"
                )),
            "expected contiguous packed 2, 4 or 8 bit projection blocks"
        );
        let blocks = k.div_ceil(block);
        let key = node.arg(1)?;
        let w = if let Some((data, _)) = self.packed.get(key) {
            data.clone()
        } else {
            ensure!(
                self.bytes.get(key) == Some(&false),
                "expected unsigned packed weights"
            );
            let data = self.get(key)?;
            let raw: Vec<_> = self
                .static_data(data.id)?
                .iter()
                .map(|&v| v as u8)
                .collect();
            self.packed_blocks(&raw, data.shape)?
        };
        let s = self.get(node.arg(2)?)?;
        let param_shape = |d: &Data, count| d.shape == [n, count] || d.shape == [n * count];
        ensure!(
            w.shape == [n, blocks, block * bits / 8] && param_shape(&s, blocks),
            "bad weight or scale shape"
        );
        let mut src = vec![a.id, w.id, s.id];
        if let Some(key) = optional(3) {
            let z = self.get(key)?;
            if self.bytes.get(key) == Some(&false) {
                let per_byte = 8 / bits;
                let stride = blocks.div_ceil(per_byte);
                ensure!(param_shape(&z, stride), "bad packed zero point shape");
                let data = self.static_data(z.id)?;
                let mut zeros = Vec::with_capacity(n * blocks);
                for row in data.chunks_exact(stride) {
                    for j in 0..blocks {
                        let byte = row[j / per_byte] as u32;
                        zeros.push(((byte >> (j % per_byte * bits)) & ((1 << bits) - 1)) as f32);
                    }
                }
                src.push(self.buffer(zeros));
            } else {
                ensure!(
                    !self.integral.contains(key) && param_shape(&z, blocks),
                    "bad float zero point shape"
                );
                src.push(z.id);
            }
        }
        let mut shape = a.shape;
        *shape.last_mut().unwrap() = n;
        let d = self.alloc(shape, false)?;
        let zero_points = src.len() == 4;
        self.emit(
            &d,
            src,
            Op::MatMulNBits {
                k,
                n,
                bits,
                block,
                zero_points,
            },
        );
        if let Some(key) = optional(5) {
            let bias = self.get(key)?;
            ensure!(
                !self.integral.contains(key) && bias.shape == [n],
                "expected projection bias"
            );
            return self.add(d, bias);
        }
        Ok(d)
    }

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
        let key = node.arg(1)?;
        let (b, raw) = if let Some((b, _)) = self.packed.remove(key) {
            self.private_weights.insert(b.id);
            (b, true)
        } else {
            (self.standard(self.get(key)?)?, false)
        };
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
        let signed = self.bytes[key];
        let byte = |w: &[f32], i: usize| {
            let v = w[i / 4].to_le_bytes()[i % 4];
            if signed {
                i32::from(v as i8)
            } else {
                i32::from(v)
            }
        };
        let packable =
            k.is_multiple_of(4) && b.shape.len() == 2 && !row_zero && !self.bytes[node.arg(0)?];
        if raw
            && self.plan.slots[b.id]
                .initial
                .as_ref()
                .is_some_and(Vec::is_empty)
        {
            ensure!(packable, crate::backend::Repack);
            // The original allocation includes one column sum per output.
            self.plan.slots[b.id].size = (k / 4 + 1) * n;
            self.emit(&d, vec![a.id, b.id, az], Op::PackedMatMulInteger { k, n });
        } else if packable
            && let (Ok(w), Ok(z)) = (self.static_data(b.id), self.static_data(bz))
            && let Some(data) = pack(z, k, n, |i| if raw { byte(w, i) } else { w[i] as i32 })
        {
            let weights = self.repack(b.id, data);
            self.emit(
                &d,
                vec![a.id, weights, az],
                Op::PackedMatMulInteger { k, n },
            );
        } else {
            if raw {
                // An asymmetric zero point may put a centered value outside i8.
                let w = self.static_data(b.id)?;
                let values = (0..k * n).map(|i| byte(w, i) as f32).collect();
                self.repack(b.id, values);
            }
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
fn pack(zero: &[f32], k: usize, n: usize, weight: impl Fn(usize) -> i32) -> Option<Vec<f32>> {
    let mut dst = vec![0.; (k / 4 + 1) * n];
    let (groups, sums) = bytemuck::cast_slice_mut::<_, i32>(&mut dst).split_at_mut(k / 4 * n);
    for (g, row) in groups.chunks_exact_mut(n).enumerate() {
        for j in 0..n {
            let z = zero[if zero.len() == 1 { 0 } else { j }] as i32;
            let mut bytes = [0; 4];
            for (i, dst) in bytes.iter_mut().enumerate() {
                let v = i8::try_from(weight((g * 4 + i) * n + j) - z).ok()?;
                sums[j] = sums[j].wrapping_add(i32::from(v));
                *dst = v as u8;
            }
            row[j] = i32::from_le_bytes(bytes);
        }
    }
    Some(dst)
}
