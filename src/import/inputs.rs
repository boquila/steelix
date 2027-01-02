//! Pack multiple logical feeds into a single preallocated backend input.
//! Single-input graphs keep their original layout and avoid the split.
use super::*;
use crate::value::ElementType;

#[derive(Debug)]
pub(crate) enum Check {
    Extent {
        offset: usize,
        expected: usize,
    },
    Bounds {
        range: std::ops::Range<usize>,
        width: usize,
    },
    Prefix {
        range: std::ops::Range<usize>,
        width: usize,
        inner: usize,
    },
}

impl Check {
    pub(crate) fn validate(&self, data: &[f32]) -> Result<()> {
        match self {
            Self::Extent { offset, expected } => ensure!(
                data[*offset] as usize == *expected,
                "expected input extent {expected}, got {}",
                data[*offset]
            ),
            Self::Bounds { range, width } => {
                let bound = *width as i64;
                ensure!(
                    data[range.clone()]
                        .iter()
                        .all(|&x| (-bound..bound).contains(&(x as i64))),
                    "gather index out of bounds"
                );
            }
            Self::Prefix {
                range,
                width,
                inner,
            } => {
                // The device uses FP32 storage for indices. Reject loss of an
                // integer in the middle of a prefix, even if later terms cancel.
                for slab in data[range.clone()].chunks_exact(width * inner) {
                    for i in 0..*inner {
                        let mut sum = 0i64;
                        for &v in slab[i..].iter().step_by(*inner) {
                            sum = sum.checked_add(v as i64).context("CumSum overflow")?;
                            ensure!(
                                sum as f32 as i128 == sum as i128,
                                "CumSum prefix is not exact in FP32"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct Lookup {
    table: std::sync::Arc<external::Table>,
    indices: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
}

impl Lookup {
    pub(crate) fn gather(&self, data: &mut [f32]) -> Result<()> {
        let (inputs, rest) = data.split_at_mut(self.rows.start);
        let rows = rest[..self.rows.len()].chunks_exact_mut(self.table.width);
        for (&value, out) in inputs[self.indices.clone()].iter().zip(rows) {
            let index = axis(value as i64, self.table.rows)?;
            self.table.copy(index, out);
        }
        Ok(())
    }
}

impl Builder {
    // Resolve direct index consumers once, before slot reuse. The inference
    // loop sees only checks needed by this graph, with fixed slice offsets.
    pub(super) fn checks(&mut self, inputs: &[Outlet]) -> Result<Vec<Check>> {
        let mut checks = Vec::new();
        let mut offset = 0;
        for input in inputs {
            let end = offset + input.shape().iter().product::<usize>();
            // A cast from a Boolean to an integer can retain the original slot.
            let integral = input.element_type() != ElementType::Float32;
            let id = self
                .values
                .get(input.name())
                .context("missing graph input")?
                .id;
            if integral && let Some(expected) = self.input_extents.remove(&id) {
                checks.push(Check::Extent { offset, expected });
            }
            for step in &self.plan.steps {
                let range = offset..end;
                if let Some(width) = step.op.gather_width()
                    && step.src[1] == id
                {
                    ensure!(integral, "expected integer indices for {}", input.name());
                    checks.push(Check::Bounds { range, width });
                } else if integral
                    && let Op::CumSum { width, inner } = step.op
                    && step.src[0] == id
                {
                    checks.push(Check::Prefix {
                        range,
                        width,
                        inner,
                    });
                }
            }
            offset = end;
        }
        ensure!(
            self.input_extents.is_empty(),
            "expected fixed extents or scalar integer inputs"
        );
        Ok(checks)
    }

    pub(super) fn inputs<'a>(
        &mut self,
        values: &[Value],
        first_shape: Option<Dims>,
        named: &HashMap<String, Dims>,
        batch: Option<(usize, usize)>,
        tables: Vec<(&'a Node, std::sync::Arc<external::Table>)>,
        skip: &mut HashSet<&'a String>,
    ) -> Result<(Vec<Outlet>, Vec<Lookup>)> {
        let feeds: Vec<_> = values
            .iter()
            .filter(|x| {
                !self.values.contains_key(&x.name)
                    && !self.ints.contains_key(&x.name)
                    && !self.packed.contains_key(&x.name)
            })
            .collect();
        ensure!(!feeds.is_empty(), "graph has no inputs");
        for name in named.keys() {
            ensure!(
                feeds.iter().any(|x| x.name == *name),
                "unknown input shape override {name}"
            );
        }
        let mut inputs = Vec::with_capacity(feeds.len());
        let mut slots = Vec::with_capacity(feeds.len());
        let mut total = 0usize;
        for (i, x) in feeds.into_iter().enumerate() {
            ensure!(
                !self.values.contains_key(&x.name),
                "duplicate graph input {}",
                x.name
            );
            let ty =
                x.ty.as_ref()
                    .and_then(|t| t.tensor.as_ref())
                    .context("missing input tensor type")?;
            let element = ElementType::try_from(ty.elem)?;
            ensure!(element != ElementType::UInt8, "unsupported UINT8 input");
            let declared = &ty.shape.as_ref().context("missing input shape")?.dims;
            let supplied = named
                .get(&x.name)
                .or(if i == 0 { first_shape.as_ref() } else { None });
            let mut shape = supplied.cloned().unwrap_or_else(|| {
                declared
                    .iter()
                    .map(|d| d.value.unwrap_or(0) as usize)
                    .collect()
            });
            let mut specialize = false;
            if let Some((requested, b)) = batch {
                ensure!(
                    b > 0 && !shape.is_empty() && !declared.is_empty(),
                    "invalid batch"
                );
                // A smaller execution tile must not change the caller's shape.
                ensure!(
                    supplied.is_none() || shape[0] == requested,
                    "expected batch {requested} for input {}",
                    x.name
                );
                specialize = declared[0].value == Some(1) && b != 1;
                if specialize {
                    self.batch = Some(b);
                }
                shape[0] = b;
            }
            ensure!(
                shape.len() == declared.len()
                    && declared
                        .iter()
                        .zip(&shape)
                        .enumerate()
                        .all(|(idx, (d, &v))| idx == 0 && specialize
                            || d.value.is_none_or(|n| n == v as i64)),
                "input shape conflicts with model for {}",
                x.name
            );
            // A concrete zero-length input (e.g. an empty sequence) has
            // shape but no payload. An unresolved dimension still needs a size.
            let data = if shape.contains(&0)
                && (supplied.is_some() || declared.iter().all(|d| d.value.is_some()))
            {
                size_allow_empty(&shape)?;
                Data {
                    id: self.buffer(Vec::new()),
                    shape: shape.clone(),
                    nhwc: false,
                }
            } else {
                self.alloc(shape.clone(), false)
                    .with_context(|| format!("specify dynamic dimensions for {}", x.name))?
            };
            total = total
                .checked_add(self.plan.slots[data.id].size)
                .context("input size overflow")?;
            if element != ElementType::Float32 {
                self.integral.insert(x.name.clone());
            }
            inputs.push(Outlet::typed(x.name.clone(), shape, element));
            slots.push(data.clone());
            self.values.insert(x.name.clone(), data);
        }
        ensure!(total > 0, "graph has no input data");
        let mut lookups = Vec::new();
        let mut packed = None;
        for (node, table) in tables {
            let input = node.arg(1)?;
            let pos = inputs
                .iter()
                .position(|v| {
                    v.name() == input
                        && matches!(v.element_type(), ElementType::Int32 | ElementType::Int64)
                })
                .context("expected integer Gather input")?;
            let offset = slots[..pos]
                .iter()
                .map(|d| self.plan.slots[d.id].size)
                .sum::<usize>();
            let count = self.plan.slots[slots[pos].id].size;
            if let Some((bytes, signed)) = table.as_bytes() {
                // Keep small, heavily reused tables on device. Each expanded
                // lookup would cost four bytes per value in the input upload.
                let keep = table.rows <= count.saturating_mul(4) && table.width.is_multiple_of(4);
                let key = if keep { node.arg(0)? } else { &node.output[0] };
                self.bytes.insert(key.to_owned(), signed);
                self.integral.insert(key.to_owned());
                if keep {
                    let data = self.packed_blocks(bytes, vec![table.rows, table.width])?;
                    self.packed
                        .insert(key.to_owned(), (data, TableFormat::Byte { signed }));
                    continue;
                }
            }
            skip.insert(&node.output[0]);
            // The input slot separates the caller's feeds from computed values,
            // including lifted table rows that can themselves become indices.
            if packed.is_none() {
                packed = Some(self.alloc(vec![total], false)?);
            }
            let mut shape = slots[pos].shape.clone();
            shape.push(table.width);
            let row = self.alloc(shape, false)?;
            let end = total
                .checked_add(self.plan.slots[row.id].size)
                .context("packed input too large")?;
            lookups.push(Lookup {
                table,
                indices: offset..offset + count,
                rows: total..end,
            });
            slots.push(row.clone());
            ensure!(
                self.values.insert(node.output[0].clone(), row).is_none(),
                "duplicate Gather output"
            );
            total = end;
        }
        let source = if slots.len() == 1 {
            slots.pop().unwrap()
        } else {
            let packed = if let Some(mut slot) = packed {
                slot.shape[0] = total;
                self.plan.slots[slot.id].size = size(&slot.shape)?;
                slot
            } else {
                self.alloc(vec![total], false)?
            };
            let mut offset = 0;
            for d in slots {
                let width = self.plan.slots[d.id].size;
                if width == 0 {
                    continue;
                }
                self.emit(
                    &d,
                    vec![packed.id],
                    Op::Copy {
                        rows: 1,
                        width,
                        from: offset,
                        to: 0,
                        src_pitch: total,
                        dst_pitch: width,
                    },
                );
                offset += width;
            }
            packed
        };
        self.plan.input = source.id;
        self.plan.input_shape = source.shape;
        Ok((inputs, lookups))
    }
}

#[cfg(feature = "wgpu")]
impl ImportedPlan {
    // Call before storage reuse. Input slots precede the packed input (or are
    // the input itself). Their indices are checked by Inputs::prepare_with.
    // Initializers are checked at import. Only computed indices need a device check.
    pub(crate) fn computed_gathers(&self) -> Vec<usize> {
        let plan = &self.0;
        let mut checks = Vec::new();
        for (i, step) in plan.steps.iter().enumerate() {
            let Some(width) = step.op.gather_width() else {
                continue;
            };
            let id = step.src[1];
            if id <= plan.input || plan.slots[id].initial.is_some() {
                continue;
            }
            // TopK lowers to indices followed by a gather over that same axis.
            if let Some(prev) = plan.steps[..i].last()
                && prev.dst == id
                && matches!(prev.op, Op::TopK { width: n, .. } if n <= width)
            {
                continue;
            }
            checks.push(i);
        }
        checks
    }
}
