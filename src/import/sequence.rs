//! Sequence operations with static lengths and no key/value cache.
use super::*;

impl Builder {
    pub(super) fn sequence(&mut self, n: &Node, x: Data) -> Result<Data> {
        let x = self.standard(x)?;
        size(&x.shape)?;
        let rank = x.shape.len();
        let (op, src) = match n.op.as_str() {
            "CumSum" => {
                let &[a] = self.integers(n.arg(1)?)? else {
                    bail!("expected scalar CumSum axis")
                };
                let a = axis(a, rank)?;
                ensure!(
                    n.int("exclusive", 0) == 0
                        && n.int("reverse", 0) == 0
                        && (a != 0 || self.batch.is_none()),
                    "requires forward inclusive CumSum along an independent axis"
                );
                (
                    Op::CumSum {
                        width: x.shape[a],
                        inner: size(&x.shape[a + 1..])?,
                    },
                    vec![x.id],
                )
            }
            "SimplifiedLayerNormalization" | "SkipSimplifiedLayerNormalization" => {
                let width = *x.shape.last().context("missing normalization axis")?;
                let residual = n.op == "SkipSimplifiedLayerNormalization";
                let scale = self.get(n.arg(if residual { 2 } else { 1 })?)?;
                let epsilon = n.attr("epsilon").map_or(1e-5, |a| a.f);
                ensure!(
                    (if residual {
                        matches!(n.input.len(), 3 | 4)
                    } else {
                        n.input.len() == 2
                    }) && n.int("stash_type", 1) == 1
                        && axis(n.int("axis", -1), rank)? == rank - 1
                        && scale.shape == [width]
                        && epsilon.is_finite()
                        && epsilon >= 0.0,
                    "requires last-axis FP32 scale"
                );
                let mut sum = x.clone();
                if residual {
                    ensure!(
                        matches!(rank, 2 | 3)
                            && n.output.len() <= 4
                            && n.output.iter().skip(1).take(2).all(String::is_empty),
                        "expected inference-only skip normalization"
                    );
                    for index in [1, 3] {
                        if index == 3 && n.input.get(index).is_none_or(String::is_empty) {
                            continue;
                        }
                        let rhs = self.standard(self.get(n.arg(index)?)?)?;
                        ensure!(
                            if index == 1 {
                                rhs.shape == x.shape
                            } else {
                                rhs.shape == [width]
                            },
                            "bad skip or bias shape"
                        );
                        let (shape, [a, b]) = broadcast(self, [&sum, &rhs])?;
                        let d = self.alloc(shape.clone(), false)?;
                        self.emit(
                            &d,
                            vec![sum.id, rhs.id],
                            Op::Binary {
                                kind: Binary::Add,
                                shape,
                                a,
                                b,
                            },
                        );
                        sum = d;
                    }
                    if let Some(key) = n.output.get(3).filter(|k| !k.is_empty()) {
                        self.values.insert(key.clone(), sum.clone());
                    }
                }
                (Op::RmsNorm { width, epsilon }, vec![sum.id, scale.id])
            }
            "RotaryEmbedding" => {
                let &[batch, tokens, hidden] = x.shape.as_slice() else {
                    bail!("expected [batch, tokens, hidden]")
                };
                let pos = self.get(n.arg(1)?)?;
                let cos = self.get(n.arg(2)?)?;
                let sin = self.get(n.arg(3)?)?;
                let &[positions, half] = cos.shape.as_slice() else {
                    bail!("expected [positions, half width] cosine table")
                };
                size(&cos.shape)?;
                let width = half.checked_mul(2).context("rotary width overflow")?;
                let heads = hidden / width;
                ensure!(
                    n.input.len() == 4
                        && sin.shape == cos.shape
                        && pos.shape == [batch, tokens]
                        && self.integral.contains(n.arg(1)?)
                        && hidden.is_multiple_of(width)
                        && n.int("interleaved", 0) == 0
                        && [0, heads as i64].contains(&n.int("num_heads", 0))
                        && [0, width as i64].contains(&n.int("rotary_embedding_dim", 0))
                        && n.attrs.iter().all(|a| matches!(
                            a.name.as_str(),
                            "interleaved" | "num_heads" | "rotary_embedding_dim"
                        )),
                    "expected full-width split-half rotary embedding"
                );
                (
                    Op::RotaryEmbedding {
                        heads,
                        width,
                        positions,
                    },
                    vec![x.id, pos.id, cos.id, sin.id],
                )
            }
            "MultiHeadAttention" => {
                let &[batch, tokens, hidden] = x.shape.as_slice() else {
                    bail!("expected [batch, tokens, hidden]")
                };
                let heads = usize::try_from(n.int("num_heads", 0))?;
                ensure!(
                    heads > 0 && hidden.is_multiple_of(heads),
                    "invalid attention head count"
                );
                let width = hidden / heads;
                let scale = n
                    .attr("scale")
                    .map_or_else(|| 1. / (width as f32).sqrt(), |a| a.f);
                ensure!(
                    scale.is_finite()
                        && n.input
                            .iter()
                            .enumerate()
                            .all(|(i, name)| i <= 2 || i == 5 || name.is_empty())
                        && n.attrs
                            .iter()
                            .all(|a| matches!(a.name.as_str(), "num_heads" | "scale")),
                    "unsupported attention options"
                );
                let k = self.get(n.arg(1)?)?;
                let v = self.get(n.arg(2)?)?;
                let bias = self.standard(self.get(n.arg(5)?)?)?;
                ensure!(
                    k.shape == x.shape
                        && v.shape == x.shape
                        && bias.shape == [batch, heads, tokens, tokens],
                    "expected equal query, key, value shapes and a dense attention bias"
                );
                let shared = |id| self.shared_head(id, batch, tokens, heads, width);
                let (kv_heads, key, value) = match (shared(k.id), shared(v.id)) {
                    (Some(key), Some(value)) => (1, key, value),
                    _ => (heads, k.id, v.id),
                };
                (
                    Op::MultiHeadAttention {
                        batch,
                        tokens,
                        heads,
                        kv_heads,
                        width,
                        scale,
                    },
                    vec![x.id, key, value, bias.id],
                )
            }
            _ => unreachable!(),
        };
        let d = self.alloc(x.shape, false)?;
        self.emit(&d, src, op);
        Ok(d)
    }

    // Some exporters explicitly repeat one K/V head before attention. Skip
    // both copies when the transpose and every row of the index map agree.
    fn shared_head(
        &self,
        id: usize,
        batch: usize,
        tokens: usize,
        heads: usize,
        width: usize,
    ) -> Option<usize> {
        let producer = |slot| self.plan.steps.iter().rev().find(|step| step.dst == slot);
        let transpose = producer(id)?;
        let Op::Permute { shape, strides } = &transpose.op else {
            return None;
        };
        if shape != &[batch, tokens, heads, width]
            || strides != &[heads * tokens * width, width, tokens * width, 1]
        {
            return None;
        }
        let expand = producer(transpose.src[0])?;
        let Op::Remap { inner } = expand.op else {
            return None;
        };
        let indices = self.plan.slots[expand.src[1]].initial.as_deref()?;
        (inner == tokens * width
            && self.plan.slots[expand.src[0]].size == batch * inner
            && indices.len() == batch * heads
            && indices
                .iter()
                .enumerate()
                .all(|(i, &v)| v == (i / heads) as f32))
        .then_some(expand.src[0])
    }
}
