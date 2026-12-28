//! Sequence operations with concrete token counts.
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
                        sum = self.add(sum, rhs)?;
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
            "GroupQueryAttention" => self.grouped(n, &x)?,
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

    fn grouped(&mut self, n: &Node, q: &Data) -> Result<(Op, Vec<usize>)> {
        let &[batch, tokens, hidden] = q.shape.as_slice() else {
            bail!("expected [batch, tokens, hidden]")
        };
        let heads = usize::try_from(n.int("num_heads", 0))?;
        let kv = usize::try_from(n.int("kv_num_heads", 0))?;
        let window = n.int("local_window_size", -1);
        let softcap = n.attr("softcap").map_or(0., |a| a.f);
        ensure!(
            heads > 0
                && kv > 0
                && heads.is_multiple_of(kv)
                && hidden.is_multiple_of(heads)
                && n.output.len() <= 3
                && n.input.iter().skip(7).all(String::is_empty)
                && (window == -1 || window > 0)
                && softcap.is_finite()
                && softcap >= 0.
                && n.int("do_rotary", 0) == 0
                && n.int("rotary_interleaved", 0) == 0
                && n.attrs.iter().all(|a| matches!(
                    a.name.as_str(),
                    "num_heads"
                        | "kv_num_heads"
                        | "scale"
                        | "local_window_size"
                        | "softcap"
                        | "do_rotary"
                        | "rotary_interleaved"
                )),
            "unsupported grouped attention configuration"
        );
        let width = hidden / heads;
        let scale = n
            .attr("scale")
            .filter(|a| a.f != 0.)
            .map_or_else(|| 1. / (width as f32).sqrt(), |a| a.f);
        let lengths = self.get(n.arg(5)?)?;
        let maximum = self.get(n.arg(6)?)?;
        ensure!(
            scale.is_finite()
                && (lengths.shape == [batch] || lengths.shape == [batch, 1])
                && size(&maximum.shape)? == 1
                && n.arg(3)?.is_empty() == n.arg(4)?.is_empty()
                && self.integral.contains(n.arg(5)?)
                && self.integral.contains(n.arg(6)?)
                && n.input[..5].iter().all(|key| !self.integral.contains(key)),
            "invalid attention scale or lengths"
        );
        let mut past = 0;
        let mut src = vec![q.id];
        for i in 1..=2 {
            let mut current = self.standard(self.get(n.arg(i)?)?)?;
            ensure!(
                current.shape == [batch, tokens, kv * width],
                "invalid key/value projection"
            );
            let prior = if n.arg(i + 2)?.is_empty() {
                None
            } else {
                let prev = self.standard(self.get(n.arg(i + 2)?)?)?;
                let [b, h, len, w] = four(&prev.shape)?;
                ensure!([b, h, w] == [batch, kv, width], "invalid cache shape");
                Some((prev.id, len))
            };
            let len = prior.map_or(0, |(_, len)| len);
            ensure!(
                i == 1 || len == past,
                "inconsistent key/value cache lengths"
            );
            past = len;
            let present = if let Some((id, len)) = prior.filter(|&(_, len)| len > 0) {
                let total = len + tokens;
                let d = self.alloc(vec![batch, kv, total, width], false)?;
                self.emit(
                    &d,
                    vec![id, current.id, lengths.id],
                    Op::CacheAppend(KvCache {
                        tokens,
                        total,
                        heads: kv,
                        width,
                    }),
                );
                d
            } else {
                current.shape = vec![batch, tokens, kv, width];
                self.permute(current, &[0, 2, 1, 3])?
            };
            src.push(present.id);
            if let Some(name) = n.output.get(i).filter(|s| !s.is_empty()) {
                self.values.insert(name.clone(), present);
            }
        }
        src.push(lengths.id);
        let total = past + tokens;
        if let Ok(value) = self.integers(n.arg(6)?) {
            ensure!(
                value == [total as i64],
                "expected total sequence length to match the cache"
            );
        } else {
            // A shared length feed must fit every layer's compiled cache.
            ensure!(
                self.input_extents
                    .insert(maximum.id, total)
                    .is_none_or(|old| old == total),
                "inconsistent total sequence lengths"
            );
        }
        let window = usize::try_from(window).unwrap_or(total).min(total);
        let cache = KvCache {
            tokens,
            total,
            heads: kv,
            width,
        };
        Ok((
            Op::CausalAttention {
                cache,
                heads,
                scale,
                window,
                softcap,
            },
            src,
        ))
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
