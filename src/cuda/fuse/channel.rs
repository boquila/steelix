//! Recognize V times transposed softmax probabilities in the lowered layout.
use super::{Launch, MUL, NO_BIAS};
use crate::backend::MAX_ELEMENTS;

// Up to two independent launches may prepare another branch from V.
// The fused operation remains at the original final product's position.
pub(super) fn pattern(
    dot: &Launch,
    rest: &[Launch],
    counts: &[usize],
) -> Option<(Launch, [usize; 4])> {
    if dot.entry != "matmul_pipeline" || counts[0] != 1 {
        return None;
    }
    let &[queries, 32, tokens, NO_BIAS] = dot.params.as_slice() else {
        return None;
    };
    if queries < 16 || !queries.is_multiple_of(8) || !matches!(tokens, 256 | 512 | 768 | 1024) {
        return None;
    }
    let mut next = rest.iter().take(6).enumerate();
    let (a, mul) = next.find(|(_, op)| op.entry == "binary_rows")?;
    let (b, norm) = next.find(|(_, op)| op.entry == "softmax")?;
    let (c, transpose) = next.find(|(_, op)| op.entry == "transpose_tiles")?;
    let (d, product) = next.find(|(_, op)| op.entry == "matmul_pipeline")?;
    let chain = [a, b, c, d];
    let &[rows, axis, 1] = norm.params.as_slice() else {
        return None;
    };
    let len = rows.checked_mul(tokens)?;
    if axis != tokens || len == 0 || len as usize > MAX_ELEMENTS || !rows.is_multiple_of(queries) {
        return None;
    }
    let heads = rows / queries;
    if [a, b, c].iter().any(|i| counts[i + 1] != 1)
        || mul.params != [len, MUL, len, 1]
        || transpose.params != [queries, tokens]
        || product.params != [32, tokens, queries, NO_BIAS]
        || dot.blocks != heads * queries.div_ceil(64) * tokens.div_ceil(64)
        || product.blocks != heads * queries.div_ceil(64)
        || transpose.blocks != heads * queries.div_ceil(32) * tokens.div_ceil(32)
    {
        return None;
    }

    let (&[q, k, _, logits], &[x, scale, scaled], &[y, probabilities], &[z, t], &[v, u, _, dst]) = (
        dot.buffers.as_slice(),
        mul.buffers.as_slice(),
        norm.buffers.as_slice(),
        transpose.buffers.as_slice(),
        product.buffers.as_slice(),
    ) else {
        return None;
    };
    let private = [logits, scaled, probabilities, t];
    if [x, y, z, u] != private {
        return None;
    }
    let reads = [q, k, v, scale];
    let writes = [logits, scaled, probabilities, t, dst];
    for (i, id) in writes.iter().enumerate() {
        if reads.contains(id) || writes[..i].contains(id) {
            return None;
        }
    }
    // Q, K and the scale are read later. Do not cross a use of any of
    // these slots or of any destination. V is still read at the same step.
    for (i, op) in rest[..d].iter().enumerate() {
        if !chain.contains(&i)
            && op
                .buffers
                .iter()
                .any(|id| writes.contains(id) || [q, k, scale].contains(id))
        {
            return None;
        }
    }
    let fused = Launch {
        entry: "channel_attention32",
        blocks: rows / 8,
        threads: 256,
        buffers: vec![q, k, v, scale, dst],
        params: vec![queries, tokens],
        layout: None,
    };
    Some((fused, chain))
}

#[cfg(test)]
mod tests;
