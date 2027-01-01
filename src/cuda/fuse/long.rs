//! A private, unscaled QK → contiguous softmax → PV chain.
use super::{Launch, NO_BIAS};
use crate::backend::MAX_ELEMENTS;

pub(super) fn pattern(dot: &Launch, norm: &Launch, pv: &Launch) -> Option<Launch> {
    let &[queries, 64, tokens, NO_BIAS] = dot.params.as_slice() else {
        return None;
    };
    let &[rows, axis, 1] = norm.params.as_slice() else {
        return None;
    };
    if queries < 16
        || !(1281..=1536).contains(&tokens)
        || !tokens.is_multiple_of(4)
        || axis != tokens
        || rows == 0
        || !rows.is_multiple_of(queries)
        || rows.checked_mul(tokens)? as usize > MAX_ELEMENTS
    {
        return None;
    }
    let heads = rows / queries;
    let (&[q, k, _, logits], &[input, probabilities]) =
        (dot.buffers.as_slice(), norm.buffers.as_slice())
    else {
        return None;
    };
    let (src, v, dst) = match (pv.entry, pv.params.as_slice(), pv.buffers.as_slice()) {
        ("matmul", &[m, k, 64], &[a, b, d]) if [m, k] == [queries, tokens] => (a, b, d),
        ("matmul_pipeline" | "matmul_narrow", &[m, k, 64, NO_BIAS], &[a, b, _, d])
            if [m, k] == [queries, tokens] =>
        {
            (a, b, d)
        }
        _ => return None,
    };
    if input != logits
        || src != probabilities
        || dot.blocks != heads * queries.div_ceil(64) * tokens.div_ceil(64)
        || pv.blocks != heads * queries.div_ceil(64)
        || [q, k, v].contains(&logits)
        || [q, k, v, logits].contains(&probabilities)
        || [q, k, v, logits, probabilities].contains(&dst)
    {
        return None;
    }
    Some(Launch {
        entry: "attention64_long",
        blocks: heads * queries.div_ceil(8),
        threads: 384,
        buffers: vec![q, k, v, dst],
        params: vec![queries, tokens],
        layout: None,
    })
}

#[cfg(test)]
mod tests;
