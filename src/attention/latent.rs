//! Attention whose heads share a token's keys, each of which begins with its value.

use crate::ops::dot;
use crate::threads::crew;

/// Each head of `query`, a head a sink, attends over `keys` of its width, whose first values are what it sums, its
/// scores scaled by `scale`, with its sink taking a share of the weight.
pub(crate) fn attend(query: &[f32], keys: &[&[f32]], sinks: &[f32], scale: f32, out: &mut [f32]) {
    let [from, to] = [query.len(), out.len()].map(|len| len / sinks.len());
    let heads = out.chunks_mut(to).zip(query.chunks(from));
    crew().for_each(heads.zip(sinks).collect(), |((out, query), sink)| {
        let scores: Vec<f32> = keys.iter().map(|key| dot(query, key) * scale).collect();
        let max = scores.iter().fold(f32::NEG_INFINITY, |max, s| max.max(*s));
        out.fill(0.0);
        let mut total = 0.0;
        for (key, score) in keys.iter().zip(&scores) {
            let weight = (score - max).exp();
            total += weight;
            for (out, value) in out.iter_mut().zip(*key) {
                *out += weight * value;
            }
        }
        total += (sink - max).exp();
        for out in out {
            *out /= total;
        }
    });
}
