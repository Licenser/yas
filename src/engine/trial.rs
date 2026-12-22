//! The first steps after a load, which time every part of a step of each size before an answer's steps need
//! the times.

#[cfg(test)]
mod tests;

use crate::gpu::GpuError;
use crate::model::Model;
use crate::sampler::{Sampler, Settings};
use crate::tokens::TokenId;
use std::time::Instant;

/// The most steps of a trial of each size, all in one sequence: what they leave untimed, as layers that wait
/// for the disk in each, the answers' steps time.
const MOST: usize = 8;

/// Times what the steps of `model` of every size its places count as steps and the ways of its experts take, by
/// a few steps of each from `first` on and then copies and updates of tables alone, where experts may move
/// between its places.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
pub fn run(model: &Model, first: TokenId) -> Result<(), GpuError> {
    let (places, began) = (model.places(), Instant::now());
    if places.are_settled() {
        return Ok(());
    }
    let (context, most) = (
        model.context().0 as usize,
        places.most_of_a_step().0 as usize,
    );
    let steps = places.on_trial(|| -> Result<usize, GpuError> {
        let (mut sequence, mut sampler) = (
            model.sequence(),
            Sampler::new(Settings::default(), &[first]),
        );
        let (mut token, mut steps, mut fed) = (first, 0, 0);
        // The largest first, as the first steps after a load are slower and one of a token is the most common.
        for tokens in (1..=most).rev() {
            for _ in 0..MOST {
                if fed + tokens > context {
                    break;
                }
                let mut logits = model.forward(&vec![token; tokens], &mut sequence)?;
                places.logits_given(Some(Instant::now()));
                token = sampler.sample(&mut logits);
                (steps, fed) = (steps + 1, fed + tokens);
                if places.steps_are_timed() {
                    break;
                }
            }
        }
        Ok(steps)
    })?;
    places.time_links()?;
    let took = began.elapsed().as_millis();
    tracing::info!(
        "timed {steps} steps of 1 to {most} tokens and the ways of experts in {took} ms"
    );
    Ok(())
}
