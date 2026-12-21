//! The first steps after a load, which time every part of a step of each size before an answer's steps need
//! the times.

#[cfg(test)]
mod tests;

use crate::experts::STEP_TOKENS;
use crate::gpu::GpuError;
use crate::model::Model;
use crate::sampler::{Sampler, Settings};
use crate::tokens::TokenId;
use std::time::Instant;

/// The most steps of a trial of each size: what they leave untimed, as layers that wait for the disk in each,
/// the answers' steps time.
const MOST: usize = 8;

/// Times what the steps of `model` of every size up to [`STEP_TOKENS`] and the ways of its experts take, by a
/// few steps of each from `first` on and then copies and updates of tables alone, where experts may move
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
    let context = model.context().0 as usize;
    let steps = places.on_trial(|| -> Result<usize, GpuError> {
        let mut sampler = Sampler::new(Settings::default(), &[first]);
        let (mut token, mut steps) = (first, 0);
        for tokens in 1..=STEP_TOKENS {
            let mut sequence = model.sequence();
            for _ in (1..=MOST).take_while(|step| step * tokens <= context) {
                let mut logits = model.forward(&vec![token; tokens], &mut sequence)?;
                let gave = Instant::now();
                token = sampler.sample(&mut logits);
                places.sampled(gave.elapsed());
                steps += 1;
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
        "timed {steps} steps of 1 to {STEP_TOKENS} tokens and the ways of experts in {took} ms"
    );
    Ok(())
}
