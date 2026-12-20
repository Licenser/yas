//! The first steps after a load, which time every part of a step before an answer's steps need the times.

#[cfg(test)]
mod tests;

use crate::gpu::GpuError;
use crate::model::Model;
use crate::sampler::{Sampler, Settings};
use crate::tokens::TokenId;
use std::time::Instant;

/// The most steps of a trial: what they leave untimed, as layers that wait for the disk in each, the
/// answers' steps time.
const MOST: usize = 8;

/// Times what the steps of `model` and the ways of its experts take, by a few steps from `first` on and then
/// copies and updates of tables alone, where experts may move between its places.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
pub fn run(model: &Model, first: TokenId) -> Result<(), GpuError> {
    let (places, began) = (model.places(), Instant::now());
    if places.are_settled() {
        return Ok(());
    }
    let steps = places.on_trial(|| -> Result<usize, GpuError> {
        let mut sequence = model.sequence();
        let mut sampler = Sampler::new(Settings::default(), &[first]);
        let mut token = first;
        for step in 1..=MOST {
            let mut logits = model.forward(&[token], &mut sequence)?;
            let gave = Instant::now();
            token = sampler.sample(&mut logits);
            places.sampled(gave.elapsed());
            if places.steps_are_timed() {
                return Ok(step);
            }
        }
        Ok(MOST)
    })?;
    places.time_links()?;
    let took = began.elapsed().as_millis();
    tracing::info!("timed {steps} steps and the ways of experts in {took} ms");
    Ok(())
}
