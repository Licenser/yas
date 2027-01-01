//! What follows a load before the first answer: the cards' unused memory is filled, and the first steps time
//! every part of a step of each size before an answer's steps need the times.

#[cfg(test)]
mod tests;

use crate::experts::limits::STEP_TOKENS;
use crate::gpu::GpuError;
use crate::model::Model;
use crate::progress::{LoadProgress, Phase};
use crate::sampler::{Sampler, Settings};
use crate::tokens::TokenId;
use std::time::Instant;
use yas_plan::units::StepTokens;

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

/// Runs a step of each size that graphs are made for on `model` from `first` on, where experts may be lent memory: the
/// graphs then take theirs before.
fn capture(model: &Model, first: TokenId) -> Result<(), GpuError> {
    let places = model.places();
    let Some(gpu) = places.layers_on().filter(|_| !places.are_settled()) else {
        return Ok(());
    };
    let most = STEP_TOKENS.min(places.most_of_a_step().0 as usize);
    places.unnoticed(|| -> Result<(), GpuError> {
        let (mut sequence, mut fed) = (model.sequence(), 0);
        for tokens in 1..=most {
            fed += tokens;
            if fed > model.context().0 as usize {
                break;
            }
            model.forward(&vec![first; tokens], &mut sequence)?;
        }
        Ok(())
    })?;
    gpu.first_graphs_are_made();
    tracing::debug!(
        "graphs to come may take {} MiB",
        gpu.graphs_to_come().0 >> 20
    );
    Ok(())
}

/// Readies `model` for answers: sets how long a step may be, fills the cards' unused memory and times steps.
pub fn after_load(model: &Model, drafts: bool, first: TokenId, progress: &LoadProgress) {
    let most = if drafts { model.sequence().back() } else { 1 };
    (model.places()).steps_of_up_to(StepTokens(u32::try_from(most).unwrap_or(u32::MAX)));
    if let Err(err) = capture(model, first) {
        tracing::warn!("cannot tell what the graphs of steps take of the GPU's memory: {err}");
    }
    let filling = Instant::now();
    match model.fill_unused() {
        Ok(count) => {
            let took = filling.elapsed().as_millis();
            tracing::info!(
                "filled the cards' unused memory with {} experts in {took} ms",
                count.0
            );
        }
        Err(err) => tracing::warn!("cannot fill the cards' unused memory with experts: {err}"),
    }
    progress.enter(Phase::Timing);
    // After the fill, as a card may run experts from lent memory alone.
    while let Err(err) = run(model, first) {
        if !(err.is_full() && model.places().make_way().unwrap_or(false)) {
            tracing::warn!("cannot time the model before its first answer: {err}");
            break;
        }
        tracing::debug!("{err}: the steps are timed again beside fewer experts");
    }
}
