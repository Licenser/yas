//! The engine's static probes, for tracers such as bpftrace, perf and gdb. Each probe is a `nop`
//! where it is placed and a note in the binary telling a tracer where to attach and how to read
//! its arguments. Each kind of work has a probe where it starts and one where it is done, so a
//! trace draws as a lane of work per thread; an event has one. Builds carry them with the `probes`
//! feature.
#![expect(
    clippy::inline_always,
    reason = "a probe belongs where it is called, not behind a call"
)]

#[cfg(test)]
mod tests;

use crate::tokens::{Position, TokenCount, TokenId};
#[cfg(feature = "probes")]
use probe::{probe, probe_lazy};
use std::ffi::CStr;

/// A probe in a build without the `probes` feature: it reads its arguments, and inlined it is gone.
#[cfg(not(feature = "probes"))]
macro_rules! probe {
    ($provider:ident, $name:ident $(, $arg:expr)* $(,)?) => {{
        $(let _ = $arg;)*
    }};
}

/// A probe that reads its arguments only while a tracer is attached, and tells whether one is, in a
/// build without the `probes` feature.
#[cfg(not(feature = "probes"))]
macro_rules! probe_lazy {
    ($provider:ident, $name:ident $(, $arg:expr)* $(,)?) => {{
        $(let _ = || $arg;)*
        false
    }};
}

/// A conversation of `messages` messages becomes a prompt's tokens.
#[inline(always)]
pub fn prompt_start(messages: usize) {
    probe!(yas, prompt_start, messages);
}

/// The prompt has `tokens` tokens, none when the template or the tokenizer refused it.
#[inline(always)]
pub fn prompt_done(tokens: usize) {
    probe!(yas, prompt_done, tokens);
}

/// An answer to a prompt of `prompt` tokens starts.
#[inline(always)]
pub fn answer_start(prompt: TokenCount) {
    probe!(yas, answer_start, prompt.0);
}

/// The answer is done, finished or cut short.
#[inline(always)]
pub fn answer_done() {
    probe!(yas, answer_done);
}

/// The next token is drawn from the logits.
#[inline(always)]
pub fn sample_start() {
    probe!(yas, sample_start);
}

/// `token` was drawn.
#[inline(always)]
pub fn sample_done(token: TokenId) {
    probe!(yas, sample_done, token.0);
}

/// `tokens` tokens from `position` on go through the model.
#[inline(always)]
pub fn forward_start(tokens: usize, position: Position) {
    probe!(yas, forward_start, tokens, position.0);
}

/// The model has given the logits after the chunk.
#[inline(always)]
pub fn forward_done(tokens: usize) {
    probe!(yas, forward_done, tokens);
}

/// Layer `layer` adds its engram lookups for `tokens` tokens.
#[inline(always)]
pub fn engram_start(layer: usize, tokens: usize) {
    probe!(yas, engram_start, layer, tokens);
}

#[inline(always)]
pub fn engram_done(layer: usize) {
    probe!(yas, engram_done, layer);
}

/// Engram `engram` gathers the `rows` rows of its table that its tokens look up.
#[inline(always)]
pub fn look_up_start(engram: usize, rows: usize) {
    probe!(yas, look_up_start, engram, rows);
}

#[inline(always)]
pub fn look_up_done(engram: usize) {
    probe!(yas, look_up_done, engram);
}

/// A job reads `rows` rows of engram `engram`'s table into memory ahead of their lookup.
#[inline(always)]
pub fn read_ahead_start(engram: usize, rows: usize) {
    probe!(yas, read_ahead_start, engram, rows);
}

#[inline(always)]
pub fn read_ahead_done(engram: usize) {
    probe!(yas, read_ahead_done, engram);
}

/// Layer `layer` attends for `tokens` tokens.
#[inline(always)]
pub fn attention_start(layer: usize, tokens: usize) {
    probe!(yas, attention_start, layer, tokens);
}

#[inline(always)]
pub fn attention_done(layer: usize) {
    probe!(yas, attention_done, layer);
}

/// Layer `layer` routes `tokens` tokens through its experts.
#[inline(always)]
pub fn moe_start(layer: usize, tokens: usize) {
    probe!(yas, moe_start, layer, tokens);
}

#[inline(always)]
pub fn moe_done(layer: usize) {
    probe!(yas, moe_done, layer);
}

/// Expert `expert` of the layer runs on the `tokens` tokens routed to it; the shared expert is
/// numbered after the routed ones.
#[inline(always)]
pub fn expert_start(expert: usize, tokens: usize) {
    probe!(yas, expert_start, expert, tokens);
}

#[inline(always)]
pub fn expert_done(expert: usize) {
    probe!(yas, expert_done, expert);
}

/// The final norm and the output head turn the chunk's last token into logits.
#[inline(always)]
pub fn head_start() {
    probe!(yas, head_start);
}

#[inline(always)]
pub fn head_done() {
    probe!(yas, head_done);
}

/// A `rows` × `cols` matrix of `bytes` bytes multiplies `tokens` tokens.
#[inline(always)]
pub fn matrix_start(rows: usize, cols: usize, tokens: usize, bytes: usize) {
    probe!(yas, matrix_start, rows, cols, tokens, bytes);
}

#[inline(always)]
pub fn matrix_done(rows: usize) {
    probe!(yas, matrix_done, rows);
}

/// A worker multiplies `count` rows from row `first` on, reading `bytes` bytes of weights.
#[inline(always)]
pub fn rows_start(first: usize, count: usize, bytes: usize) {
    probe!(yas, rows_start, first, count, bytes);
}

#[inline(always)]
pub fn rows_done(first: usize) {
    probe!(yas, rows_done, first);
}

/// `matrices` matrices of `bytes` bytes in all are read from the model's files into memory.
#[inline(always)]
pub fn read_in_start(matrices: usize, bytes: usize) {
    probe!(yas, read_in_start, matrices, bytes);
}

#[inline(always)]
pub fn read_in_done(bytes: usize) {
    probe!(yas, read_in_done, bytes);
}

/// Expert `back` of layer `layer`, kept on a GPU, goes back to memory, over the place there of expert
/// `from` of layer `from_layer`, which stays on a GPU.
#[inline(always)]
pub fn expert_back(layer: usize, back: usize, from_layer: usize, from: usize) {
    probe!(yas, expert_back, layer, back, from_layer, from);
}

/// Expert `expert` of layer `layer` goes to the GPU, over the copy of expert `old` of layer
/// `old_layer`.
#[inline(always)]
pub fn expert_placed(layer: usize, expert: usize, old_layer: usize, old: usize) {
    probe!(yas, expert_placed, layer, expert, old_layer, old);
}

/// Expert `expert` of layer `layer` goes to a later GPU, over the copy of expert `old` of layer
/// `old_layer`.
#[inline(always)]
pub fn expert_cached(layer: usize, expert: usize, old_layer: usize, old: usize) {
    probe!(yas, expert_cached, layer, expert, old_layer, old);
}

/// Why an expert a pass missed gets no place on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// As many experts as a pass may add to are on their way.
    Full = 0,
    /// Every copy of its sizes on the GPU is as hot.
    Hotter = 1,
    /// A colder copy is there, and memory lacks its expert or the one that missed.
    Alone = 2,
}

/// `experts` experts a pass missed get no place on the GPU; `why` is asked while a tracer is
/// attached.
#[inline(always)]
pub fn experts_refused(experts: usize, why: impl FnOnce() -> Refusal) {
    probe_lazy!(yas, experts_refused, experts, why() as usize);
}

/// Whether a tracer wants the GPU's work timed, which it asks by attaching here; fires before
/// each piece of GPU work while one is attached.
#[inline(always)]
#[must_use]
pub fn gpu_timing() -> bool {
    probe_lazy!(yas, gpu_timing)
}

/// GPU `gpu` ran `work` on its stream `stream`, 0 for its work and 1 for its copies, from `start`
/// to `end`, in nanoseconds of the host's monotonic clock, reading or writing `bytes` bytes.
#[inline(always)]
pub fn gpu_span(
    gpu: usize,
    stream: usize,
    work: &'static CStr,
    start: u64,
    end: u64,
    bytes: usize,
) {
    probe!(yas, gpu_span, gpu, stream, work.as_ptr(), start, end, bytes);
}
