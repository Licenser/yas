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

use crate::experts::Owner;
use crate::gpu::{Bytes, Ordinal};
use crate::tokens::{Position, TokenCount, TokenId};
#[cfg(feature = "probes")]
use probe::{probe, probe_lazy};
use std::cell::OnceCell;
use std::ffi::CStr;
use std::time::Duration;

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

/// Layer `layer` adds the embeddings of the n-grams that end in `tokens` tokens.
#[inline(always)]
pub fn ngrams_start(layer: usize, tokens: usize) {
    probe!(yas, ngrams_start, layer, tokens);
}

#[inline(always)]
pub fn ngrams_done(layer: usize) {
    probe!(yas, ngrams_done, layer);
}

/// The `rows` rows of n-gram table `table` that a pass looks up are gathered.
#[inline(always)]
pub fn look_up_start(table: usize, rows: usize) {
    probe!(yas, look_up_start, table, rows);
}

#[inline(always)]
pub fn look_up_done(table: usize) {
    probe!(yas, look_up_done, table);
}

/// A job reads `rows` rows of n-gram table `table` into memory ahead of their lookup.
#[inline(always)]
pub fn read_ahead_start(table: usize, rows: usize) {
    probe!(yas, read_ahead_start, table, rows);
}

#[inline(always)]
pub fn read_ahead_done(table: usize) {
    probe!(yas, read_ahead_done, table);
}

/// Layer `layer` mixes `tokens` tokens with those before them by its `mixer`, such as attention.
#[inline(always)]
pub fn mixer_start(mixer: &'static CStr, layer: usize, tokens: usize) {
    probe!(yas, mixer_start, mixer.as_ptr(), layer, tokens);
}

#[inline(always)]
pub fn mixer_done(layer: usize) {
    probe!(yas, mixer_done, layer);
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

/// The output head turns the chunk's last token into logits, or each of them.
#[inline(always)]
pub fn head_start() {
    probe!(yas, head_start);
}

#[inline(always)]
pub fn head_done() {
    probe!(yas, head_done);
}

/// The tokens from `position` on are drafted.
#[inline(always)]
pub fn draft_start(position: Position) {
    probe!(yas, draft_start, position.0);
}

/// `drafts` tokens were drafted.
#[inline(always)]
pub fn draft_done(drafts: usize) {
    probe!(yas, draft_done, drafts);
}

/// `token` was drafted, with `chance` that it and the drafts before it hit, told in millionths.
#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn draft_made(token: TokenId, chance: f32) {
    probe!(yas, draft_made, token.0, (chance * 1e6).round() as u32);
}

/// An answer goes on with `token`, of its reasoning where `thinking`: a draft read before, or the first
/// token of a step.
#[inline(always)]
pub fn token_next(token: TokenId, thinking: bool) {
    probe!(yas, token_next, token.0, usize::from(thinking));
}

/// A step that may draft gave the logits of all it read after `took`, of which making the drafts after
/// the first took `further`.
#[inline(always)]
pub fn step_done(took: Duration, further: Duration) {
    let nanos = |took: Duration| u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    probe!(yas, step_done, nanos(took), nanos(further));
}

/// A sequence marks where it stands, to go back to.
#[inline(always)]
pub fn mark_start(position: Position) {
    probe!(yas, mark_start, position.0);
}

/// The mark holds `bytes` bytes.
#[inline(always)]
pub fn mark_done(bytes: Bytes) {
    probe!(yas, mark_done, bytes.0);
}

/// A sequence that stands at `from` goes back to a mark, or takes back tokens of its last pass.
#[inline(always)]
pub fn go_back_start(from: Position) {
    probe!(yas, go_back_start, from.0);
}

/// The sequence stands at `to`.
#[inline(always)]
pub fn go_back_done(to: Position) {
    probe!(yas, go_back_done, to.0);
}

/// What a sequence that stands at `position` holds goes to host memory: a part of it, or the rest.
#[inline(always)]
pub fn save_start(position: Position) {
    probe!(yas, save_start, position.0);
}

#[inline(always)]
pub fn save_done() {
    probe!(yas, save_done);
}

/// A sequence takes back its copy in host memory, of `bytes` bytes.
#[inline(always)]
pub fn restore_start(bytes: Bytes) {
    probe!(yas, restore_start, bytes.0);
}

/// The sequence stands at `position`.
#[inline(always)]
pub fn restore_done(position: Position) {
    probe!(yas, restore_done, position.0);
}

/// The picks of the answers since the last time are learned.
#[inline(always)]
pub fn learn_start() {
    probe!(yas, learn_start);
}

#[inline(always)]
pub fn learn_done() {
    probe!(yas, learn_done);
}

/// A `rows` × `cols` matrix of `bytes` bytes multiplies `tokens` tokens, once their rows are there.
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

/// Expert `back` of layer `layer`, on a GPU, is copied back to memory, over the place there of
/// expert `from` of layer `from_layer`; both stay on their GPU.
#[inline(always)]
pub fn expert_back(layer: usize, back: usize, from_layer: usize, from: usize) {
    probe!(yas, expert_back, layer, back, from_layer, from);
}

/// Expert `expert` of layer `layer` goes from one place to another, each a GPU or, where `None`,
/// host memory.
#[inline(always)]
pub fn expert_moved(layer: usize, expert: usize, from: Option<Ordinal>, to: Option<Ordinal>) {
    let [from, to] = [from, to].map(|gpu| gpu.map_or(-1, |gpu| gpu.0.cast_signed()));
    probe!(yas, expert_moved, layer, expert, from, to);
}

/// A step waits for a move of `expert`, an expert of the layer of a row, and for others after it.
#[inline(always)]
pub fn move_wait_start(expert: Option<Owner>) {
    let (row, expert) = expert.map_or((-1, -1), |(row, id)| {
        (row.cast_signed(), id.0.cast_signed())
    });
    probe!(yas, move_wait_start, row, expert);
}

/// The moves are done.
#[inline(always)]
pub fn move_wait_done() {
    probe!(yas, move_wait_done);
}

/// The picks of `tokens` tokens in layer `layer` follow, from one run of it.
#[inline(always)]
pub fn layer_picked(layer: usize, tokens: usize) {
    probe!(yas, layer_picked, layer, tokens);
}

/// `tokens` tokens of a pass picked expert `expert` of layer `layer`, of the first 64 those whose bits
/// are set in `first`; a pass tells all of its picks before it is done.
#[inline(always)]
pub fn expert_picked(layer: usize, expert: usize, tokens: u32, first: u64) {
    probe!(yas, expert_picked, layer, expert, tokens, first);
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

/// A pass of `tokens` tokens copies `copied` of a layer's `loose` experts that lie on no card to
/// its card, which holds experts of `held` bytes to go over, and the host goes over `host` bytes
/// for the rest; `timed` tells whether the times of the work decided, or the rule for work not
/// timed yet. The last three are asked while a tracer is attached.
#[inline(always)]
pub fn experts_split(
    tokens: usize,
    loose: usize,
    copied: usize,
    held: impl Fn() -> Bytes,
    timed: impl Fn() -> bool,
    host: impl Fn() -> Bytes,
) {
    probe_lazy!(
        yas,
        experts_split,
        tokens,
        loose,
        copied,
        held().0,
        usize::from(timed()),
        host().0
    );
}

/// The place that ran a picked expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ran {
    /// The pass's card, which held it or had it copied over for the layer.
    Here,
    /// Another card.
    Other,
    /// The host.
    Host,
}

/// Where a picked expert lay as its layer ran it, and the place that ran it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lay {
    /// Whether the pass's card held it, its copies ahead of the layer included.
    pub here: bool,
    /// How many other cards held it.
    pub others: usize,
    /// Whether memory held it.
    pub memory: bool,
    pub ran: Ran,
}

impl Lay {
    /// How many cards held it.
    fn cards(self) -> usize {
        usize::from(self.here) + self.others
    }

    /// How many places held it.
    fn places(self) -> usize {
        self.cards() + usize::from(self.memory)
    }
}

/// A layer's picked experts, counted by where they lay and the place that ran them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    pub picked: usize,
    /// Those that the pass's card ran, and another card; the host ran the rest.
    pub here: usize,
    pub other: usize,
    /// Those that lay in more than one place, those on more than one card, and those on a card and
    /// in memory too.
    pub doubled: usize,
    pub cards: usize,
    pub backed: usize,
    /// Those of the doubled that the pass's card ran; another card ran the rest.
    pub doubled_here: usize,
}

impl Placed {
    /// The count of `lays`.
    #[must_use]
    pub fn of(lays: impl IntoIterator<Item = Lay>) -> Self {
        let mut placed = Self::default();
        for lay in lays {
            let doubled = lay.places() > 1;
            placed.picked += 1;
            placed.here += usize::from(lay.ran == Ran::Here);
            placed.other += usize::from(lay.ran == Ran::Other);
            placed.doubled += usize::from(doubled);
            placed.cards += usize::from(lay.cards() > 1);
            placed.backed += usize::from(lay.cards() > 0 && lay.memory);
            placed.doubled_here += usize::from(doubled && lay.ran == Ran::Here);
        }
        placed
    }
}

/// A layer ran the experts that `tokens` tokens picked, which `placed` counts by where they lay and
/// the place that ran them; asked once, while a tracer is attached.
#[inline(always)]
pub fn experts_placed(tokens: usize, placed: impl Fn() -> Placed) {
    let once = OnceCell::new();
    let counted = || *once.get_or_init(&placed);
    probe_lazy!(
        yas,
        experts_placed,
        tokens,
        counted().picked,
        counted().here,
        counted().other,
        counted().doubled,
        counted().cards,
        counted().backed,
        counted().doubled_here
    );
}

/// Copies of `bytes` of experts are queued ahead of layer `row`.
#[inline(always)]
pub fn copied_ahead(row: usize, bytes: Bytes) {
    probe!(yas, copied_ahead, row, bytes.0);
}

/// Once a layer's routes are known, its link could have copied `idle` bytes besides since it was
/// done, or below zero still had as many to copy, where `known`; the split then copies `over` bytes.
#[inline(always)]
#[allow(clippy::cast_possible_truncation)]
pub fn link_at_routes(idle: Option<f64>, over: Bytes) {
    let (known, idle) = idle.map_or((0_usize, 0), |idle| (1, idle as i64));
    probe!(yas, link_at_routes, known, idle, over.0);
}

/// A place, a GPU or where `None` the host, learns that going over `bytes` of experts took `took`,
/// which puts its price of work of their size, the doublings in `bytes`, at `price` seconds a byte
/// once there is one, given as 0 before.
#[inline(always)]
pub fn priced(place: Option<Ordinal>, bytes: Bytes, took: Duration, price: Option<f64>) {
    let place = place.map_or(-1, |gpu| gpu.0.cast_signed());
    let size = bytes.0.max(1).ilog2() as usize;
    let nanos = |took: Duration| u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    let mib = price.map_or(0, |price| {
        Duration::try_from_secs_f64(price * 1_048_576.0).map_or(u64::MAX, nanos)
    });
    probe!(yas, priced, place, size, bytes.0, nanos(took), mib);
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
