//! Experts that the next layers of a step likely pick: their routers rank them by the rows before this layer's
//! experts ran, and those that no card holds go to the cards while the host waits for routes.

use crate::experts::card::Card;
use crate::experts::costs::Copying;
use crate::experts::limits::STEP_TOKENS;
use crate::experts::routed::{Coming, Routed};
use crate::experts::{Copies, ExpertId, Run};
use crate::gpu::{Buffer, Bytes, CopyMemory, Download, Gpu, GpuError, Lane, Marker};
use crate::timings::Timings;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The most experts copied ahead of a layer.
pub(super) const MOST: usize = 4;

/// The most layers before its own that a layer's experts are guessed.
pub(crate) const EARLIEST: usize = 2;

/// The sets of slots that layers take in turn: that of a layer is free once two more began, as it is done by then.
const SETS: usize = 3;

/// The slots of a set on a card, an expert each.
const SLOTS: usize = 3;

/// Of the latest layers, which had an expert picked that was guessed for them.
#[derive(Clone, Copy, Debug, Default)]
struct Share {
    /// A bit a layer, the latest the lowest.
    picked: u64,
    layers: u32,
}

impl Share {
    /// Takes in whether the latest layer picked it.
    fn push(&mut self, picked: bool) {
        self.picked = self.picked << 1 | u64::from(picked);
        self.layers = u64::BITS.min(self.layers + 1);
    }

    /// The chance that the next picks it; certain before any layer told.
    fn chance(self) -> f64 {
        if self.layers == 0 {
            return 1.0;
        }
        f64::from(self.picked.count_ones()) / f64::from(self.layers)
    }
}

/// What the latest layers of steps of so many tokens told of the experts guessed for them.
#[derive(Clone, Debug, Default)]
struct Told {
    /// Of each place in the order that they are copied in, for those guessed a layer early and two.
    shares: [[Share; MOST]; EARLIEST],
    /// The seconds from when a layer's copies may begin until its picks are known, and until the host ran its experts.
    until_picks: Timings<3, 15>,
    until_host: Timings<3, 15>,
}

#[expect(clippy::cast_precision_loss, reason = "a few layers")]
impl Told {
    /// Whether the guess at `place`, made `early` layers early, is worth its copy, of `takes` seconds from `from` seconds after
    /// the running layer began, to a card that runs it in `runs`: it saves the host more than it slows it, and ends in time.
    fn worth(&self, (early, place): (usize, usize), (from, takes): (f64, f64), runs: f64) -> bool {
        let Some(host) = self.until_host.typical() else {
            return false;
        };
        let chance = self.shares[early - 1][place].chance();
        chance > self.beside_host(from, takes) && from + takes + runs < early as f64 * host
    }

    /// The part of a copy of `takes` seconds from `from` on that comes while the host reads experts, for this layer and as
    /// long ones after it.
    fn beside_host(&self, from: f64, takes: f64) -> f64 {
        let times = self.until_picks.typical().zip(self.until_host.typical());
        let Some((picks, host)) = times else {
            return 1.0;
        };
        let end = from + takes;
        let beside = |layer: usize| {
            let began = layer as f64 * host;
            ((began + host).min(end) - (began + picks).max(from)).max(0.0)
        };
        (0..=EARLIEST).map(beside).sum::<f64>() / takes
    }
}

/// What the router of the layer of `run` picks for a few tokens by the rows of one `early` layers before it: `used` experts
/// each, and their weights.
pub(crate) struct Foreseen {
    pub(crate) run: Run,
    pub(crate) used: usize,
    pub(crate) early: usize,
    pub(crate) ids: Buffer<u32>,
    pub(crate) weights: Buffer<f32>,
}

/// What the router of a layer picks by the rows of a layer before it, on its way to the host: each token's experts, the
/// highest first.
pub struct Guess<'g> {
    pub(super) run: Run,
    /// How many layers early.
    pub(super) early: usize,
    pub(super) tokens: usize,
    /// How many a token picks.
    pub(super) used: usize,
    /// The ids' bits, then the weights.
    pub(super) ids: Download<'g, f32>,
}

impl Guess<'_> {
    /// The experts picked, those highest with any token first.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy to the host fails.
    pub(super) fn likeliest(&self) -> Result<Vec<ExpertId>, GpuError> {
        let all = self.ids.read()?;
        let ids = all[..all.len() / 2].iter();
        Ok(likeliest(ids.map(|id| id.to_bits()), self.used))
    }
}

/// The experts of `ids`, `used` a token, the highest first: by their best place with a token, then by how many
/// tokens pick them.
fn likeliest(ids: impl Iterator<Item = u32>, used: usize) -> Vec<ExpertId> {
    let mut places: Vec<(usize, usize, usize)> = Vec::new();
    for (at, id) in ids.enumerate() {
        let (place, id) = (at % used, id as usize);
        match places.iter_mut().find(|(.., of)| *of == id) {
            Some((best, tokens, _)) => {
                *best = place.min(*best);
                *tokens += 1;
            }
            None => places.push((place, 1, id)),
        }
    }
    places.sort_by_key(|&(place, tokens, id)| (place, usize::MAX - tokens, id));
    places.into_iter().map(|(.., id)| ExpertId(id)).collect()
}

/// Memory of the cards for copies of guessed experts, a slot each, the layers taking sets of them in turn.
#[derive(Debug)]
pub(super) struct Guessing {
    /// Of each card.
    memories: Vec<[Vec<CopyMemory>; SETS]>,
    /// The layers that took slots.
    begun: usize,
    /// The bytes of the largest expert, and whether a card's link takes longer for it than a layer's notice.
    largest: Bytes,
    late: bool,
    /// What steps of each count of tokens told, from one on.
    told: [Told; STEP_TOKENS],
}

impl Guessing {
    /// The bytes that slots for experts of up to `largest` bytes take on a card.
    pub(super) const fn size(largest: Bytes) -> Bytes {
        Bytes(SETS * SLOTS * largest.0)
    }

    /// On each of `gpus`, with slots of `bytes` each, as many as it has room for.
    pub(super) fn new<'g>(gpus: impl Iterator<Item = &'g Gpu>, bytes: Bytes) -> Self {
        let slots = |gpu: &Gpu| {
            let slots = (0..SLOTS).map(|_| CopyMemory::new(gpu, bytes.0));
            slots.map_while(Result::ok).collect()
        };
        let memories = gpus.map(|gpu| std::array::from_fn(|_| slots(gpu)));
        Self {
            memories: memories.collect(),
            begun: 0,
            largest: bytes,
            late: false,
            told: Default::default(),
        }
    }

    /// Whether experts are guessed two layers early as well: from when the link of a card was seen to take longer for an
    /// expert than a layer's picks take to be known.
    pub(super) const fn early(&self) -> bool {
        self.late
    }

    /// Learns how `guessed` came out on `cards`.
    pub(super) fn learn(&mut self, guessed: &Guessed, cards: &[Card]) {
        let told = &mut self.told[guessed.tokens - 1];
        for round in &guessed.rounds {
            for (share, picked) in told.shares[round.early - 1].iter_mut().zip(&round.picked) {
                share.push(*picked);
            }
        }
        if let Some(waited) = guessed.waited {
            told.until_picks.push(waited.as_secs_f64());
        }
        if let Some(picks) = told.until_picks.typical().filter(|_| !self.late) {
            let takes = |card: &Card| card.link.up.prices.seconds(self.largest);
            self.late = cards.iter().filter_map(takes).any(|takes| takes > picks);
        }
        if let Some(done) = guessed.done {
            told.until_host.push(done.as_secs_f64());
        }
    }

    /// No copies yet for a layer of `routed` experts that `tokens` tokens run, on `cards` cards.
    pub(super) fn begin<'g>(
        &mut self,
        (run, tokens): (Run, usize),
        routed: &Routed,
        cards: usize,
    ) -> Guessed<'g> {
        self.begun += 1;
        Guessed {
            run,
            tokens,
            set: self.begun % SETS,
            taken: vec![0; cards],
            began: Instant::now(),
            waited: None,
            done: None,
            rounds: Vec::new(),
            copies: (0..cards).map(|_| Copies::none(routed.count())).collect(),
            runs: Vec::new(),
            each: Vec::new(),
        }
    }

    /// Queues the copies of those of the experts that `guess` names of its layer `routed` that are worth it, for `guessed`:
    /// in their order, those that memory holds and none of `cards` does, each to the card that has the least of it beside
    /// the host's reading, then to the one that has it first. The pass runs on card `here`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot queue them.
    pub(super) fn copy<'g>(
        &mut self,
        guess: &Guess,
        guessed: &mut Guessed<'g>,
        routed: &Routed,
        cards: &mut [Card<'g>],
        here: usize,
    ) -> Result<(), GpuError> {
        let (began, run, early) = (Instant::now(), guess.run, guess.early);
        let off = |id: &ExpertId| {
            let held = |card: &Card| card.holds((run.owner, *id));
            routed.space(*id).is_some()
                && !cards.iter().any(held)
                && !guessed.each.iter().any(|of| of.id == *id)
        };
        let mut ids = guess.likeliest()?;
        ids.retain(off);
        ids.truncate(MOST);
        let tokens = guess.tokens;
        let told = &self.told[tokens - 1];
        for (place, &id) in ids.iter().enumerate() {
            let bytes = routed.apart(id);
            let goes = |c: usize| {
                let link = &cards[c].link;
                let takes = link.up.prices.seconds(bytes).unwrap_or(f64::INFINITY);
                (link.busy(began), takes)
            };
            let sooner = |a: &usize, b: &usize| {
                let of = |c: usize| {
                    let (from, takes) = goes(c);
                    (told.beside_host(from, takes), from + takes)
                };
                let (a, b) = (of(*a), of(*b));
                a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
            };
            let c = (0..cards.len()).min_by(sooner).expect("the pass's card");
            let card = &cards[c];
            let trip =
                (card.trip().filter(|_| c != here)).map_or(0.0, |trip| trip.milliseconds.0 / 1e3);
            let runs = card.takes(tokens, bytes).unwrap_or_default().as_secs_f64() + trip;
            if !told.worth((early, place), goes(c), runs) {
                break;
            }
            let Some(memory) = self.memories[c][guessed.set].get_mut(guessed.taken[c]) else {
                break;
            };
            guessed.taken[c] += 1;
            let (gpu, at) = (cards[c].gpu, Instant::now());
            let (bytes, timed) = gpu.time(Lane::Copies, || {
                let mut coming = Coming::laid(gpu, &[(routed, vec![id])], memory)?;
                let bytes = coming.queue(gpu, memory, Bytes(usize::MAX))?;
                guessed.copies[c].join(coming.copies(gpu, &[routed], memory).remove(0));
                Ok(bytes)
            })?;
            let end = Arc::new(gpu.mark_copies()?);
            routed.read_until(id, Arc::clone(&end));
            let link = &mut cards[c].link;
            link.learn(Some(Copying { bytes, at, timed }))?;
            let done = link.done();
            guessed.each.push(Copied {
                id,
                card: c,
                end,
                done,
            });
        }
        let picked = Vec::new();
        guessed.rounds.push(Round { early, ids, picked });
        Ok(())
    }
}

/// The likeliest experts of a layer by the rows of one `early` layers before it, that no card held.
#[derive(Debug)]
struct Round {
    early: usize,
    ids: Vec<ExpertId>,
    /// Whether each of them was picked and no card had it by then.
    picked: Vec<bool>,
}

/// A guessed expert on its way to a card.
#[derive(Debug)]
struct Copied {
    id: ExpertId,
    card: usize,
    /// The end of its copy, and when that likely comes, where the link has a price.
    end: Arc<Marker>,
    done: Option<Instant>,
}

/// The likeliest experts of a layer that no card held, and the copies of the first of them on their way to cards, or
/// there.
#[derive(Debug)]
pub(super) struct Guessed<'g> {
    pub(super) run: Run,
    tokens: usize,
    /// The slots of each card's memory that its copies go to, and how many of them are taken.
    set: usize,
    taken: Vec<usize>,
    rounds: Vec<Round>,
    /// When the layer began, and how long after it its picks were known.
    began: Instant,
    waited: Option<Duration>,
    /// How long after it the host had run its experts.
    done: Option<Duration>,
    /// The copies on each card.
    copies: Vec<Copies<'g>>,
    /// Those that cards run, each with its card.
    runs: Vec<(ExpertId, usize)>,
    /// In the order of their copies.
    each: Vec<Copied>,
}

impl<'g> Guessed<'g> {
    /// Notes that the layer begins.
    pub(super) fn starts(&mut self) {
        self.began = Instant::now();
    }

    /// Notes that the layer's picks are known.
    pub(super) fn known(&mut self) {
        self.waited = Some(self.began.elapsed());
    }

    /// Notes that the host had run its experts `at` a time.
    pub(super) fn host_done(&mut self, at: Instant) {
        self.done = Some(at.saturating_duration_since(self.began));
    }

    /// Notes which were `picked` and on no card, and which of them cards run from their copies.
    pub(super) fn came(&mut self, picked: impl Fn(ExpertId) -> bool, runs: Vec<(ExpertId, usize)>) {
        for round in &mut self.rounds {
            round.picked = round.ids.iter().map(|&id| picked(id)).collect();
        }
        self.runs = runs;
    }

    /// Whether a card runs expert `id` from its copy.
    pub(super) fn ran(&self, id: ExpertId) -> bool {
        self.runs.iter().any(|&(of, _)| of == id)
    }

    /// Whether card `c` runs expert `id` from its copy.
    pub(super) fn runs(&self, c: usize, id: ExpertId) -> bool {
        self.runs.contains(&(id, c))
    }

    /// The end of the last copy that card `c` runs, where it runs one.
    pub(super) fn end_on(&self, c: usize) -> Option<&Marker> {
        let mut ran = self.each.iter().rev().filter(|of| of.card == c);
        ran.find(|of| self.runs(c, of.id)).map(|of| &*of.end)
    }

    /// The copies on card `c`.
    pub(super) fn copies(&self, c: usize) -> &Copies<'g> {
        &self.copies[c]
    }

    /// Those of them that are `picked`, each with its card and the seconds by `now` until its copy is likely done.
    pub(super) fn hit(
        &self,
        now: Instant,
        picked: impl Fn(ExpertId) -> bool,
    ) -> Result<Vec<(ExpertId, usize, f64)>, GpuError> {
        let mut hit = Vec::new();
        for of in self.each.iter().filter(|of| picked(of.id)) {
            let left = match of.done {
                _ if of.end.reached()? => 0.0,
                Some(done) => done.saturating_duration_since(now).as_secs_f64(),
                None => f64::INFINITY,
            };
            hit.push((of.id, of.card, left));
        }
        Ok(hit)
    }
}

#[cfg(test)]
mod tests;
