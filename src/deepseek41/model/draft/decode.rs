//! Decoding with drafts: the backbone reads the token the sampler picked and the drafts after it
//! in one pass, and serves the logits after each draft the sampler then picks from that pass.
//! While the drafter rests, a step reads the picked token alone, and a ring keeps of the latest
//! tokens what the drafter reads of them.

#[cfg(test)]
mod tests;

use super::{DraftMemory, Drafter, Handout};
use crate::deepseek41::model::{Model, Rows, Sequence, Taps};
use crate::ops::sigmoid;
use crate::payoff::{Chooser, Phase, Step};
use crate::tokens::{Position, TokenCount, TokenId};
use std::collections::VecDeque;
use std::str::FromStr;
use std::time::{Duration, Instant};

/// How many of a block's drafts a step reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verify {
    /// This many, or all the block holds.
    Fixed(usize),
    /// Those the confidence head gives at least this chance that they and all before them hit.
    Sure(f32),
    /// As `Sure(sure)` while the latest steps that read drafts kept `least` of them on average;
    /// else the drafter drafts at one step in [`PROBE`].
    Gated { least: f32, sure: f32 },
}

impl Verify {
    /// The rule decode-bench, and a server that rests a failing drafter, read drafts by when none
    /// is given.
    pub const DEFAULT: &'static str = "gated:2:0.3";
}

/// The chance of each draft that it and all before it hit, by the drafter's `confidence`.
pub(super) fn chances(confidence: &[f32]) -> Vec<f32> {
    let mut all = 1.0;
    let chance = |c: &f32| {
        all *= sigmoid(*c);
        all
    };
    confidence.iter().map(chance).collect()
}

/// A rule that is none of `fixed:<drafts>`, `sure:<chance from 0 to 1>` and
/// `gated:<drafts kept>:<chance>`.
#[derive(Debug, thiserror::Error)]
#[error(
    "`{0}` is none of fixed:<drafts>, sure:<chance from 0 to 1> and gated:<drafts kept>:<chance>"
)]
pub struct VerifyError(String);

impl FromStr for Verify {
    type Err = VerifyError;

    fn from_str(rule: &str) -> Result<Self, Self::Err> {
        let invalid = || VerifyError(rule.to_owned());
        let chance = |p: &str| p.parse::<f32>().ok().filter(|p| (0.0..=1.0).contains(p));
        let kept = |k: &str| k.parse::<f32>().ok().filter(|k| *k >= 0.0);
        match rule.split_once(':') {
            Some(("fixed", n)) => n.parse().map(Self::Fixed).map_err(|_| invalid()),
            Some(("sure", p)) => chance(p).map(Self::Sure).ok_or_else(invalid),
            Some(("gated", rest)) => match rest.split_once(':') {
                Some((k, p)) => (kept(k).zip(chance(p)))
                    .map(|(least, sure)| Self::Gated { least, sure })
                    .ok_or_else(invalid),
                None => Err(invalid()),
            },
            _ => Err(invalid()),
        }
    }
}

/// What decoding with drafts has done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftCounts {
    /// Passes after a sampled token, each with the drafts it read.
    pub steps: usize,
    /// Steps that read drafts.
    pub read: usize,
    /// Drafts read.
    pub drafted: usize,
    /// Drafts the sampler picked.
    pub kept: usize,
}

/// A sequence decoded with one drafter's drafts; each call is handed that drafter.
#[derive(Clone, Debug)]
pub struct Drafting {
    /// What picks the drafts its steps read.
    chooser: Chooser,
    /// The positions a sequence holds at most.
    context: TokenCount,
    memory: DraftMemory,
    /// The windows at the latest positions the sequence was marked at, earliest first.
    marks: Vec<(Position, DraftMemory)>,
    ahead: Option<Ahead>,
    counts: DraftCounts,
    /// What its steps keep of the tokens they read while the drafter rests.
    ring: Option<Ring>,
}

/// The latest tokens a drafting at rest read, at positions one after another, oldest first.
#[derive(Clone, Debug, Default)]
pub struct Ring {
    /// The tokens it holds at most.
    room: TokenCount,
    rows: VecDeque<Row>,
}

/// A token a drafting at rest read.
#[derive(Clone, Debug)]
pub struct Row {
    pub at: Position,
    pub token: TokenId,
    /// Its inputs to the drafter's target layers, as the backbone handed them out.
    pub hidden: Vec<f32>,
}

impl Ring {
    /// Its tokens, oldest first.
    #[must_use]
    pub fn rows(&self) -> &VecDeque<Row> {
        &self.rows
    }

    /// What a pass of `tokens` tokens hands out for the ring: the inputs to `drafter`'s target
    /// layers of its last tokens, as many as the drafter reads of a chunk and the ring holds.
    fn taps<'d>(&self, drafter: &'d Drafter, tokens: usize) -> Taps<'d> {
        let read = drafter.taps(drafter.reads(tokens).min(self.room.0 as usize));
        Taps { picks: &[], ..read }
    }

    /// Keeps `tokens`, the last a pass read before position `next`, with a row of `hidden` each.
    /// Tokens that do not follow its latest take the place of all it holds.
    fn keep(&mut self, next: Position, tokens: &[TokenId], hidden: &[f32]) {
        if hidden.is_empty() {
            return;
        }
        let width = hidden.len() / tokens.len();
        let first = next.0 - u32::try_from(tokens.len()).expect("chunks fit in u32");
        if (self.rows.back()).is_some_and(|latest| latest.at.0 + 1 != first) {
            self.rows.clear();
        }
        let rows = tokens.iter().zip(hidden.chunks_exact(width)).zip(first..);
        self.rows.extend(rows.map(|((token, hidden), at)| Row {
            at: Position(at),
            token: *token,
            hidden: hidden.to_vec(),
        }));
        self.trim();
    }

    /// Drops its oldest tokens past its room.
    fn trim(&mut self) {
        let over = self.rows.len().saturating_sub(self.room.0 as usize);
        self.rows.drain(..over);
    }

    /// Drops the tokens from `to` on, where the sequence went back to.
    fn rewind(&mut self, to: Position) {
        while self.rows.back().is_some_and(|row| row.at >= to) {
            self.rows.pop_back();
        }
    }
}

/// How many marks of the windows a sequence decoded with drafts keeps: its latest.
const MARKS: usize = 4;

/// How many of the latest steps that read drafts a gated rule weighs.
const LATEST: u8 = 8;

/// A gated rule's drafter, while the drafts were not kept, drafts at one step in this many.
const PROBE: usize = 16;

/// What the latest steps that read drafts kept, for a gated rule.
#[derive(Clone, Debug, Default)]
pub struct History {
    /// The drafts each kept, oldest first.
    kept: VecDeque<f32>,
    /// Steps since the drafter last drafted.
    resting: usize,
}

impl History {
    /// Whether the next step drafts under `verify`; counts it.
    pub(crate) fn drafts(&mut self, verify: Verify) -> bool {
        let drafts = match verify {
            Verify::Gated { least, .. } => {
                self.kept.len() < usize::from(LATEST)
                    || self.kept.iter().sum::<f32>() >= least * f32::from(LATEST)
                    || self.resting + 1 >= PROBE
            }
            Verify::Fixed(_) | Verify::Sure(_) => true,
        };
        self.resting = if drafts { 0 } else { self.resting + 1 };
        drafts
    }

    /// Adds a step that kept `kept` of the drafts it read.
    pub(crate) fn push(&mut self, kept: usize) {
        if self.kept.len() == usize::from(LATEST) {
            self.kept.pop_front();
        }
        self.kept
            .push_back(u16::try_from(kept).map_or(f32::MAX, f32::from));
    }
}

/// A step's pass: the tokens it read past those the sampler has picked.
#[derive(Clone, Debug)]
struct Ahead {
    phase: Phase,
    /// The chance of each draft made that it and all before it hit, when the drafter ran.
    chances: Option<Vec<f32>>,
    /// From the token before to the logits.
    time: Duration,
    /// The position of the sampled token that starts the step.
    at: Position,
    /// Whether the step marked the sequence there.
    marked: bool,
    /// The sampled token, then the drafts.
    fed: Vec<TokenId>,
    /// The logits after each fed token.
    logits: Vec<f32>,
    /// Each fed token's inputs to the target layers.
    hidden: Vec<f32>,
    /// Each fed token's row as the head read it.
    normed: Vec<f32>,
    /// Each fed token's picks at the target layers.
    picks: Vec<Vec<Vec<usize>>>,
    /// How many fed tokens the sampler has picked.
    taken: usize,
}

impl Drafting {
    /// Decoding with `drafter`'s drafts, as many a step as `chooser` picks, within `context`.
    #[must_use]
    pub fn new(drafter: &Drafter, chooser: impl Into<Chooser>, context: TokenCount) -> Self {
        Self {
            chooser: chooser.into(),
            context,
            memory: drafter.memory(),
            marks: Vec::new(),
            ahead: None,
            counts: DraftCounts::default(),
            ring: None,
        }
    }

    /// Rests the drafter: a step reads the picked token alone, a ring keeps the latest `room`
    /// tokens read with what the drafter reads of them, and the marks of the windows are dropped.
    pub fn rest(&mut self, room: TokenCount) {
        let ring = self.ring.get_or_insert_with(Ring::default);
        ring.room = room;
        ring.trim();
        self.marks.clear();
    }

    /// Ends a rest: the windows start anew with the ring's latest tokens as `drafter` reads them,
    /// and steps draft again, a gated rule weighing them from the start.
    pub fn wake(&mut self, drafter: &Drafter) {
        let Some(ring) = self.ring.take() else {
            return;
        };
        self.memory = drafter.memory();
        if let Chooser::Set(_, history) = &mut self.chooser {
            *history = History::default();
        }
        let Some(latest) = ring.rows.back() else {
            return;
        };
        let first = ring.rows.len() - drafter.reads(ring.rows.len());
        let hidden: Vec<f32> = (ring.rows.range(first..))
            .flat_map(|row| &row.hidden)
            .copied()
            .collect();
        let handout = Handout {
            last: latest.at,
            hidden: &hidden,
            normed: &[],
            picks: &[],
        };
        drafter.keep(handout, &mut self.memory);
    }

    /// The ring of a drafting at rest.
    #[must_use]
    pub fn ring(&self) -> Option<&Ring> {
        self.ring.as_ref()
    }

    /// Keeps the windows as they stand at `at`, where the sequence is marked, to go back to; at
    /// rest the ring alone follows the sequence.
    pub fn mark(&mut self, at: Position) {
        if self.ring.is_some() {
            return;
        }
        self.marks.retain(|(marked, _)| *marked < at);
        if self.marks.len() == MARKS {
            self.marks.remove(0);
        }
        self.marks.push((at, self.memory.shared()));
    }

    /// Takes the windows back to the latest mark at or before `to`, where the sequence went back
    /// to, or without one to those `drafter` starts with; the drafts read ahead are left behind.
    /// At rest the ring drops its tokens from `to` on.
    pub fn rewind(&mut self, drafter: &Drafter, to: Position) {
        self.ahead = None;
        if let Some(ring) = &mut self.ring {
            ring.rewind(to);
            return;
        }
        self.marks.retain(|(marked, _)| *marked <= to);
        self.memory = match self.marks.last() {
            Some((at, memory)) if *at == to => memory.shared(),
            _ => drafter.memory(),
        };
    }

    /// Takes the windows back to those `drafter` starts with, drops their marks and empties the
    /// ring, for a new sequence.
    pub fn restart(&mut self, drafter: &Drafter) {
        self.ahead = None;
        self.marks.clear();
        self.memory = drafter.memory();
        if let Some(ring) = &mut self.ring {
            ring.rows.clear();
        }
    }

    /// The drafts read ahead that the sampler has yet to pick.
    #[must_use]
    pub fn ahead(&self) -> &[TokenId] {
        self.ahead
            .as_ref()
            .map_or(&[], |ahead| &ahead.fed[ahead.taken..])
    }

    #[must_use]
    pub const fn counts(&self) -> DraftCounts {
        self.counts
    }

    /// Host memory its windows, their marks and its ring take in a clone.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let marks = self.marks.iter().map(|(_, memory)| memory.bytes());
        let rows = self.ring.iter().flat_map(|ring| &ring.rows);
        let ring: usize = rows.map(|row| row.hidden.len() * size_of::<f32>()).sum();
        self.memory.bytes() + marks.sum::<usize>() + ring
    }

    /// The rule set by hand its drafts are read by, when one is.
    #[must_use]
    pub const fn verify(&self) -> Option<Verify> {
        match &self.chooser {
            Chooser::Tuned(_) => None,
            Chooser::Set(verify, _) => Some(*verify),
        }
    }

    /// Feeds `tokens` of a prompt to `sequence` in `model`, keeps what `drafter` reads of them,
    /// in the ring at rest, and gives the logits after the last.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`], and when the sequence cannot go back to a step's mark.
    pub fn read(
        &mut self,
        drafter: &Drafter,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
    ) -> Vec<f32> {
        self.settle(model, sequence);
        if let Some(ring) = &mut self.ring {
            let taps = ring.taps(drafter, tokens.len());
            let tapped = model.forward_tapped(tokens, sequence, Rows::Last, taps);
            let kept = &tokens[tokens.len() - taps.tokens..];
            ring.keep(sequence.next(), kept, &tapped.hidden);
            return tapped.logits;
        }
        let taps = drafter.taps(drafter.reads(tokens.len()));
        let tapped = model.forward_tapped(tokens, sequence, Rows::Last, taps);
        let handout = Handout {
            last: Position(sequence.next().0 - 1),
            hidden: &tapped.hidden,
            normed: &tapped.normed,
            picks: tapped.picks.last().map_or(&[], Vec::as_slice),
        };
        drafter.keep(handout, &mut self.memory);
        tapped.logits
    }

    /// Feeds `token` of `phase`, the one the sampler picked, to `sequence` in `model` and gives
    /// the logits after it: from the step's pass when it is the next draft read, else from a pass
    /// of it and the drafts `drafter` makes after it. At rest the pass reads it alone, for the
    /// ring to keep.
    ///
    /// # Panics
    ///
    /// As [`Drafting::read`].
    pub fn next(
        &mut self,
        drafter: &Drafter,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
        phase: Phase,
    ) -> Vec<f32> {
        if self.ring.is_none()
            && let Some(ahead) = self.ahead.as_mut()
            && ahead.fed.get(ahead.taken) == Some(&token)
        {
            self.counts.kept += 1;
            return self.taken(drafter, model);
        }
        let began = Instant::now();
        if let Some(ahead) = self.cut_back(model, sequence) {
            let step = Step {
                chances: ahead.chances.as_deref(),
                read: ahead.fed.len() - 1,
                kept: ahead.taken - 1,
                time: ahead.time + began.elapsed(),
                further: Duration::ZERO,
            };
            self.chooser.push(ahead.phase, step);
        }
        if let Some(ring) = &mut self.ring {
            let taps = ring.taps(drafter, 1);
            let tapped = model.forward_tapped(&[token], sequence, Rows::Last, taps);
            ring.keep(sequence.next(), &[token][..taps.tokens], &tapped.hidden);
            self.counts.steps += 1;
            return tapped.logits;
        }
        let began = Instant::now();
        let at = sequence.next();
        let room = (self.context.0.saturating_sub(at.0 + 1)) as usize;
        let plan = (room > 0).then(|| self.chooser.plan(phase)).flatten();
        let (mut drafts, mut chances) = (Vec::new(), None);
        if let Some(plan) = plan
            && let Some(draft) = drafter.draft_next(model, sequence, token, &self.memory, plan)
        {
            let made = self::chances(&draft.confidence);
            drafts.extend_from_slice(&draft.tokens[..plan.reads(&made).min(room)]);
            chances = Some(made);
        }
        // Drafts are read only where the sequence can go back to: whether this step made the mark.
        let mark = (!drafts.is_empty())
            .then(|| model.mark(sequence).ok())
            .flatten();
        let fed: Vec<TokenId> = [token].into_iter().chain(drafts).collect();
        let fed = if mark.is_some() {
            fed
        } else {
            fed[..1].to_vec()
        };
        let marked = mark == Some(true);
        let taps = drafter.taps(fed.len());
        let tapped = model.forward_tapped(&fed, sequence, Rows::Each, taps);
        self.counts.steps += 1;
        self.counts.read += usize::from(fed.len() > 1);
        self.counts.drafted += fed.len() - 1;
        self.ahead = Some(Ahead {
            phase,
            chances,
            time: began.elapsed(),
            at,
            marked,
            fed,
            logits: tapped.logits,
            hidden: tapped.hidden,
            normed: tapped.normed,
            picks: tapped.picks,
            taken: 0,
        });
        self.taken(drafter, model)
    }

    /// Takes the next fed token as picked: what the backbone handed out for it goes to
    /// `drafter`, its logits are given.
    fn taken(&mut self, drafter: &Drafter, model: &Model) -> Vec<f32> {
        let ahead = self.ahead.as_mut().expect("a step's pass");
        let row = ahead.taken;
        ahead.taken += 1;
        let rows = ahead.fed.len();
        let (width, dim) = (ahead.hidden.len() / rows, ahead.normed.len() / rows);
        let handout = Handout {
            last: Position(ahead.at.0 + u32::try_from(row).expect("blocks fit in u32")),
            hidden: &ahead.hidden[row * width..(row + 1) * width],
            normed: &ahead.normed[row * dim..(row + 1) * dim],
            picks: ahead.picks.get(row).map_or(&[], Vec::as_slice),
        };
        drafter.keep(handout, &mut self.memory);
        let vocab = model.vocab();
        ahead.logits[row * vocab..(row + 1) * vocab].to_vec()
    }

    /// Takes the drafts the sampler passed over out of `sequence` in `model`: the step's pass cut
    /// back after the tokens it picked, or where the model cannot, back to the step's mark and
    /// those tokens read again.
    ///
    /// # Panics
    ///
    /// When the sequence cannot go back to the step's mark.
    pub fn settle(&mut self, model: &Model, sequence: &mut Sequence) {
        self.cut_back(model, sequence);
    }

    /// Settles as `settle` does, and gives the step's pass.
    fn cut_back(&mut self, model: &Model, sequence: &mut Sequence) -> Option<Ahead> {
        let ahead = self.ahead.take()?;
        if ahead.taken < ahead.fed.len() {
            let picked = &ahead.fed[..ahead.taken];
            let to = Position(ahead.at.0 + u32::try_from(ahead.taken).expect("blocks fit in u32"));
            let cut = model.cut(sequence, to, picked);
            if !cut.expect("the GPU copies the keys back") {
                let back = model.rewind(sequence, ahead.at);
                assert_eq!(
                    back.expect("the GPU copies the mark back"),
                    Some(ahead.at),
                    "the step's mark"
                );
                model.forward(picked, sequence);
            }
        }
        if ahead.marked {
            model.unmark(sequence, ahead.at);
        }
        Some(ahead)
    }
}
