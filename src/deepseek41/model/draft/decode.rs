//! Decoding with drafts: the backbone reads the token the sampler picked and the drafts after it
//! in one pass, and serves the logits after each draft the sampler then picks from that pass.

#[cfg(test)]
mod tests;

use super::{DraftMemory, Drafter, Handout};
use crate::deepseek41::model::{Model, Rows, Sequence};
use crate::ops::sigmoid;
use crate::tokens::{Position, TokenCount, TokenId};
use std::collections::VecDeque;
use std::str::FromStr;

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
    /// The rule the server and decode-bench read drafts by when none is given.
    pub const DEFAULT: &'static str = "gated:2:0.3";

    /// How many of `confidence`'s drafts a step reads.
    fn drafts(self, confidence: &[f32]) -> usize {
        match self {
            Self::Fixed(n) => n.min(confidence.len()),
            Self::Sure(least) | Self::Gated { sure: least, .. } => {
                let mut survive = 1.0;
                (confidence.iter())
                    .take_while(|c| {
                        survive *= sigmoid(**c);
                        survive >= least
                    })
                    .count()
            }
        }
    }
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
    /// Drafts read.
    pub drafted: usize,
    /// Drafts the sampler picked.
    pub kept: usize,
}

/// A sequence decoded with one drafter's drafts; each call is handed that drafter.
#[derive(Debug)]
pub struct Drafting {
    verify: Verify,
    /// The positions a sequence holds at most.
    context: TokenCount,
    memory: DraftMemory,
    /// The windows at the latest positions the sequence was marked at, earliest first.
    marks: Vec<(Position, DraftMemory)>,
    ahead: Option<Ahead>,
    counts: DraftCounts,
    history: History,
}

/// How many marks of the windows a sequence decoded with drafts keeps: its latest.
const MARKS: usize = 4;

/// How many of the latest steps that read drafts a gated rule weighs.
const LATEST: u8 = 8;

/// A gated rule's drafter, while the drafts were not kept, drafts at one step in this many.
const PROBE: usize = 16;

/// What the latest steps that read drafts kept, for a gated rule.
#[derive(Debug, Default)]
struct History {
    /// The drafts each kept, oldest first.
    kept: VecDeque<f32>,
    /// Steps since the drafter last drafted.
    resting: usize,
}

impl History {
    /// Whether the next step drafts under `verify`; counts it.
    fn drafts(&mut self, verify: Verify) -> bool {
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
    fn push(&mut self, kept: usize) {
        if self.kept.len() == usize::from(LATEST) {
            self.kept.pop_front();
        }
        self.kept
            .push_back(u16::try_from(kept).map_or(f32::MAX, f32::from));
    }
}

/// A step's pass: the tokens it read past those the sampler has picked.
#[derive(Debug)]
struct Ahead {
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
    /// Decoding with `drafter`'s drafts, as many a step as `verify` takes, within `context`.
    #[must_use]
    pub fn new(drafter: &Drafter, verify: Verify, context: TokenCount) -> Self {
        Self {
            verify,
            context,
            memory: drafter.memory(),
            marks: Vec::new(),
            ahead: None,
            counts: DraftCounts::default(),
            history: History::default(),
        }
    }

    /// Keeps the windows as they stand at `at`, where the sequence is marked, to go back to.
    pub fn mark(&mut self, at: Position) {
        self.marks.retain(|(marked, _)| *marked < at);
        if self.marks.len() == MARKS {
            self.marks.remove(0);
        }
        self.marks.push((at, self.memory.clone()));
    }

    /// Takes the windows back to the latest mark at or before `to`, where the sequence went back
    /// to, or without one to those `drafter` starts with; the drafts read ahead are left behind.
    pub fn rewind(&mut self, drafter: &Drafter, to: Position) {
        self.ahead = None;
        self.marks.retain(|(marked, _)| *marked <= to);
        self.memory = match self.marks.last() {
            Some((at, memory)) if *at == to => memory.clone(),
            _ => drafter.memory(),
        };
    }

    /// Takes the windows back to those `drafter` starts with, and drops their marks, for a new
    /// sequence.
    pub fn restart(&mut self, drafter: &Drafter) {
        self.ahead = None;
        self.marks.clear();
        self.memory = drafter.memory();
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

    /// Feeds `tokens` of a prompt to `sequence` in `model`, keeps what `drafter` reads of them
    /// and gives the logits after the last.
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

    /// Feeds `token`, the one the sampler picked, to `sequence` in `model` and gives the logits
    /// after it: from the step's pass when it is the next draft read, else from a pass of it and
    /// the drafts `drafter` makes after it.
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
    ) -> Vec<f32> {
        if let Some(ahead) = self.ahead.as_mut()
            && ahead.fed.get(ahead.taken) == Some(&token)
        {
            self.counts.kept += 1;
            return self.taken(drafter, model);
        }
        self.settle(model, sequence);
        let at = sequence.next();
        let room = (self.context.0.saturating_sub(at.0 + 1)) as usize;
        let draft = (room > 0 && self.history.drafts(self.verify))
            .then(|| drafter.draft_next(model, sequence, token, &self.memory))
            .flatten();
        let drafts = draft.map_or_else(Vec::new, |draft| {
            let n = self.verify.drafts(&draft.confidence).min(room);
            draft.tokens[..n].to_vec()
        });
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
        self.counts.drafted += fed.len() - 1;
        self.ahead = Some(Ahead {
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
        let Some(ahead) = self.ahead.take() else {
            return;
        };
        if ahead.fed.len() > 1 {
            self.history.push(ahead.taken - 1);
        }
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
    }
}
