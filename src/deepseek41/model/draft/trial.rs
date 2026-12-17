//! A trial of a drafter at rest: it drafts after the tokens a ring kept and counts, as decoding
//! with the drafts does, the drafts a rule reads and those the tokens that followed were, one
//! draft a slice of work.

#[cfg(test)]
mod tests;

use super::decode::{Ring, chances};
use super::{DraftCounts, DraftMemory, Drafter, Handout, Verify};
use crate::deepseek41::model::Model;
use crate::payoff::Plan;
use crate::tokens::Position;

/// A drafter's drafts after the tokens of a ring, step by step as decoding goes: a step drafts
/// after a token, reads the drafts its rule takes, keeps those the tokens that followed were, and
/// the next drafts after the token that follows them.
#[derive(Debug)]
pub struct Trial {
    verify: Verify,
    /// The windows, which hold the ring's tokens before `held`.
    memory: DraftMemory,
    /// The first token the windows have yet to take.
    held: Position,
    /// The token the next step drafts after.
    anchor: Position,
    counts: DraftCounts,
}

impl Trial {
    /// A trial of `drafter` under `verify` over the tokens `ring` holds from `from` on, where an
    /// answer began. Its steps draft from windows as full as decoding has them: the first drafts
    /// after the first of those tokens with a window's tokens before it in the ring, or with all
    /// its sequence's.
    #[must_use]
    pub fn new(drafter: &Drafter, verify: Verify, ring: &Ring, from: Position) -> Self {
        let window = u32::try_from(drafter.reads(usize::MAX)).unwrap_or(u32::MAX);
        let first = ring.rows().front().map_or(0, |row| row.at.0);
        // A ring that begins with its sequence holds all the tokens before each of its others.
        let full = if first == 0 {
            1
        } else {
            first.saturating_add(window)
        };
        let anchor = from.0.max(full);
        Self {
            verify,
            memory: drafter.memory(),
            held: Position(anchor.saturating_sub(window).max(first)),
            anchor: Position(anchor),
            counts: DraftCounts::default(),
        }
    }

    /// What decoding its tokens with the drafts counts for the steps made so far.
    #[must_use]
    pub const fn counts(&self) -> DraftCounts {
        self.counts
    }

    /// A slice of the trial's work over `ring`, the ring it began over with the tokens it took
    /// since: hands the windows the tokens before the next step's, a step's at most, and once they
    /// hold them makes the step. Says whether a step is left: none is where the ring lacks the
    /// step's token or one the windows have yet to take.
    ///
    /// # Panics
    ///
    /// As [`Drafter::draft`].
    pub fn slice(&mut self, drafter: &Drafter, model: &Model, ring: &Ring) -> bool {
        let rows = ring.rows();
        let Some(first) = rows.front().map(|row| row.at.0) else {
            return false;
        };
        let index = |at: Position| at.0.checked_sub(first).map(|index| index as usize);
        let (Some(held), Some(anchor)) = (index(self.held), index(self.anchor)) else {
            return false;
        };
        if anchor >= rows.len() {
            return false;
        }
        let after = |index: usize| Position(rows[index].at.0 + 1);
        // A step's tokens: the one drafted after and a block of drafts.
        let upto = anchor.min(held + drafter.settings().block + 1);
        if upto > held {
            let hidden: Vec<f32> = (rows.range(held..upto))
                .flat_map(|row| &row.hidden)
                .copied()
                .collect();
            let handout = Handout {
                last: rows[upto - 1].at,
                hidden: &hidden,
                normed: &[],
                picks: &[],
            };
            drafter.keep(handout, &mut self.memory);
            self.held = after(upto - 1);
        }
        if upto < anchor {
            return true;
        }
        let last = Position(self.anchor.0 - 1);
        let plan = Plan::from(self.verify);
        let draft = drafter.draft(model, rows[anchor].token, last, &self.memory, plan);
        let read = plan.reads(&chances(&draft.confidence));
        let followed = rows.range(anchor + 1..).map(|row| &row.token);
        let kept = (draft.tokens[..read].iter().zip(followed))
            .take_while(|(draft, token)| draft == token)
            .count();
        self.counts.steps += 1;
        self.counts.read += usize::from(read > 0);
        self.counts.drafted += read;
        self.counts.kept += kept;
        self.anchor = after(anchor + kept);
        anchor + kept + 1 < rows.len()
    }
}
