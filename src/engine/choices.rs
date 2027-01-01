//! Times the ways that the GPUs' launches have to choose from in passes of the model, between answers. Every choice of
//! a pass takes turns with its ways at once, and then whole passes are run both ways: only what clearly has the GPUs
//! work less in them stays, whatever the host takes meanwhile. Of passes too long for that some launches run by
//! themselves.

#[cfg(test)]
mod tests;

use super::Desk;
use super::between::Work;
use super::tiles::Store;
use crate::experts::limits::STEP_TOKENS;
use crate::gpu::{Changed, Gpu, GpuError};
use crate::model::{Model, Saved, Sequence, Zeros};
use crate::quickest::turns::{MOST_TURNS, TURNS, Turns};
use crate::stats::Milliseconds;
use crate::tokenizer::Tokenizer;
use crate::tokens::{Position, TokenCount, TokenId};
use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::mem;
use std::time::{Duration, Instant};

/// What the passes read: text of which the first tokens stay the same between versions of yas.
const TEXT: &str = include_str!("../../LICENSE-APACHE");

/// The tokens of the shortest read; each one after it has twice as many.
const SHORTEST: usize = 16;

/// The tokens that a conversation has read before its steps are timed.
const BEFORE: usize = 256;

/// The longest that a pass of more than a step's tokens may take, by the one before: a prompt that comes meanwhile waits
/// for it.
const LONGEST: Duration = Duration::from_millis(300);

/// The most passes of one count of tokens: what they leave untimed, as launches that few passes have, stays as it is.
/// How a prompt's experts are taken and the blocks for each such way are timed one after another, in up to 294 passes.
const MOST: usize = 300;

/// The part of its GPU's work in a pass that a choice must save by its launches' own times for whole passes to tell:
/// less is lost in what they stray by.
const TELLS: u32 = 1_000;

/// The part of what several choices save by their launches' own times that whole passes must gain for all of them to
/// stay: with less, some may slow passes down.
const GAINS: f64 = 0.5;

/// About how long whole passes run for the same choices: short ones, which stray more, take more turns.
const WHOLE: Duration = Duration::from_millis(400);

/// Times the choices of some GPUs in passes of a model.
pub struct Passes<'g> {
    cards: &'g [Gpu],
    tokenizer: &'g Tokenizer,
    text: Vec<TokenId>,
    /// The counts of tokens yet to run, the next one last, and those whose passes would take long.
    left: Vec<usize>,
    long: Vec<usize>,
    trial: Option<Trial>,
    before: Before,
    /// What came of the passes since they were last told of.
    done: Done,
}

/// What passes came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Done {
    pub passes: usize,
    pub took: Duration,
    /// The choices timed, and those whose launches take another way since.
    pub timed: usize,
    pub changed: usize,
    /// The counts of tokens for whose passes a GPU had no room.
    pub roomless: usize,
}

impl Done {
    /// Whether there was room for the passes of every count of tokens.
    pub(super) const fn all_ran(&self) -> bool {
        self.roomless == 0
    }
}

/// Passes of one count of tokens.
struct Trial {
    tokens: usize,
    passes: usize,
    /// The conversation of a few tokens' passes, and the tokens it has read.
    sequence: Option<(Sequence, usize)>,
    stage: Stage,
}

/// The text that a conversation reads before its steps are timed, in pieces that a prompt waits for no longer than
/// [`LONGEST`]. It lies in host memory: a prompt finds the GPUs' free, and the steps of every trial go on from it.
struct Before {
    saved: Option<Saved>,
    /// The tokens read, and those that the next piece has at most.
    read: usize,
    next: usize,
}

impl Before {
    /// None of it read yet.
    const fn new() -> Self {
        Self {
            saved: None,
            read: 0,
            next: STEP_TOKENS,
        }
    }

    /// The tokens of the next piece of `all` that are to be read; none once they are.
    fn piece(&self, all: usize) -> usize {
        self.next.min(all.saturating_sub(self.read))
    }

    /// Counts a piece of `tokens` tokens that `took` so long as read, and has the next take as many as fit the time.
    fn learn(&mut self, tokens: usize, took: Duration) {
        self.read += tokens;
        if took > LONGEST {
            self.next = (tokens / 2).max(1);
        } else if took * 2 <= LONGEST {
            self.next = tokens * 2;
        }
    }

    /// A conversation in `model` that has read it.
    fn restored(&mut self, model: &Model) -> Result<Sequence, GpuError> {
        let Some(saved) = self.saved.take() else {
            return Ok(model.sequence());
        };
        let mut sequence = model.restore(saved)?;
        self.saved = Some(model.saved(&mut sequence)?);
        Ok(sequence)
    }
}

/// What came of a pass of a trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Came {
    GoesOn,
    /// It was the last.
    Ended,
    /// A GPU had no room for it.
    NoRoom,
}

/// What the next pass of a trial is for.
enum Stage {
    /// It finds the choices, and has each launch's memory and work at hand for the next ones.
    First,
    /// Its launches are timed.
    Race,
    /// The same of launches that a pass too long to time runs, by themselves.
    Alone { first: bool },
    /// It is timed as a whole, with the ways that launches began with or those timed.
    Whole(Whole),
}

/// Choices that the ways timed change, each with its GPU's place, the one that saves the most first.
type OnCards = Vec<(usize, Changed)>;

/// Choices that whole passes tell of at once.
#[derive(Clone, Debug, Default)]
struct Together {
    of: OnCards,
    /// Whether passes were quicker with these and others: they then stay unless passes are typically slower with them.
    proven: bool,
}

/// Whole passes by the ways timed, in turn with ones by the ways before: for all choices that they change, and where
/// passes gain less than [`GAINS`] by that, though it would show, for each half of them, down to single ones.
struct Whole {
    /// The choices that the passes under way are for, and those after them, whose launches meanwhile go as before unless
    /// they are proven.
    now: Together,
    left: Vec<Together>,
    /// Passes of both that go ahead of those timed.
    before: usize,
    turns: Turns,
    /// How many turns the choices have.
    most: usize,
}

/// The passes by the ways before and those by the ways timed.
const BEGUN: usize = 0;
const TIMED: usize = 1;

/// What becomes of choices once whole passes were timed.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Judged {
    Stay(OnCards),
    TakenBack(OnCards),
    /// Some of them may slow passes down, so their halves are timed apart.
    Halved,
}

/// The value in the middle of `of`, which holds some.
fn middle(mut of: Vec<f64>) -> f64 {
    of.sort_by(f64::total_cmp);
    of[of.len() / 2]
}

impl Whole {
    /// For what is `changed`, in passes that each take `pass`.
    fn new(mut changed: OnCards, pass: Duration) -> Self {
        changed.sort_by_key(|(_, changed)| Reverse(changed.saves));
        let pairs = WHOLE.as_nanos() / (2 * pass.as_nanos()).max(1);
        let most =
            usize::try_from(pairs).map_or(MOST_TURNS, |pairs| pairs.clamp(TURNS, MOST_TURNS));
        Self {
            turns: Turns::of(2, most, changed.len() as u64),
            now: Together {
                of: changed,
                proven: false,
            },
            left: Vec::new(),
            before: 2,
            most,
        }
    }

    /// The place of `passes` among the [`Turns`], which end once the second cannot be clearly quicker any more.
    const fn place(&self, passes: usize) -> usize {
        if self.now.proven { 1 - passes } else { passes }
    }

    /// Whether the next pass takes the ways before any was timed, none once all ran.
    fn next(&self) -> Option<bool> {
        match self.before {
            0 => (self.turns.next()).map(|place| place == self.place(BEGUN)),
            before => Some(before % 2 == 0),
        }
    }

    /// Whether the next pass is to read the tokens of the one before again, by the other ways: what they pick decides how
    /// long it takes too.
    fn reads_again(&self) -> bool {
        self.before == 1 || (self.before == 0 && self.turns.goes_on())
    }

    /// The choices whose launches take the ways before any was timed in the next pass.
    fn held_back(&self) -> impl Iterator<Item = &(usize, Changed)> {
        let began = self.next().unwrap_or(false);
        let of = self.now.of.iter().filter(move |_| began);
        let left = self.left.iter().filter(|left| !left.proven);
        of.chain(left.flat_map(|left| &left.of))
    }

    /// How long the GPUs of the choices under way worked in a pass in which each GPU `worked` so long.
    fn on_its_gpus(&self, worked: &[Duration]) -> Duration {
        let of: BTreeSet<usize> = self.now.of.iter().map(|&(at, _)| at).collect();
        of.into_iter().map(|at| worked[at]).sum()
    }

    /// Learns how long the GPUs of its choices worked in the next pass.
    fn learn(&mut self, worked: Duration) {
        match self.before {
            0 => self.turns.learn(worked),
            _ => self.before -= 1,
        }
    }

    /// What the choices save in a pass by their launches' own times.
    fn saves(&self) -> Duration {
        self.now.of.iter().map(|(_, changed)| changed.saves).sum()
    }

    /// What passes typically took by the ways before and by those timed, and in how many of how many turns the latter took
    /// less.
    fn told(&self) -> ([Milliseconds; 2], usize, usize) {
        let typical = [BEGUN, TIMED].map(|passes| self.turns.typical(self.place(passes)));
        let (turns, second) = self.turns.won(1);
        let won = if self.now.proven {
            turns - second
        } else {
            second
        };
        (typical, won, turns)
    }

    /// Whether the choices are to be timed in halves, `quicker` or not with all of them: passes gain less than [`GAINS`] of
    /// what the launches' times tell, and stray by so little that as large a gain would show, by twice what the typical
    /// difference between the two passes of a turn is off by.
    fn divides(&self, quicker: bool) -> bool {
        let gains = self.gains();
        let typical = middle(gains.clone());
        let strays = middle(gains.iter().map(|gain| (gain - typical).abs()).collect());
        // The median of `n` normal values is off by 1.25 deviations over the root of `n`, each 1.48 of their typical ones.
        let off = 1.25 * 1.48 * strays / f64::from(u32::try_from(gains.len()).unwrap_or(1)).sqrt();
        let told = Milliseconds::from(self.saves()).0;
        self.now.of.len() > 1 && told > 2.0 * off && (!quicker || typical < GAINS * told)
    }

    /// The milliseconds that passes gained by the ways timed in each turn.
    fn gains(&self) -> Vec<f64> {
        let [begun, timed] = [BEGUN, TIMED].map(|passes| self.turns.times(self.place(passes)));
        let pairs = begun.zip(timed);
        pairs.map(|(begun, timed)| begun.0 - timed.0).collect()
    }

    /// What becomes of the choices whose passes all ran, and has the next ones follow.
    fn judge(&mut self) -> Judged {
        let quicker = if self.now.proven {
            middle(self.gains()) >= 0.0
        } else {
            self.turns.ranked()[0] == self.place(TIMED)
        };
        let divides = self.divides(quicker);
        let mut of = mem::take(&mut self.now).of;
        let judged = if divides {
            let half = of.split_off(of.len() / 2);
            let halves = [half, of].map(|of| Together {
                of,
                proven: quicker,
            });
            self.left.extend(halves);
            Judged::Halved
        } else if quicker {
            Judged::Stay(of)
        } else {
            Judged::TakenBack(of)
        };
        self.now = self.left.pop().unwrap_or_default();
        self.turns = Turns::of(2, self.most, self.now.of.len() as u64);
        self.before = 2;
        judged
    }

    /// The choices that no passes confirmed yet, nor told to go as before.
    fn unconfirmed(self) -> impl Iterator<Item = (usize, Changed)> {
        let left = self.left.into_iter().flat_map(|left| left.of);
        self.now.of.into_iter().chain(left)
    }

    /// Whether choices are left to run passes for.
    fn goes_on(&self) -> bool {
        !self.now.of.is_empty()
    }
}

/// The counts of tokens that a model of `context` tokens is timed with, the first one last: each of a step's, the most
/// common first, and reads of more and more.
fn counts(context: usize) -> Vec<usize> {
    let reads = (0..usize::BITS - SHORTEST.ilog2() - 1).map(|n| SHORTEST << n);
    let reads = reads.take_while(|&tokens| tokens < context);
    let mut counts: Vec<usize> = (1..=STEP_TOKENS).chain(reads).collect();
    counts.reverse();
    counts
}

/// What came of launches that ran by themselves for the time after `passes`, with `left` choices yet to be timed.
const fn came_alone(ran: Zeros, left: usize, passes: usize) -> Came {
    match ran {
        Zeros::NoRoom => Came::NoRoom,
        Zeros::Ran if left > 0 && passes < MOST => Came::GoesOn,
        Zeros::Ran | Zeros::NoReads => Came::Ended,
    }
}

impl<'g> Passes<'g> {
    /// On `cards`, of text that `tokenizer` tells apart, with every count of tokens that a model of `context` tokens
    /// has, or none where all is `known`.
    #[must_use]
    pub fn new(
        cards: &'g [Gpu],
        tokenizer: &'g Tokenizer,
        context: TokenCount,
        known: bool,
    ) -> Self {
        let left = if known {
            Vec::new()
        } else {
            counts(context.0 as usize)
        };
        Self {
            cards,
            tokenizer,
            text: Vec::new(),
            left,
            long: Vec::new(),
            trial: None,
            before: Before::new(),
            done: Done::default(),
        }
    }

    /// Runs the next pass on `model`, where launches have ways yet to be timed, and gives whether it did. One that fails
    /// is the last.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn step(&mut self, model: &Model) -> Result<bool, GpuError> {
        let began = Instant::now();
        let Some(mut trial) = self.trial.take().or_else(|| self.next_trial()) else {
            return Ok(false);
        };
        if self.text.is_empty() {
            self.text = self.tokenizer.encode(TEXT).unwrap_or_default();
            let start = self.tokenizer.bos().unwrap_or(self.tokenizer.eos());
            self.text.insert(0, start);
        }
        let came = (model.places()).unnoticed(|| self.pass(model, &mut trial));
        let came = match came {
            Err(err) if err.is_full() => {
                tracing::debug!("{err}: no room to time passes of {} tokens", trial.tokens);
                model.places().make_way().map(|_| Came::NoRoom)
            }
            came => came,
        };
        if self.follow(trial, &came) {
            // The driver keeps the memory of dropped graphs for new ones alone, which the next count's then take.
            model.drop_captures();
            if self.left.iter().all(|&left| left > STEP_TOKENS) {
                self.before = Before::new();
            }
            if self.left.is_empty()
                && self.long.is_empty()
                && let Err(err) = model.fill_unused()
            {
                tracing::warn!("cannot fill the memory that passes took from experts again: {err}");
            }
        }
        came?;
        self.done.passes += 1;
        self.done.took += began.elapsed();
        Ok(true)
    }

    /// Has `trial` go on or end by what `came` of its latest pass, and gives whether it ended.
    fn follow(&mut self, trial: Trial, came: &Result<Came, GpuError>) -> bool {
        match came {
            Ok(Came::GoesOn) => {
                self.trial = Some(trial);
                return false;
            }
            Ok(Came::Ended) => {}
            Ok(Came::NoRoom) => {
                self.done.roomless += 1;
                self.cut_short(trial);
            }
            Err(_) => {
                self.cut_short(trial);
                self.left.clear();
                self.long.clear();
                self.done = Done::default();
            }
        }
        true
    }

    /// Ends `trial` early: its launches go as before, for the next start to time, also those that whole passes had yet to
    /// confirm.
    fn cut_short(&self, trial: Trial) {
        self.cards.iter().for_each(Gpu::drop_trial);
        if let Stage::Whole(whole) = trial.stage {
            for (at, Changed { of, .. }) in whole.unconfirmed() {
                self.cards[at].leave_untimed(of);
            }
        }
    }

    /// Lets go of what the passes hold of the GPUs' memory; those under way go on later.
    pub fn give_way(&mut self) {
        if let Some(trial) = &mut self.trial {
            trial.sequence = None;
        }
    }

    /// What came of the passes since the last call.
    pub fn take_done(&mut self) -> Done {
        mem::take(&mut self.done)
    }

    /// Passes of the next count of tokens left.
    fn next_trial(&mut self) -> Option<Trial> {
        let (tokens, stage) = match self.left.pop() {
            Some(tokens) => (tokens, Stage::First),
            None => (self.long.pop()?, Stage::Alone { first: true }),
        };
        Some(Trial {
            tokens,
            passes: 0,
            sequence: None,
            stage,
        })
    }

    /// Runs the launches of a long `trial` on `model` by themselves, where there is room for them.
    fn alone(&mut self, model: &Model, trial: &mut Trial, first: bool) -> Result<Came, GpuError> {
        self.cards.iter().for_each(Gpu::begin_pass);
        let ran = model.read_zeros(TokenCount::of(trial.tokens));
        trial.passes += 1;
        let left = self.cards.iter().map(|gpu| gpu.end_pass(!first));
        let left = left.sum::<Result<usize, _>>()?;
        trial.stage = Stage::Alone { first: false };
        let came = came_alone(ran?, left, trial.passes);
        if came != Came::Ended {
            return Ok(came);
        }
        for gpu in self.cards {
            let found = gpu.end_trial();
            self.done.timed += found.timed;
            self.done.changed += found.changed.len();
            for Changed { of, saves } in found.changed {
                tracing::info!("{of:?} saves {saves:?} where its launches run by themselves");
            }
        }
        Ok(came)
    }

    /// Runs the next pass of `trial` on `model`, where there is room for it.
    fn pass(&mut self, model: &Model, trial: &mut Trial) -> Result<Came, GpuError> {
        if let Stage::Alone { first } = trial.stage {
            return self.alone(model, trial, first);
        }
        let tokens = trial.tokens;
        let context = model.context().0 as usize;
        let going_on = (trial.sequence.take()).filter(|(_, start)| start + tokens < context);
        let (mut sequence, mut start) = going_on.unwrap_or_else(|| (model.sequence(), 0));
        let step = tokens <= STEP_TOKENS;
        let whole = match &trial.stage {
            Stage::Whole(whole) if step => Some(whole),
            _ => None,
        };
        if start > 0
            && whole.is_some_and(Whole::reads_again)
            && let Some(back) = model.rewind(&mut sequence, Position::after(start - tokens))?
        {
            start = back.0 as usize;
        }
        let before = if step && start == 0 {
            BEFORE.min(context / 2)
        } else {
            0
        };
        let reads = Position::after(start)..Position::after(start + before + tokens);
        if model.lacks(&mut sequence, &reads)?.0 > 0 {
            tracing::debug!("no room to time passes of {tokens} tokens");
            return Ok(Came::NoRoom);
        }
        if before > 0 {
            let piece = self.before.piece(before);
            if piece > 0 {
                self.read_before(model, piece)?;
                return Ok(Came::GoesOn);
            }
            (sequence, start) = (self.before.restored(model)?, before);
        }
        let text = self.text(start, tokens);
        if whole.is_some_and(|whole| !whole.reads_again()) {
            model.mark(&mut sequence)?;
        }
        for (at, gpu) in self.cards.iter().enumerate() {
            gpu.synchronize()?;
            match &trial.stage {
                Stage::Whole(whole) => {
                    let of = whole.held_back().filter(|(card, _)| *card == at);
                    gpu.hold_back(of.map(|(_, changed)| changed.of).collect());
                }
                _ => gpu.begin_pass(),
            }
        }
        self.cards.iter().for_each(Gpu::time_own_work);
        let started = Instant::now();
        // TODO: draft after steps too, so that a drafter's launches of shapes of its own are timed.
        let ran = model.forward(&text, &mut sequence);
        for gpu in self.cards {
            gpu.hold_back(BTreeSet::new());
        }
        let worked: Vec<_> = self.cards.iter().map(Gpu::own_work).collect();
        let took = started.elapsed();
        ran?;
        let worked = worked.into_iter().collect::<Result<Vec<_>, _>>()?;
        trial.passes += 1;
        if step {
            trial.sequence = Some((sequence, start + tokens));
        }
        // The first pass of a step has its launches' memory and work to set up, which takes longer than it tells.
        let tells = !step || tokens == STEP_TOKENS && !matches!(trial.stage, Stage::First);
        if tells && took * 2 > LONGEST {
            let long = self.left.iter().copied().filter(|&left| left > tokens);
            self.long.extend(long);
            self.left.retain(|&left| left < tokens);
        }
        self.learn(trial, took, &worked)
    }

    /// Reads the next `piece` tokens of the text before timed steps on `model`.
    fn read_before(&mut self, model: &Model, piece: usize) -> Result<(), GpuError> {
        let started = Instant::now();
        let text = self.text(self.before.read, piece);
        let mut sequence = match self.before.saved.take() {
            Some(saved) => model.restore(saved)?,
            None => model.sequence(),
        };
        model.forward(&text, &mut sequence)?;
        self.before.saved = Some(model.saved(&mut sequence)?);
        let took = started.elapsed();
        self.before.learn(piece, took);
        tracing::debug!(
            "read {piece} tokens in {took:?} before timed steps, {} in all",
            self.before.read
        );
        Ok(())
    }

    /// The `tokens` tokens of the text from `start` on, which begins anew at its end.
    fn text(&self, start: usize, tokens: usize) -> Vec<TokenId> {
        let from = self.text.iter().copied().cycle();
        from.skip(start % self.text.len()).take(tokens).collect()
    }

    /// Takes what the pass of `trial` that `took` so long told, in which each GPU `worked` so long, and gives whether
    /// more follow.
    fn learn(
        &mut self,
        trial: &mut Trial,
        took: Duration,
        worked: &[Duration],
    ) -> Result<Came, GpuError> {
        if let Stage::Whole(whole) = &mut trial.stage {
            whole.learn(whole.on_its_gpus(worked));
            if whole.next().is_none() {
                self.judge(trial.tokens, whole);
            }
            return Ok(if whole.goes_on() {
                Came::GoesOn
            } else {
                Came::Ended
            });
        }
        let first = matches!(trial.stage, Stage::First);
        let left = self.cards.iter().map(|gpu| gpu.end_pass(!first));
        let left = left.sum::<Result<usize, _>>()?;
        if left > 0 && trial.passes < MOST {
            trial.stage = Stage::Race;
            return Ok(Came::GoesOn);
        }
        let mut changed = Vec::new();
        for (at, gpu) in self.cards.iter().enumerate() {
            let found = gpu.end_trial();
            self.done.timed += found.timed;
            let (tell, too_little): (Vec<_>, _) = (found.changed.into_iter())
                .partition(|changed| changed.saves * TELLS >= worked[at]);
            self.take_back(too_little.into_iter().map(|changed| (at, changed)));
            changed.extend(tell.into_iter().map(|changed| (at, changed)));
        }
        let came = if changed.is_empty() {
            Came::Ended
        } else {
            Came::GoesOn
        };
        trial.stage = Stage::Whole(Whole::new(changed, took));
        Ok(came)
    }

    /// Has the launches of the choices `of` go the ways they went before.
    fn take_back(&self, of: impl IntoIterator<Item = (usize, Changed)>) {
        for (at, Changed { of, saves }) in of {
            tracing::debug!("{of:?} would save {saves:?} in a pass, and goes as before");
            self.cards[at].take_back(of);
        }
    }

    /// Judges the choices whose passes of `tokens` tokens all ran as a `whole`: ways that made them no quicker are taken
    /// back.
    fn judge(&mut self, tokens: usize, whole: &mut Whole) {
        let ([begun, timed], won, turns) = whole.told();
        let ([begun, timed], saves) = ([begun.0, timed.0], whole.saves());
        let of = whole.now.of.len();
        let become_of = match whole.judge() {
            Judged::Stay(of) => {
                self.done.changed += of.len();
                "stay"
            }
            Judged::TakenBack(of) => {
                self.take_back(of);
                "are taken back"
            }
            Judged::Halved => "are timed in halves",
        };
        tracing::info!(
            "GPUs worked {begun:.3} ms in passes of {tokens} tokens, and {timed:.3} ms with {of} choices by their \
             launches' times, which save {saves:?} there; less in {won} of {turns} turns, so they {become_of}"
        );
    }
}

/// The passes between answers, and where what they find goes.
pub(super) struct Choices<'g> {
    /// None once one failed: launches then keep to the ways they know.
    passes: Option<Passes<'g>>,
    store: Option<Store>,
}

impl<'g> Choices<'g> {
    /// Has each of `cards` time the choices of a model of `context` tokens whose text `tokenizer` tells apart, and
    /// `store` hold what they find.
    pub(super) fn new(
        cards: &'g [Gpu],
        tokenizer: &'g Tokenizer,
        context: TokenCount,
        store: Option<Store>,
    ) -> Self {
        let known = store.as_ref().is_some_and(|store| store.has_timed(cards));
        Self {
            passes: Some(Passes::new(cards, tokenizer, context, known)),
            store,
        }
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Choices<'_> {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let Some(passes) = &mut self.passes else {
            return false;
        };
        match passes.step(desk.model) {
            Ok(true) => return true,
            Ok(false) => {}
            Err(err) => {
                tracing::warn!("cannot time the ways of the GPUs' launches between answers: {err}");
                self.passes = None;
                return false;
            }
        }
        let done = passes.take_done();
        if done.passes > 0 {
            tell(&done);
            if let Some(store) = &mut self.store {
                store.keep_all(passes.cards, &done);
            }
        }
        false
    }

    fn give_way(&mut self) {
        if let Some(passes) = &mut self.passes {
            passes.give_way();
        }
    }
}

/// Logs what passes came to.
fn tell(done: &Done) {
    let &Done {
        passes,
        took,
        timed,
        changed,
        roomless,
    } = done;
    let took = took.as_millis();
    tracing::info!(
        "timed {timed} choices of the GPUs' launches in {passes} passes, {took} ms, and changed {changed}"
    );
    if roomless > 0 {
        tracing::info!(
            "the GPUs had no room for the passes of {roomless} counts of tokens, which the next start times"
        );
    }
}
