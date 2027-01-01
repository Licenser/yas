//! The places experts lie in: the GPUs in their order, then memory, then the model's files. The hottest
//! lie in the first, and each moves on to the place before as it gets hotter, while what it pushes out
//! moves one back.

pub mod basis;
pub mod contents;
pub(super) mod disk;
#[cfg(test)]
mod fixture;
mod foretold;
mod gone_over;
mod lent;
mod long;
mod moves;
mod planned;
mod pool;
#[cfg(test)]
mod tests;
pub mod unused;
mod watched;

use crate::experts::added::{Added, Stepped};
use crate::experts::ahead::{Ahead, Handing, Hottest, Next};
use crate::experts::besides::{Besides, Elsewhere, LayerTime, Part, Ran, Turn};
use crate::experts::card::{Backed, Card, Copied, Place};
use crate::experts::costs::{
    Alike, AtOnce, Copying, Costs, HostLanes, Lanes, Loose, PerToken, Prices, Rate, Spare, Told,
    Worth,
};
use crate::experts::guessed::{Foreseen, Guess, Guessed, Guessing};
use crate::experts::heat::{self, Heat, Heats, ReadHeats, Steps, Weight};
use crate::experts::limits::{
    AT_ONCE, LENT_PIECE, MOST_ARRIVING, PREFETCH_TOKENS, READY, SPARE, STEP_TOKENS,
};
use crate::experts::matrices::Matrices;
use crate::experts::pictured::Pictured;
use crate::experts::placement::{
    Buffers, Room, Seat, beside_copies, locked_per_table_byte, longest_pass, making_way,
    seats_within, tell_less,
};
pub use crate::experts::places::contents::Contents;
use crate::experts::places::contents::{Lying, contents};
use crate::experts::places::disk::{Disk, Fetch, READERS, gives};
use crate::experts::places::foretold::{Map, Read, Scoring};
use crate::experts::places::lent::{Change, Lent, Memory};
use crate::experts::places::long::{LongPasses, UnderWay};
use crate::experts::places::moves::Returning;
pub use crate::experts::places::planned::shown::Planning;
use crate::experts::places::planned::{Planned as ByPlan, Vacant};
use crate::experts::places::watched::Watched;
use crate::experts::profile::Profile;
use crate::experts::routed::{Home, Routed};
use crate::experts::table::{Known, Picking};
use crate::experts::{
    Copies, Early, Expert, ExpertBonus, ExpertId, Finished, FirstTokens, Moe, Owner, Picked,
    PickedIn, Picks, PlaceId, Run, Spread, Steering, pass_beside,
};
use crate::gpu::{
    Buffer, Bytes, CopyMemory, Download, ForkPoint, Gpu, GpuError, Graph, Lane, Launched, Ordinal,
    Running, Slice, Slot, Tokens, ToldBy,
};
use crate::host;
use crate::matrix::Space;
use crate::model_files::ModelFiles;
use crate::pass::family::Runs;
use crate::probes::{self, Refusal};
#[cfg(feature = "glados-program")]
use crate::program;
use crate::rows::Lifted;
use crate::stats::{ExpertCount, Took};
use crate::threads::{Awake, crew};
use crate::tokens::TokenCount;
use crate::weights::Weights;
use crate::weights::plan::{CopyTime, Placed, Plan, Planned, ReadError};
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::ops::{Range, RangeInclusive};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use std::{iter, mem, ptr};
use yas_plan::drafting::StepCosts;
use yas_plan::units::StepTokens;

/// What the experts' places start from.
#[derive(Clone, Copy, Debug)]
pub struct Settings<'p> {
    /// The heat each expert starts with; as hot as one another without.
    pub profile: Option<&'p Profile>,
    /// The most bytes of memory that hold experts on the GPUs too, so that hotter ones may take
    /// their slots at once; unless set, as many as a few passes need at first, and then as save more
    /// time than reading others from disk takes.
    pub ram: Option<Bytes>,
    /// The bytes of memory that weights are to keep within, those experts among them: the coldest of
    /// the others stay on disk beyond it, as far as they may.
    pub most: Option<Bytes>,
    /// The most bytes of each GPU that experts take.
    pub card: Bytes,
    /// The bonus that steers a step's picks to the experts on the GPUs, until [`Places::steer`] sets another.
    pub bonus: Option<ExpertBonus>,
    /// The GPU that a drafter runs on beside its experts, where that was asked for.
    pub drafts: Option<Ordinal>,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self {
            profile: None,
            ram: Some(Bytes(0)),
            most: None,
            card: Bytes(usize::MAX),
            bonus: None,
            drafts: None,
        }
    }
}

/// What a network whose layers run on a GPU takes of it.
#[derive(Clone, Copy, Debug)]
pub struct Blocks<'a> {
    pub gpu: &'a Gpu,
    /// The most tokens a pass runs.
    pub pass: usize,
    /// The floats a token enters the layers with.
    pub dim: usize,
    /// The most floats a token looks up for a layer.
    pub looked_up: usize,
    /// What its passes and conversations take of the GPU's memory.
    pub room: Bytes,
    /// What short passes beside a short conversation leave unused of that.
    pub unused: Bytes,
    /// Whether its layers tell the likely experts of later ones, by [`Layers::foresee`].
    ///
    /// [`Layers::foresee`]: crate::pass::Layers::foresee
    pub foresees: bool,
}

/// What a network's passes leave unused of the memory they take of their GPU.
pub struct Lending<'f> {
    /// The tokens the running sequence has room for, unless it grows for the pass or the step after it.
    pub room: Option<usize>,
    /// The bytes of that memory that experts may hold beside a pass, those lent to them already among
    /// them.
    pub unused: &'f mut dyn FnMut(Beside) -> Result<Bytes, GpuError>,
}

/// What takes memory beside the experts' loan of it.
#[derive(Clone, Copy, Debug)]
pub struct Beside {
    /// The tokens of the pass.
    pub pass: usize,
    /// The bytes lent already.
    pub lent: Bytes,
}

/// Every network's routed experts and where each of them lies.
#[derive(Debug)]
pub struct Places<'a> {
    profile: Option<Profile>,
    ram: Option<Bytes>,
    most: Option<Bytes>,
    card: Bytes,
    steering: Arc<Steering>,
    drafts: Option<Ordinal>,
    state: Mutex<State<'a>>,
}

/// A layer and the file its experts lie in.
#[derive(Debug)]
struct Layer<'a> {
    routed: Arc<Routed<'a>>,
    files: &'a ModelFiles,
    /// How many of its experts each token picks.
    used: usize,
    /// Whether memory holds each expert.
    backed: Vec<Backed>,
    runs: Runs,
}

impl Layer<'_> {
    /// How many of its experts a token of a read picks: none where reads run none of them.
    fn read_picks(&self) -> ExpertCount {
        if self.runs.reads == TokenCount(0) {
            ExpertCount(0)
        } else {
            ExpertCount(self.used)
        }
    }

    /// The bytes expert `id` takes of a place in memory.
    fn needs(&self, id: ExpertId) -> Bytes {
        Bytes(self.routed.sizes(id).each().map(|size| size.0).sum())
    }

    /// The bytes of its largest expert, and those of each where they are not all of one size.
    fn sizes(&self) -> (Bytes, Vec<Bytes>) {
        let ids = (0..self.routed.count()).map(ExpertId);
        let mut each: Vec<Bytes> = ids.map(|id| self.needs(id)).collect();
        let most = each.iter().copied().max().unwrap_or_default();
        if each.iter().all(|&size| size == most) {
            each.clear();
        }
        (most, each)
    }
}

/// Two memories of a GPU that experts are copied into ahead of their layers, a layer in turn.
#[derive(Debug)]
struct Turns {
    memories: [CopyMemory; 2],
    /// What tells of the copies ahead of the next layer, once one told.
    spare: Option<Spare>,
}

impl Turns {
    /// Two of `bytes` each on `gpu`.
    fn new(gpu: &Gpu, bytes: Bytes) -> Result<Self, GpuError> {
        let memory = || CopyMemory::new(gpu, bytes.0);
        Ok(Self {
            memories: [memory()?, memory()?],
            spare: None,
        })
    }
}

/// Memory of a GPU that prompts copy experts into.
#[derive(Debug)]
struct Streaming {
    /// For those that a long pass copies ahead of its layers.
    long: Turns,
    /// For those that a shorter one does, and in a long pass for those that a layer's routes pick.
    short: Turns,
}

impl Streaming {
    /// The memory from which on a pass of `tokens` tokens takes its memories, in the order copies fill them; none
    /// for a step.
    const fn taken_from(tokens: usize) -> Option<usize> {
        match tokens {
            ..=STEP_TOKENS => None,
            PREFETCH_TOKENS.. => Some(0),
            _ => Some(2),
        }
    }

    /// Where a pass of `tokens` tokens copies experts ahead, and a long one those that a layer's routes pick.
    fn of(&mut self, tokens: usize) -> (&mut Turns, Option<&mut [CopyMemory; 2]>) {
        if tokens >= PREFETCH_TOKENS {
            (&mut self.long, Some(&mut self.short.memories))
        } else {
            (&mut self.short, None)
        }
    }

    /// The bytes of experts that a layer may have copied in a long pass.
    fn each_layer(&self) -> Bytes {
        let [first, second] = self.short.memories.each_ref().map(CopyMemory::size);
        Bytes(self.long.memories[0].size().0 + first.0 + second.0)
    }

    /// Its memories, in the order copies fill them.
    fn memories(&self) -> [&CopyMemory; 4] {
        let ([first, second], [third, last]) = (&self.long.memories, &self.short.memories);
        [first, second, third, last]
    }
}

/// Memory of a card that holds copies of the hottest experts beside those in its slots between long passes:
/// that of long passes, on the card that runs the layers, and what passes leave unused.
#[derive(Debug)]
struct Loan {
    card: usize,
    long: Option<Streaming>,
    /// On another card than the one that runs the layers, for the experts it gets for a prompt's layer alone.
    beside: Option<CopyMemory>,
    /// Those that go back one by one.
    pieces: Vec<CopyMemory>,
    /// What these memories hold.
    lent: Lent,
}

impl Loan {
    /// The memory among `loans` that prompts copy experts into on card `c`, if any, and on each other card by its
    /// place.
    fn of_prompts(
        loans: &mut [Self],
        c: usize,
    ) -> (Option<&mut Streaming>, Vec<(usize, &mut CopyMemory)>) {
        let (mut here, mut beside) = (None, Vec::new());
        for loan in loans {
            if loan.card == c {
                here = loan.long.as_mut();
            } else if let Some(memory) = &mut loan.beside {
                beside.push((loan.card, memory));
            }
        }
        (here, beside)
    }

    /// The memories of prompts, in the order copies fill them.
    fn long(&self) -> Vec<&CopyMemory> {
        let long = self.long.iter().flat_map(Streaming::memories);
        long.chain(&self.beside).collect()
    }

    fn memory(&self, memory: Memory) -> &CopyMemory {
        match memory {
            Memory::Piece(at) => &self.pieces[at],
            Memory::Long(at) => self.long()[at],
        }
    }

    fn memory_mut(&mut self, memory: Memory) -> &mut CopyMemory {
        match memory {
            Memory::Piece(at) => &mut self.pieces[at],
            Memory::Long(at) => {
                let long = self.long.iter_mut().flat_map(|Streaming { long, short }| {
                    long.memories.iter_mut().chain(&mut short.memories)
                });
                let mut memories = long.chain(&mut self.beside);
                memories.nth(at).expect("one of its memories")
            }
        }
    }
}

/// Learns what the copies timed on the links of `cards` took, that of `here` and those of the `copies` now on their
/// way, which are timed next.
fn learn_links(
    cards: &mut [Card],
    here: usize,
    copies: Vec<(usize, Copying)>,
) -> Result<(), GpuError> {
    cards[here].link.learn(None)?;
    for (c, copies) in copies {
        cards[c].link.learn(Some(copies))?;
    }
    Ok(())
}

/// Adds `bytes` of memory on `gpu` to `pieces`, for experts; gives how many it holds, or none where the GPU
/// lacks them.
fn lend(gpu: &Gpu, pieces: &mut Vec<CopyMemory>, bytes: Bytes) -> Option<Bytes> {
    match CopyMemory::lent(gpu, bytes) {
        Ok(memory) => {
            let size = memory.size();
            pieces.push(memory);
            Some(size)
        }
        Err(err) => {
            tracing::warn!("cannot lend the experts memory: {err}");
            None
        }
    }
}

/// A copy on a GPU to go back to memory, to the place there of another expert, whose copy stays.
#[derive(Debug)]
struct Trade {
    card: usize,
    back: Owner,
    from: Owner,
    /// The place `from` gave up.
    home: Home,
}

/// The experts that may give their places in memory to others, by the bytes of those: the hottest
/// comes first, of equally hot ones the one on the later card.
type Givers = BTreeMap<Bytes, BinaryHeap<(Heat, usize, Owner)>>;

/// The experts that memory alone holds, by the bytes of their places there, the coldest first.
type Coldest = BTreeMap<Bytes, BinaryHeap<Reverse<(Heat, Owner)>>>;

/// An expert hotter than one in a slot on `card`, a card before its own, while memory lacks one of
/// the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Blocked {
    card: usize,
    expert: Owner,
}

#[derive(Debug)]
struct State<'a> {
    cards: Vec<Card<'a>>,
    /// Dropped before the layers, whose places in memory they write, as they wait for their copies.
    returning: Vec<Returning>,
    /// The plan that steps go by, if they do; dropped before the layers for its copies.
    planned: Option<Box<ByPlan<'a>>>,
    /// The experts' files, where memory lacks some that no card holds.
    disk: Option<Disk<'a>>,
    /// The layers by their rows in a profile, none where a run of a layer before it is one more.
    layers: Vec<Option<Layer<'a>>>,
    /// The rows of those runs, each with the row of its layer.
    again: BTreeMap<usize, usize>,
    heats: Heats,
    /// How hot the experts are in steps of a few tokens, which a planner plans by.
    step_heats: Steps,
    /// How hot the experts are in reads, the passes that are no steps.
    read_heats: ReadHeats,
    /// The read under way: passes that are no steps since the last step.
    read: Option<Read>,
    /// The read that ended last, scored a slice at a time between answers.
    scoring: Option<Scoring>,
    /// The most tokens of a pass that is a step: a step's token and its drafts.
    most_step: StepTokens,
    /// What the host takes for the experts it runs in passes of many tokens.
    host: Prices,
    /// What it takes for those it runs in steps.
    steps: Prices,
    /// What steps take besides their experts.
    besides: Besides,
    /// What long passes take besides their experts.
    long: LongPasses,
    /// What steps are expected to take by their tokens, as the planner last told.
    foreseen: Option<StepCosts>,
    /// What a step takes from its logits to the next step's start, in seconds: sampling, and drafts where made.
    sampling: Rate,
    after_head: AfterHead,
    /// What copies beside steps and experts run by the host add to them.
    added: Added,
    /// The step of a plan under way, until its logits.
    stepping: Option<Stepping>,
    /// The bytes that plans had copied to cards and back since the last step's logits.
    copied: Bytes,
    /// What it is worth that memory holds experts on the cards too, and the most bytes of them.
    worth: Worth,
    ram: Option<Bytes>,
    /// What reads of experts from disk take by themselves, by how many come at once.
    reads: AtOnce,
    /// When the places were made, before a load timed anything.
    made: Instant,
    /// What cards lend experts between long passes, a card at most once.
    loans: Vec<Loan>,
    /// Where a step's layers find likely experts copied ahead of them, where some lie off the card that runs the layers.
    guessing: Option<Guessing>,
    /// The trades of the running pass to come, the last first, out of how many.
    trades: (Vec<Trade>, usize),
    /// The experts the running pass picked that the first GPU lacks.
    wanted: Vec<Owner>,
    /// Whether slots may hold copies of experts that run on a card before too.
    vacated: bool,
    /// The hottest that the last passes found blocked, for the trades by picks.
    blocked: Vec<Blocked>,
    /// The hottest of them for each card, which the running pass tries again at its end.
    retries: Vec<Blocked>,
    /// What moves experts in the steps to come.
    moves: Moves,
    /// Whether no plan can be made of these places.
    unplanned: bool,
    /// The places that a plan has free.
    vacant: Vacant,
    /// What the passes come to while a page watches GLADOS's work.
    watched: Watched,
}

/// Where the time after a step's head has come to.
#[derive(Clone, Copy, Debug, Default)]
enum AfterHead {
    /// A pass through once-run layers is under way, or the logits after it are of no step.
    #[default]
    Passing,
    /// A step's last pass ended, and its logits are on their way.
    Stepped,
    /// The step's logits went to the sampler at this instant.
    Since(Instant),
}

/// A step of a plan under way.
#[derive(Debug)]
struct Stepping {
    began: Instant,
    tokens: TokenCount,
    /// How many layers had waited for the disk by then.
    waited: usize,
    /// The bytes that the host went over so far, or had to without the copies guessed.
    on_host: Bytes,
    /// Whether its layers guess the next ones' experts.
    guesses: bool,
}

/// What moves experts between places in steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Moves {
    /// What each picks, as before the first answer.
    #[default]
    Picks,
    /// Plans alone, as in an answer.
    Plans,
    /// Nothing, as a trial only times its steps: their picks count for none.
    Nothing,
    /// Nothing, and what the parts of a pass take is not learned either, as launches go other ways than in answers.
    Unnoticed,
}

impl Moves {
    /// Whether experts stay where they are.
    const fn nothing(self) -> bool {
        matches!(self, Self::Nothing | Self::Unnoticed)
    }

    /// What a pass of `tokens` tokens does before it runs.
    const fn before(self, tokens: usize) -> Before {
        Before {
            takes_from: Streaming::taken_from(tokens),
            counts: !self.nothing(),
        }
    }
}

/// What a pass does before it runs.
#[derive(Clone, Copy, Debug)]
struct Before {
    /// The memory of long passes from which on lent copies leave them, if any, as the pass copies experts there itself.
    takes_from: Option<usize>,
    /// Whether the loan follows its conversation, and the heats its picks.
    counts: bool,
}

/// The places [`Places::place`] chose for experts, each expert's matrices still to be read there.
pub struct Placing<'a> {
    seated: Vec<Seated>,
    /// The plans of the files of networks that joined before, with their experts.
    before: Vec<(Plan<'a>, Vec<Seated>)>,
}

/// An expert's matrices planned on a GPU, in memory, or both.
struct Seated {
    expert: Owner,
    card: Option<(usize, Slot, Matrices<Planned>)>,
    memory: Option<Matrices<Planned>>,
}

impl<'a> Places<'a> {
    /// The places `cards`, the one that runs the layers first, and memory, without experts yet.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot load the kernels that run experts.
    pub fn new(
        cards: impl IntoIterator<Item = &'a Gpu>,
        settings: Settings,
    ) -> Result<Arc<Self>, GpuError> {
        let cards = cards.into_iter().map(Card::new);
        Ok(Arc::new(Self {
            profile: settings.profile.cloned(),
            ram: settings.ram,
            most: settings.most,
            card: settings.card,
            steering: Arc::new(Steering::by(settings.bonus)),
            drafts: settings.drafts,
            state: Mutex::new(State {
                cards: cards.collect::<Result<_, _>>()?,
                layers: Vec::new(),
                again: BTreeMap::new(),
                heats: Heats::default(),
                step_heats: Steps::default(),
                read_heats: ReadHeats::default(),
                read: None,
                scoring: None,
                most_step: StepTokens::ONE,
                host: Prices::default(),
                steps: Prices::default(),
                besides: Besides::default(),
                long: LongPasses::default(),
                sampling: Rate::default(),
                added: Added::default(),
                stepping: None,
                copied: Bytes(0),
                foreseen: None,
                after_head: AfterHead::default(),
                worth: Worth::default(),
                ram: settings.ram,
                reads: AtOnce::default(),
                made: Instant::now(),
                loans: Vec::new(),
                guessing: None,
                trades: (Vec::new(), 0),
                returning: Vec::new(),
                planned: None,
                disk: None,
                wanted: Vec::new(),
                vacated: false,
                blocked: Vec::new(),
                retries: Vec::new(),
                moves: Moves::default(),
                unplanned: false,
                vacant: Vacant::default(),
                watched: Watched::default(),
            }),
        }))
    }

    /// Scores a slice of the read that ended last, for between answers; gives whether there was one.
    pub fn score_slice(&self) -> bool {
        self.state().score_slice()
    }

    /// Ends the read under way with its answer, so that the next prompt's read is scored apart.
    pub fn end_read(&self) {
        let mut state = self.state();
        state.watched.answered();
        state.end_read();
    }

    /// Readies the places the cards hold for good for a read, between answers: the memory lent to experts goes back,
    /// and the hottest experts by the read heats move there a slice at a time; the next pass ends it. Gives whether
    /// it began.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot give memory back or copy an expert.
    pub fn ready(&self) -> Result<bool, GpuError> {
        self.state().ready()
    }

    /// Goes on readying the places for a read; gives whether moves are left.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot copy an expert.
    pub fn ready_slice(&self) -> Result<bool, GpuError> {
        self.state().ready_slice()
    }

    /// Steers the picks of steps by `bonus` from the next pass on.
    pub fn steer(&self, bonus: Option<ExpertBonus>) {
        self.steering.set(bonus);
    }

    fn state(&self) -> MutexGuard<'_, State<'a>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes in `moe`, whose experts are still in `files`, as the layer of row `row` of a profile, which runs as its
    /// family tells by `runs`.
    ///
    /// # Panics
    ///
    /// When a token goes to more experts than fit in `u32`.
    pub fn join(&self, files: &'a ModelFiles, row: usize, moe: &mut Moe<'a>, runs: Runs) {
        moe.run = Run { row, owner: row };
        moe.steering = Arc::clone(&self.steering);
        let experts = moe.routed.count();
        let used = u32::try_from(moe.router.used()).expect("picks fit in u32");
        let heat = |id| match &self.profile {
            Some(profile) => Heat::steady(profile.share(row, ExpertId(id)) * f64::from(used)),
            None => Heat::NONE,
        };
        let mut state = self.state();
        state.heats.join(row, (0..experts).map(heat).collect());
        let halved_over = heat::halved_over(experts, moe.router.used());
        (state.step_heats).join(
            row,
            (0..experts).map(heat).collect(),
            runs.steps,
            halved_over,
        );
        let prior = |id| {
            (self.profile.as_ref()).map_or(0.0, |profile| {
                profile.share(row, ExpertId(id)) * f64::from(used)
            })
        };
        state
            .read_heats
            .join(row, (0..experts).map(prior).collect());
        for card in &mut state.cards {
            card.join(row, experts);
        }
        if state.layers.len() <= row {
            state.layers.resize_with(row + 1, || None);
        }
        state.layers[row] = Some(Layer {
            routed: Arc::clone(&moe.routed),
            files,
            used: moe.router.used(),
            backed: vec![Backed::No; experts],
            runs,
        });
    }

    /// The layer of `moe`, which joined, as each pass runs it once more: as the run of row `row`, on as many of a
    /// prompt's tokens.
    ///
    /// # Panics
    ///
    /// Unless `row` comes after the layer's own and is free.
    #[must_use]
    pub fn again(&self, row: usize, moe: &Moe<'a>) -> Moe<'a> {
        let owner = moe.run.owner;
        let mut state = self.state();
        assert!(
            owner < row && state.layers[owner].is_some(),
            "a layer that joined, before the run"
        );
        if state.layers.len() <= row {
            state.layers.resize_with(row + 1, || None);
        }
        let taken = state.layers[row].is_some() || state.again.insert(row, owner).is_some();
        assert!(!taken, "a row of its own");
        state.heats.join(row, Vec::new());
        state.step_heats.repeat(row);
        state.read_heats.join(row, Vec::new());
        for card in &mut state.cards {
            card.join(row, 0);
        }
        moe.again(row)
    }

    /// The most tokens of a pass on `gpu`, among `passes`, whose `room` there leaves every expert that
    /// joined a place on the GPUs or in memory, which holds `in_memory` bytes of other weights.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot tell its memory.
    ///
    /// # Panics
    ///
    /// When `gpu` is none of the places.
    pub fn longest_pass(
        &self,
        gpu: &Gpu,
        passes: RangeInclusive<usize>,
        room: impl Fn(usize) -> Bytes,
        in_memory: Bytes,
    ) -> Result<usize, GpuError> {
        let state = self.state();
        let runs = state.card_of(gpu);
        let frees = (state.cards.iter())
            .map(|card| card.gpu.free())
            .collect::<Result<Vec<_>, GpuError>>()?;
        let spans = state
            .experts()
            .map(|(row, id)| Slot::span(state.layer(row).routed.sizes(id).each()).0);
        let (experts, largest) =
            spans.fold((0, 0), |(all, most), span| (all + span, most.max(span)));
        // The page tables of the memory locked, and what is left over where the next expert is larger.
        let beside = (experts + in_memory.0).div_ceil(locked_per_table_byte()) + largest;
        let cards = |tokens| {
            let held = frees.iter().enumerate().map(|(c, free)| {
                let spare = if c == runs { room(tokens) } else { SPARE };
                free.0.saturating_sub(spare.0 + beside).min(self.card.0)
            });
            Bytes(held.fold(0, usize::saturating_add))
        };
        let left = |of: Bytes| Bytes(of.0.saturating_sub(in_memory.0));
        let memory = (host::lockable().map(left), self.most.map(left));
        Ok(longest_pass(passes, Bytes(experts), cards, memory))
    }

    /// Places every expert that joined, the hottest in the first place: plans those of `files` in
    /// `plan`, beside what it plans already, and takes the GPU memory of all of them. `blocks` is
    /// what the network whose layers run on a GPU takes of it; the memory that its longest pass
    /// exchanges values in is locked first, so that the experts' comes out of what is left.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot tell or give its memory, or lock the host's.
    ///
    /// # Panics
    ///
    /// When `blocks` run on a GPU that is none of the places.
    pub fn place(
        &self,
        files: &'a ModelFiles,
        plan: &mut Plan<'a>,
        blocks: Option<Blocks<'a>>,
    ) -> Result<Placing<'a>, GpuError> {
        if let Some(blocks) = blocks {
            let [embedded, looked_up] = [blocks.dim, blocks.looked_up].map(|v| blocks.pass * v);
            blocks.gpu.lock_uploads(embedded, looked_up)?;
        }
        let mut state = self.state();
        let order = state.heats.hottest();
        let runs = blocks.map(|blocks| (state.card_of(blocks.gpu), blocks));
        let mut frees = (state.cards.iter())
            .map(|card| card.gpu.free())
            .collect::<Result<Vec<_>, GpuError>>()?;
        // What the cards have for experts, beside the memory that prompts copy them into.
        let rooms = |frees: &[Bytes], copied: Buffers| -> Vec<Room> {
            let room = |(c, free): (usize, &Bytes)| {
                let beside = copied.beside(Bytes(free.0.saturating_sub(SPARE.0))).0;
                let copied = copied.size().0;
                let (spare, lent) = match runs {
                    Some((runs, blocks)) if runs == c => {
                        (blocks.room.0 + copied, blocks.unused.0 + copied)
                    }
                    _ if self.drafts_on(state.cards[c].gpu) => (SPARE.0, 0),
                    _ => (SPARE.0 + beside, state.lends_of(c, SPARE).0 + beside),
                };
                Room {
                    bytes: Bytes(free.0.saturating_sub(spare).min(self.card.0)),
                    lent: Bytes(lent),
                }
            };
            frees.iter().enumerate().map(room).collect()
        };
        let sizes = |(row, id): Owner| state.layer(row).routed.sizes(id);
        let seat = |frees: &[Bytes], copied: Buffers| {
            let free = host::lockable();
            let left = |of: Bytes| Bytes(of.0.saturating_sub(plan.in_memory().0));
            let (free, most) = (free.map(left), self.most.map(left));
            let rooms = rooms(frees, copied);
            let bytes = order
                .iter()
                .map(|&expert| Bytes(sizes(expert).each().map(|b| b.0).sum()));
            let ram = making_way(bytes, &rooms, (free, most), self.ram);
            seats_within(&order, sizes, &rooms, plan.in_memory(), ram, self.most)
        };
        let (mut seated, mut ram) = seat(&frees, Buffers::default());
        let apart = |&(row, id): &Owner| (row, state.layer(row).routed.apart(id));
        // Steps copy likely experts over that no GPU holds, into memory of their own on every card.
        let foresees = runs.is_some_and(|(_, blocks)| blocks.foresees);
        let likely = (foresees && seated.iter().any(|seat| seat.card.is_none()))
            .then(|| order.iter().map(|expert| apart(expert).1).max())
            .flatten();
        if let Some(largest) = likely {
            for free in &mut frees {
                free.0 = free.0.saturating_sub(Guessing::size(largest).0);
            }
        }
        // Long passes copy them too, into memory of their own.
        let mut buffers = Buffers::default();
        if let Some((runs, blocks)) = runs {
            state.lock_between(&seated, runs, blocks)?;
            let copies = blocks.pass >= PREFETCH_TOKENS;
            if copies && seated.iter().any(|seat| seat.card.is_none()) {
                let off = |(seated, _): &(Vec<Seat>, Bytes)| {
                    let off = (order.iter().zip(seated)).filter(|(_, seat)| seat.card.is_none());
                    Buffers::of(off.map(|(expert, _)| apart(expert)))
                };
                let whole = Buffers::of(order.iter().map(apart));
                let seat = |copied| seat(&frees, copied);
                ((seated, ram), buffers) = beside_copies(whole, seat, off);
            } else {
                (seated, ram) = seat(&frees, Buffers::default());
            }
        }
        tell_less(&seated, ram, self.ram);
        let here = |seat: &Seat| runs.is_some_and(|(runs, _)| seat.card == Some(runs));
        if let Some((card, Blocks { gpu, .. })) = runs.filter(|_| !seated.iter().all(here)) {
            let loans = self.loans(&state.cards, (card, gpu), buffers, &frees)?;
            state.loans.extend(loans);
            let guessing =
                |largest| Guessing::new(state.cards.iter().map(|card| card.gpu), largest);
            state.guessing = likely.map(guessing);
        }
        let mut placing = state.plan(&order, &seated, files, plan)?;
        for (plan, _) in &mut placing.before {
            plan.expect();
        }
        if let Some(most) = self.most {
            let before = placing.before.iter().map(|(plan, _)| plan.in_memory().0);
            let over = (before.sum::<usize>() + plan.in_memory().0).saturating_sub(most.0);
            if over > 0 {
                let over = over.div_ceil(1 << 20);
                tracing::warn!("the weights leave {over} MiB less memory free than they should");
            }
        }
        Ok(placing)
    }

    /// The memories of `cards` that lend them, each with as much `free` for experts, where the layers run on `card`:
    /// there those of `buffers` that prompts copy experts into, and one on each other.
    fn loans(
        &self,
        cards: &[Card<'a>],
        (card, gpu): (usize, &Gpu),
        buffers: Buffers,
        free: &[Bytes],
    ) -> Result<Vec<Loan>, GpuError> {
        let long = Streaming {
            long: Turns::new(gpu, buffers.ahead)?,
            short: Turns::new(gpu, buffers.routed)?,
        };
        let sizes = long.memories().map(CopyMemory::size);
        let here = Loan {
            card,
            long: Some(long),
            beside: None,
            pieces: Vec::new(),
            lent: Lent::new(sizes.to_vec(), AT_ONCE),
        };
        let others = (cards.iter().zip(free).enumerate())
            .filter(|&(c, (of, _))| c != card && !self.drafts_on(of.gpu));
        let others = others.map(|(card, (of, free))| {
            let free = Bytes(free.0.saturating_sub(SPARE.0));
            let beside = CopyMemory::new(of.gpu, buffers.beside(free).0)?;
            let sizes = vec![beside.size()];
            Ok(Loan {
                card,
                long: None,
                beside: Some(beside),
                pieces: Vec::new(),
                lent: Lent::new(sizes, AT_ONCE),
            })
        });
        iter::once(Ok(here)).chain(others).collect()
    }

    /// Whether a drafter runs on `gpu` beside its experts.
    // TODO: lend there too, once the memory of a drafter's passes is counted.
    fn drafts_on(&self, gpu: &Gpu) -> bool {
        self.drafts == Some(gpu.ordinal())
    }

    /// Gives every expert of `placing` its place: those of the network that joined last from
    /// `placed`, the others read here.
    ///
    /// # Errors
    ///
    /// As [`Plan::read`], and [`ReadError::File`] when the files of experts left there do not open.
    pub fn settle(&self, placing: Placing<'a>, placed: &mut Placed<'a>) -> Result<(), ReadError> {
        let mut state = self.state();
        state.loaded(placed.copies());
        let mut homes = state.seat(placing.seated, placed);
        for (plan, seated) in placing.before {
            let mut placed = plan.read()?;
            state.loaded(placed.copies());
            homes.extend(state.seat(seated, &mut placed));
        }
        state.house(homes);
        let held = state.cards.iter().map(|card| {
            let experts = state.experts().filter(|&expert| card.holds(expert));
            format!("{} on GPU {}", experts.count(), card.gpu.ordinal())
        });
        let mut held: Vec<String> = held.collect();
        let (memory, disk): (Vec<Owner>, Vec<Owner>) = (state.experts())
            .filter(|&expert| state.card_with(expert).is_none())
            .partition(|&expert| state.backed(expert) == Backed::Yes);
        if !disk.is_empty() {
            state.disk = Some(state.files()?);
        }
        if !held.is_empty() || !disk.is_empty() {
            held.push(format!("{} in memory", memory.len()));
            held.extend((!disk.is_empty()).then(|| format!("{} on disk", disk.len())));
            tracing::info!("experts: {}", held.join(", "));
        }
        Ok(())
    }

    /// Starts a pass of `tokens` tokens through the layers of `rows` on `gpu`, or else on the first
    /// card, where there is one: takes back memory that the pass or its conversation needs, and puts
    /// the experts that arrived since in use. The pass holds every place until it ends.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `gpu` is none of the places.
    pub fn pass<'p>(
        &'p self,
        gpu: Option<&Gpu>,
        rows: Range<usize>,
        tokens: usize,
        lending: Option<Lending>,
    ) -> Result<Held<'p, 'a>, GpuError> {
        let began = Instant::now();
        let mut state = self.state();
        state.stop_readying();
        state.watched.begin();
        let step = state.is_step(tokens);
        let here = gpu.map_or(0, |gpu| state.card_of(gpu));
        // What CUDA takes for yas beside the buffers grows between passes.
        (state.cards.iter()).try_for_each(|card| card.gpu.stay_within(Bytes(0)))?;
        state.besides.learn()?;
        state.long.learn()?;
        let looped_alone = state.looped_alone(&rows);
        if !looped_alone {
            state.passes_once_run(step);
        }
        #[cfg(feature = "glados-program")]
        program::passes(gpu, tokens, step && !looped_alone);
        let way = if state.beside_plan(&rows) {
            Way::Beside
        } else if state.moves_by_plan(tokens) {
            Way::Plan
        } else {
            Way::Picks
        };
        let by_plan = way != Way::Picks;
        if way == Way::Plan && state.goes_on(&rows) {
            state.by_plan(ByPlan::begin)?;
        } else if way != Way::Beside {
            state.end_plan()?;
        }
        if way != Way::Beside {
            state.stepping = (way == Way::Plan && !looped_alone).then(|| Stepping {
                began,
                tokens: TokenCount::of(tokens),
                waited: state.waited(),
                on_host: Bytes(0),
                guesses: state.guessing.is_some() && state.added.guesses(),
            });
        }
        let learns = state.moves != Moves::Unnoticed;
        let mut turn = (gpu.filter(|_| step && !looped_alone && learns))
            .and_then(|gpu| Some((gpu, state.besides.turn(TokenCount::of(tokens), &rows)?)));
        if let Some((gpu, turn)) = &mut turn
            && turn.times(Part::Begin)
        {
            turn.begin(Part::Begin, gpu.reached()?, state.waited());
        }
        state.arrive()?;
        let before = state.moves.before(tokens);
        if let Some(from) = before.takes_from {
            state.clear(from);
        }
        if before.counts {
            state.score_read(step);
            state.make_room(tokens, lending)?;
            let layers = state.joined(rows.clone()).len();
            state.long.pass(tokens);
            state.heats.pass(tokens, layers);
            if step {
                state.step_heats.pass(tokens, rows.clone());
            } else {
                if !looped_alone {
                    state.keep_hot(rows.clone(), TokenCount::of(tokens));
                }
                if let Some(read) = &mut state.read {
                    read.pass(tokens, layers);
                }
            }
        }
        let settled = state.settled(here);
        if by_plan && !settled && state.planned.is_none() && state.go_by_plan(&rows)? {
            // The start of a plan is no step's part.
            turn = None;
            state.stepping = None;
            state.by_plan(ByPlan::begin)?;
        }
        // A step's layers ask the crew for their host experts in quick succession.
        let mut layers = state.joined(rows.clone()).into_iter();
        let awake = step && !settled && layers.any(|row| !state.on_cards(row));
        let trades = step && !settled && !by_plan && !state.moves.nothing();
        Ok(Held {
            here,
            state,
            rows,
            tokens,
            pictured: Pictured::NONE,
            settled,
            way,
            trades,
            ahead: Vec::new(),
            guesses: Vec::new(),
            guessed: None,
            early: None,
            sent: Cell::default(),
            next: None,
            begun: None,
            picked: None,
            later: Vec::new(),
            turn: turn.map(|(_, turn)| turn),
            long: None,
            running: None,
            _awake: awake.then(|| crew().awake()),
        })
    }

    /// Tells that an answer comes next, whose steps move experts by plans alone.
    pub fn answers(&self) {
        let mut state = self.state();
        state.moves = Moves::Plans;
        state.watched.answers();
        #[cfg(feature = "glados-program")]
        program::answers();
    }

    /// What steps are expected to take by their tokens with the experts where they lie, once a planner told.
    #[must_use]
    pub fn foreseen(&self) -> Option<StepCosts> {
        self.state().foreseen.clone()
    }

    /// Runs `trial`, whose passes time their every part; they move no experts, and no expert counts as
    /// picked by them or before.
    pub fn on_trial<T>(&self, trial: impl FnOnce() -> T) -> T {
        self.try_out(Moves::Nothing);
        let tried = trial();
        self.try_out(Moves::default());
        tried
    }

    /// Runs `passes` for the times of their launches alone: they move no experts, their picks count for none, and what
    /// their parts take teaches nothing.
    pub fn unnoticed<T>(&self, passes: impl FnOnce() -> T) -> T {
        let (moves, picks) = {
            let mut state = self.state();
            let picks = state
                .layers
                .iter()
                .flatten()
                .map(|layer| layer.routed.counts());
            let picks: Vec<_> = picks.collect();
            (mem::replace(&mut state.moves, Moves::Unnoticed), picks)
        };
        let ran = passes();
        let mut state = self.state();
        state.moves = moves;
        for (layer, picks) in state.layers.iter().flatten().zip(picks) {
            layer.routed.count_as(&picks);
        }
        ran
    }

    /// Begins a trial or ends it, with `moves` for the steps to come.
    fn try_out(&self, moves: Moves) {
        let mut state = self.state();
        state.moves = moves;
        state.besides.time_every(moves == Moves::Nothing);
        for layer in state.layers.iter().flatten() {
            layer.routed.forget_picks();
        }
    }

    /// Whether the steps so far have timed all that they can: their parts, what follows their heads, and the
    /// runs of experts by the host and by each card.
    #[must_use]
    pub fn steps_are_timed(&self) -> bool {
        let state = self.state();
        state.besides.all_timed()
            && state.sampling.typical().is_some()
            && state.steps.any()
            && state.cards.iter().all(Card::times_steps)
    }

    /// What followed the logits of steps of late until the next step began.
    #[must_use]
    pub fn sampling(&self) -> Option<Took> {
        self.state().sampling.took()
    }

    /// Whether there are experts that no card runs, whose picks a bonus can steer to others.
    #[must_use]
    pub fn steerable(&self) -> bool {
        let state = self.state();
        let mut rows = state.layers.iter().enumerate();
        rows.any(|(row, layer)| layer.is_some() && !state.on_cards(row))
    }

    /// Whether the first card runs every expert there is, or none is there, so that no expert ever moves.
    #[must_use]
    pub fn are_settled(&self) -> bool {
        self.state().settled(0)
    }

    /// Has passes of up to `most` tokens count as steps: a step's token and the drafts its sequence takes back
    /// inside, or one where no drafts are made.
    pub fn steps_of_up_to(&self, most: StepTokens) {
        let mut state = self.state();
        state.most_step = most;
        for card in &mut state.cards {
            card.steps_of_up_to(most);
        }
    }

    /// The most tokens of a pass that is a step.
    #[must_use]
    pub fn most_of_a_step(&self) -> StepTokens {
        self.state().most_step
    }

    /// Counts `tokens` that the answer under way went on from, which took `time` from the ones before.
    pub fn wrote(&self, tokens: TokenCount, time: Duration) {
        self.state().watched.wrote(tokens, time);
    }

    /// Notes when the sampler got the logits of the last pass, none at an answer's start: from the first after a
    /// step to the next step's start is what follows the step's head.
    pub fn logits_given(&self, at: Option<Instant>) {
        let mut state = self.state();
        state.stepped(at);
        state.after_head = match (state.after_head, at) {
            (AfterHead::Stepped, Some(at)) => AfterHead::Since(at),
            (after, Some(_)) => after,
            (_, None) => AfterHead::Passing,
        };
    }

    /// Has experts give at least `bytes` of the memory lent to them back, or all of it where that is
    /// less, the coldest first; gives whether anything was lent.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take it back.
    pub fn give_back(&self, bytes: Bytes) -> Result<bool, GpuError> {
        self.state().give_back(bytes)
    }

    /// The memory of the card that runs the layers that is lent to experts, which [`Places::give_back`] takes back.
    #[must_use]
    pub fn loan(&self) -> Bytes {
        let state = self.state();
        (state.loan_beside_layers()).map_or(Bytes(0), |at| state.loans[at].lent.loan())
    }

    /// Has the experts of each card give back a piece of the memory lent to them, the coldest first, where a card was
    /// full; gives whether anything was lent.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot take it back.
    pub fn make_way(&self) -> Result<bool, GpuError> {
        self.state().make_way()
    }

    /// Lends the experts what `lending` leaves unused beside a step, and fills that and the memory of long passes
    /// with copies of the hottest that no card holds, all there once it returns; gives how many lie there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn fill_unused(&self, lending: Lending) -> Result<ExpertCount, GpuError> {
        self.state().fill_unused(lending)
    }

    /// The GPU that runs the layers, when one does.
    #[must_use]
    pub fn layers_on(&self) -> Option<&'a Gpu> {
        self.state().cards.first().map(|card| card.gpu)
    }

    /// The plan that the last answer's steps went by, if they did, and what they waited for.
    #[must_use]
    pub fn planning(&self) -> Option<Planning> {
        let state = self.state();
        let cards: Vec<Ordinal> = state.cards.iter().map(|card| card.gpu.ordinal()).collect();
        Some(state.planned.as_ref()?.told(&cards))
    }

    /// The CUDA ordinals of the GPUs among the places, in their order.
    #[must_use]
    pub fn cards(&self) -> Vec<Ordinal> {
        let state = self.state();
        state.cards.iter().map(|card| card.gpu.ordinal()).collect()
    }

    /// The fastest place each expert lies in, by layer.
    ///
    /// A card that holds the expert comes first. Otherwise it is host memory when that holds it, and
    /// disk when it does not: the same split the load log writes as "in memory" and "on disk".
    #[must_use]
    pub fn places(&self) -> Vec<Vec<PlaceId>> {
        let state = self.state();
        let memory = state.cards.len();
        let disk = memory + 1;
        state.by_layer(|row, layer| {
            (0..layer.routed.count())
                .map(|id| {
                    let expert = (row, ExpertId(id));
                    PlaceId(match state.card_with(expert) {
                        Some(card) => card,
                        None if state.backed(expert) == Backed::Yes => memory,
                        None => disk,
                    })
                })
                .collect()
        })
    }

    /// What each place holds of the experts by [`PlaceId`], the disk what it alone holds.
    #[must_use]
    pub fn contents(&self) -> Vec<Contents> {
        // TODO: tell how much of DeepSeek's engram tables lies in memory and how much on disk.
        let state = self.state();
        let experts = state.experts().map(|(row, id)| {
            let layer = state.layer(row);
            let on_cards = state.cards.iter().map(move |card| card.lying((row, id)));
            let in_memory = (state.backed((row, id)) == Backed::Yes).then_some(Lying::Fixed);
            (layer.needs(id), on_cards.chain([in_memory]))
        });
        contents(state.cards.iter().map(Card::slots), experts)
    }

    /// Whether each expert's fastest place is memory lent to a card, by layer.
    #[must_use]
    pub fn lent(&self) -> Vec<Vec<bool>> {
        let state = self.state();
        let lent = |expert: Owner| {
            let fastest = state.cards.iter().find_map(|card| card.lying(expert));
            fastest == Some(Lying::Lent)
        };
        state.by_layer(|row, layer| {
            let ids = (0..layer.routed.count()).map(ExpertId);
            ids.map(|id| lent((row, id))).collect()
        })
    }

    /// Each expert's share of its layer's picks by the profile the places started from, by layer.
    #[must_use]
    pub fn shares(&self) -> Option<Vec<Vec<f64>>> {
        let profile = self.profile.as_ref()?;
        Some(self.state().by_layer(|row, layer| {
            (0..layer.routed.count())
                .map(|id| profile.share(row, ExpertId(id)))
                .collect()
        }))
    }

    /// Each expert's share of its layer's picks since the load, by layer.
    #[must_use]
    pub fn picked(&self) -> Vec<Vec<f64>> {
        self.state().by_layer(|_, layer| layer.routed.picked())
    }

    /// Each expert's share of its layer's picks in `pass` since the load, by layer.
    #[must_use]
    pub(crate) fn picked_in(&self, pass: PickedIn) -> Vec<Vec<f64>> {
        self.state()
            .by_layer(|_, layer| layer.routed.picked_in(pass))
    }

    /// The picks each expert got of a token of late, by rows.
    #[cfg(test)]
    pub(crate) fn rates(&self) -> Vec<Vec<f64>> {
        let state = self.state();
        state.by_row(|row, layer| {
            let ids = (0..layer.routed.count()).map(ExpertId);
            ids.map(|id| state.heats.rate((row, id))).collect()
        })
    }

    /// How often each expert was picked since the last call, by rows.
    #[must_use]
    pub fn take_picks(&self) -> Vec<Vec<Picks>> {
        self.state().by_row(|_, layer| layer.routed.take_picks())
    }

    /// The room for experts of each place as it stands, and how fast the copies to each card, the reads
    /// from disk and each place's runs of experts went of late.
    #[must_use]
    pub fn lanes(&self) -> Lanes {
        let state = self.state();
        let disk = state.disk.as_ref();
        let lent = |c| {
            let here = state.loans.iter().find(|loan| loan.card == c);
            here.map_or(Bytes(0), |loan| loan.lent.bytes())
        };
        let experts = state.layer_experts(&state.runs_in(0..state.layers.len()));
        // Every layer's experts lie in the same places.
        let layer = state.layers.iter().flatten().next();
        let rooms: Vec<Bytes> = layer.map_or_else(Vec::new, |layer| layer.routed.rooms().collect());
        Lanes {
            cards: (state.cards.iter().enumerate())
                .map(|(c, card)| card.lanes(lent(c), state.trip(Elsewhere::Card(c))))
                .collect(),
            host: HostLanes {
                room: Bytes(rooms.iter().map(|room| room.0).sum()),
                places: Alike::of(rooms),
                reads_at_once: READERS,
                one_from_disk: disk.and_then(|disk| disk.one.speed()),
                from_disk: state.reads.speeds(),
                passes: state.host.speeds(),
                steps: state.steps.speeds(),
                trip: state.trip(Elsewhere::Host),
                ..HostLanes::default()
            },
            begins: state.besides.begins(),
            layers: state.layer_times(),
            heads: state.besides.heads(),
            // TODO: tell first prices from the trial's times until the steps tell theirs.
            mib_copied_adds: state.added.copied(),
            mib_on_host_adds: state.added.on_host(),
            experts,
        }
    }
}

impl<'a> State<'a> {
    /// What each layer takes besides its experts, which take what each card's runs did of late.
    fn layer_times(&self) -> Vec<LayerTime> {
        let cards = &self.cards;
        (self.besides).layers(|c, tokens, bytes| cards[c].takes(tokens.0 as usize, bytes))
    }

    /// What a layer of a step of a token waits for `beside` besides its run of experts: by layers that ran with and without
    /// it, or for a card by its own runs until there are such.
    fn trip(&self, beside: Elsewhere) -> Option<Took> {
        let cards = &self.cards;
        let price = |c: usize, bytes| cards[c].takes(1, bytes);
        let by_layers = self.besides.trip(TokenCount(1), beside, price);
        by_layers.or_else(|| match beside {
            Elsewhere::Host => None,
            Elsewhere::Card(c) => cards[c].trip(),
        })
    }

    /// How many layers have waited for the disk.
    fn waited(&self) -> usize {
        self.disk.as_ref().map_or(0, |disk| disk.waited)
    }

    fn layer(&self, row: usize) -> &Layer<'a> {
        self.layers[row].as_ref().expect("a layer that joined")
    }

    /// The files of every layer's experts.
    fn files(&self) -> Result<Disk<'a>, ReadError> {
        Disk::open(self.layers.iter().flatten().map(|layer| layer.files))
    }

    /// What `of` gives for each layer once, however often a pass runs it, and nothing for rows without one.
    fn by_layer<T>(&self, of: impl Fn(usize, &Layer<'a>) -> Vec<T>) -> Vec<Vec<T>> {
        let rows = self.by_row(of).into_iter().enumerate();
        rows.filter(|(row, _)| !self.again.contains_key(row))
            .map(|(_, given)| given)
            .collect()
    }

    /// What `of` gives for each layer, nothing for rows without one.
    fn by_row<T>(&self, of: impl Fn(usize, &Layer<'a>) -> Vec<T>) -> Vec<Vec<T>> {
        (self.layers.iter().enumerate())
            .map(|(row, layer)| layer.as_ref().map_or_else(Vec::new, |layer| of(row, layer)))
            .collect()
    }

    /// Has the read that a step ends scored between answers, or begins a read at a pass that is no step once the
    /// last one is scored.
    fn score_read(&mut self, step: bool) {
        if step {
            self.end_read();
        } else if self.read.is_none() && !self.cards.is_empty() {
            self.score_all();
            // TODO: where the pass's card holds every expert, plan this once its first layer is queued.
            self.read = Some(self.reading());
        }
    }

    /// Has the read under way scored between answers, once the last one is.
    fn end_read(&mut self) {
        if let Some(read) = self.read.take() {
            self.score_all();
            let ladder = ReadHeats::ladder().collect();
            self.scoring = Some(Scoring::new(read, ladder, self.read_heats.weight()));
        }
    }

    /// Scores the read that ended last by the next weight of the read heats' prior, and once none is left tells how
    /// each map placed it and learns the prior's weight from it; gives whether a read was scored.
    fn score_slice(&mut self) -> bool {
        let Some(scoring) = &mut self.scoring else {
            return false;
        };
        let heats = &self.read_heats;
        if scoring.step(|expert, weight| heats.rate(expert, weight)) {
            return true;
        }
        let (shares, held) = self.scoring.take().map(Scoring::scored).unzip();
        self.read_heats.learn(&held.unwrap_or_default());
        if let Some(shares) = shares.flatten() {
            let weight = self.read_heats.weight().0;
            tracing::info!("{shares}; the reads' prior weighs {weight} tokens from now on");
        }
        true
    }

    /// Scores the read that ended last to its end.
    fn score_all(&mut self) {
        while self.score_slice() {}
    }

    /// A read that finds the places as they are.
    fn reading(&self) -> Read {
        let ids = |layer: &Layer<'a>| (0..layer.routed.count()).map(ExpertId);
        let sizes = self.by_row(|_, layer| ids(layer).map(|id| layer.needs(id)).collect());
        let held = self.by_row(|row, layer| {
            let held = |id| self.cards.iter().any(|card| card.runs_for_good((row, id)));
            ids(layer).map(held).collect()
        });
        let mut read = Read::new(sizes, held);
        let steps = self.step_heats.heats();
        read.map(Map::Steps, |expert| steps.rate(expert));
        read.map(Map::Passes, |expert| self.heats.rate(expert));
        read
    }

    /// Every expert, by rows.
    fn experts(&self) -> impl Iterator<Item = Owner> {
        (self.layers.iter().enumerate()).flat_map(|(row, layer)| {
            let count = layer.as_ref().map_or(0, |layer| layer.routed.count());
            (0..count).map(move |id| (row, ExpertId(id)))
        })
    }

    /// Which of the cards `gpu` is.
    fn card_of(&self, gpu: &Gpu) -> usize {
        let card = self.cards.iter().position(|card| ptr::eq(card.gpu, gpu));
        card.expect("a GPU among the places")
    }

    /// The first card with a copy of `expert`, in use or on its way.
    fn card_with(&self, expert: Owner) -> Option<usize> {
        self.cards.iter().position(|card| card.holds(expert))
    }

    /// Tells a tracer where `expert` went, unless it lies where it did `before`: on the first card
    /// that holds it, or in memory.
    fn tell_move(&self, expert: Owner, before: Option<usize>) {
        let now = self.card_with(expert);
        if now != before {
            let gpu = |card: Option<usize>| card.map(|card| self.cards[card].gpu.ordinal());
            probes::expert_moved(expert.0, expert.1.0, gpu(before), gpu(now));
        }
    }

    /// Whether the cards run every expert of the layer of row `row`.
    fn on_cards(&self, row: usize) -> bool {
        let experts = self.layer(row).routed.count();
        let copies = || self.cards.iter().map(|card| card.copies(row).count());
        // Two cards may run the same expert.
        copies().any(|count| count == experts)
            || copies().sum::<usize>() >= experts
                && (0..experts)
                    .all(|id| (self.cards.iter()).any(|card| card.runs((row, ExpertId(id)))))
    }

    /// Whether card `c` runs every expert there is, none of them in lent memory, so that none moves;
    /// also where no card is.
    fn settled(&self, c: usize) -> bool {
        let lends = self.loans.iter().any(|loan| loan.card == c);
        let runs_all = |card: &Card| {
            let mut layers = self.layers.iter().enumerate();
            layers.all(|(row, layer)| {
                let count = layer.as_ref().map_or(0, |layer| layer.routed.count());
                count == 0 || card.copies(row).count() == count
            })
        };
        !lends && self.cards.get(c).is_none_or(runs_all)
    }

    /// Learns from the load how fast its files were read and the matrices' `copies` to the cards went: as
    /// many like one of those bring an expert as it has matrices.
    fn loaded(&mut self, copies: &[CopyTime]) {
        let mut layers = self.layers.iter().flatten();
        let matrices =
            (layers.next()).map_or(0, |layer| layer.routed.file(ExpertId(0)).iter().count());
        for CopyTime { gpu, bytes, took } in copies {
            let cards = self.cards.iter_mut();
            for card in cards.filter(|card| card.gpu.ordinal() == *gpu) {
                card.link.up.prices.push(
                    Bytes(matrices * bytes.0),
                    iter::repeat_n(*took, matrices).sum(),
                );
            }
        }
        let files = self.layers.iter().flatten().map(|layer| layer.files);
        for file in files {
            self.reads.loaded(file.progress().reads());
        }
    }

    /// Whether memory holds `expert`.
    fn backed(&self, (row, id): Owner) -> Backed {
        self.layer(row).backed[id.0]
    }

    /// Locks memory for what the longest pass of `blocks`, on card `runs`, exchanges with each other
    /// place of `seats`: the rows its experts read and their sums.
    fn lock_between(&self, seats: &[Seat], runs: usize, blocks: Blocks) -> Result<(), GpuError> {
        let others: BTreeSet<Option<usize>> = (seats.iter().map(|seat| seat.card))
            .filter(|card| *card != Some(runs))
            .collect();
        let values = blocks.pass * blocks.dim;
        let bytes = Bytes(values * size_of::<f32>());
        blocks.gpu.lock_downloads(others.len(), bytes)?;
        for card in others {
            match card {
                Some(card) => self.cards[card].gpu.lock_downloads(1, bytes)?,
                None => blocks.gpu.lock_uploads(0, values)?,
            }
        }
        Ok(())
    }

    /// Takes the GPU memory of the experts of `order`, each in its place of `seats`, and plans their
    /// reading: those of `files` in `plan`, those of other files in plans of their own.
    fn plan(
        &self,
        order: &[Owner],
        seats: &[Seat],
        files: &'a ModelFiles,
        plan: &mut Plan<'a>,
    ) -> Result<Placing<'a>, GpuError> {
        let mut slots = Vec::new();
        for (c, card) in self.cards.iter().enumerate() {
            let here = order
                .iter()
                .zip(seats)
                .filter(|(_, seat)| seat.card == Some(c));
            let spans: Vec<Bytes> = here
                .map(|(&(row, id), _)| Slot::span(self.layer(row).routed.sizes(id).each()))
                .collect();
            // TODO: join neighbouring slots for a hotter, larger expert: none of Aether's holds one of DeepSeek's drafter.
            slots.push(card.gpu.slots(&spans)?.into_iter());
        }
        let mut placing = Placing {
            seated: Vec::new(),
            before: Vec::new(),
        };
        let mut others: Vec<&ModelFiles> = Vec::new();
        for (&(row, id), seat) in order.iter().zip(seats) {
            let layer = self.layer(row);
            let (plan, seated) = if ptr::eq(layer.files, files) {
                (&mut *plan, &mut placing.seated)
            } else {
                let known = others.iter().position(|other| ptr::eq(*other, layer.files));
                let file = known.unwrap_or_else(|| {
                    others.push(layer.files);
                    let mut plan = Plan::new(layer.files);
                    if let Some(card) = self.cards.first() {
                        plan.lock_for(card.gpu);
                    }
                    placing.before.push((plan, Vec::new()));
                    others.len() - 1
                });
                let (plan, seated) = &mut placing.before[file];
                (plan, seated)
            };
            let matrices = layer.routed.file(id);
            #[cfg(feature = "share-weights")]
            plan.join(matrices.iter());
            let card = seat.card.map(|c| {
                let slot = slots[c].next().expect("a slot for each expert on the card");
                let gpu = self.cards[c].gpu;
                let copies = slot.reserve(gpu, matrices.iter())?;
                for copy in &copies {
                    gpu.expect_tiles(Launched::Together, copy);
                }
                let planned = (matrices.iter().zip(copies))
                    .map(|(matrix, copy)| plan.gpu_in(gpu, *matrix, copy));
                let planned = matrices.with(planned);
                Ok::<_, GpuError>((c, slot, planned))
            });
            seated.push(Seated {
                expert: (row, id),
                card: card.transpose()?,
                memory: seat
                    .memory
                    .then(|| matrices.map(|matrix| plan.memory(matrix))),
            });
        }
        Ok(placing)
    }

    /// Gives the experts of `seated` the places `placed` read them to; those in memory come back for
    /// [`State::house`].
    fn seat(&mut self, seated: Vec<Seated>, placed: &mut Placed<'a>) -> Vec<(Owner, Space)> {
        let mut homes = Vec::new();
        for Seated {
            expert: (row, id),
            card,
            memory,
        } in seated
        {
            let layer = self.layers[row].as_mut().expect("a layer that joined");
            if let Some(planned) = memory {
                let place = planned.map(|planned| match placed.take(planned) {
                    Weights::Host(resident) => resident,
                    _ => unreachable!("an expert planned in memory"),
                });
                homes.push(((row, id), Space::of(place.iter())));
                layer.backed[id.0] = Backed::Yes;
            }
            if let Some((card, slot, planned)) = card {
                let matrices = planned.map(|planned| placed.take(planned));
                let copy = Expert::new(matrices, layer.routed.activation(id));
                self.cards[card].put((row, id), slot, copy);
                let heat = self.heats.of((row, id));
                self.cards[card].list((row, id), heat, layer.backed[id.0]);
            }
        }
        homes
    }

    /// Has every layer's experts lie in the spaces of `homes`, each beside the expert that is there.
    fn house(&mut self, homes: Vec<(Owner, Space)>) {
        let (experts, spaces): (Vec<Owner>, Vec<Space>) = homes.into_iter().unzip();
        let spaces: Arc<[Space]> = spaces.into();
        for layer in self.layers.iter().flatten() {
            layer.routed.lie_in(Arc::clone(&spaces));
        }
        for (home, (row, id)) in experts.into_iter().enumerate() {
            self.layer(row).routed.settle(id, Home(home));
        }
    }

    /// Lists the copies of `expert` on the cards that run it, by its heat; one on a card after the
    /// first that holds it makes way before any other, and needs no place in memory beside a lasting
    /// one.
    fn list(&mut self, expert: Owner) {
        let mut backed = self.backed(expert);
        let mut heat = self.heats.of(expert);
        for card in &mut self.cards {
            if card.runs(expert) {
                card.list(expert, heat, backed);
            }
            if card.holds(expert) {
                heat = Heat::MOVED;
            }
            if card.runs_for_good(expert) {
                backed = Backed::Yes;
            }
        }
    }

    /// Lets go of the copies in the memories of long passes from the one at `from` on, and in those of the other
    /// cards, for a pass to copy experts there; the layers of a shorter one tell anew how many, as its tokens may be
    /// fewer or more.
    fn clear(&mut self, from: usize) {
        for at in 0..self.loans.len() {
            let loan = &mut self.loans[at];
            let from = if loan.long.is_some() { from } else { 0 };
            if loan.lent.clear(from) {
                let c = loan.card;
                let left = self.cards[c].leave(loan.long().get(from..).unwrap_or_default());
                self.tell_left(c, &left);
            }
            if let Some(streaming) = &mut self.loans[at].long {
                streaming.short.spare = Some(Spare::default());
            }
        }
    }

    /// Gives the card that runs the layers at least `bytes` of the memory it lent to experts back, as
    /// [`State::give_back_of`] does.
    fn give_back(&mut self, bytes: Bytes) -> Result<bool, GpuError> {
        (self.loan_beside_layers()).map_or(Ok(false), |at| self.give_back_of(at, bytes))
    }

    /// [`Places::make_way`].
    fn make_way(&mut self) -> Result<bool, GpuError> {
        let mut gave = false;
        for at in 0..self.loans.len() {
            gave |= self.give_back_of(at, LENT_PIECE)?;
        }
        Ok(gave)
    }

    /// The loan of the card that runs the layers.
    fn loan_beside_layers(&self) -> Option<usize> {
        self.loans.iter().position(|loan| loan.long.is_some())
    }

    /// Gives a card at least `bytes` of its loan `at` back, all of it where that is less, the pieces with the
    /// coldest first, and lends no more; gives whether anything was lent.
    fn give_back_of(&mut self, at: usize, bytes: Bytes) -> Result<bool, GpuError> {
        if bytes == Bytes(0) {
            return Ok(false);
        }
        let loan = &mut self.loans[at];
        loan.lent.lend_no_more();
        let had = loan.lent.loan();
        if had == Bytes(0) {
            return Ok(false);
        }
        // A plan's places include those lent, and its end gives back the pieces that hold no expert.
        self.end_plan()?;
        let loan = &mut self.loans[at];
        let lacking = bytes.0.saturating_sub(had.0 - loan.lent.loan().0);
        if loan.pieces.is_empty() || lacking == 0 {
            return Ok(true);
        }
        let c = loan.card;
        let (card, heats) = (&mut self.cards[c], &self.heats);
        let pieces = loan.pieces.iter();
        let heats: Vec<Heat> = pieces
            .map(|piece| heats.of_all(card.lent_in(piece)))
            .collect();
        let back = loan.lent.give_back(Bytes(lacking), &heats);
        let back: Vec<CopyMemory> = (back.into_iter())
            .map(|at| loan.pieces.remove(at))
            .collect();
        let left = card.leave(&back.iter().collect::<Vec<_>>());
        drop(back);
        card.gpu.synchronize()?;
        self.tell_left(c, &left);
        Ok(true)
    }

    /// Gives the GPU back the pieces of memory lent to experts that hold none, and has copies fill the memories of
    /// long passes from the one after the last that holds some.
    pub(super) fn give_back_empty(&mut self) -> Result<(), GpuError> {
        for loan in &mut self.loans {
            let card = &self.cards[loan.card];
            let holds = |memory: &CopyMemory| card.lent_in(memory).next().is_some();
            let pieces: Vec<bool> = loan.pieces.iter().map(holds).collect();
            let long: Vec<bool> = loan.long().into_iter().map(holds).collect();
            let empty = loan.lent.give_back_empty(&pieces, &long);
            for &at in &empty {
                loan.pieces.remove(at);
            }
            if !empty.is_empty() {
                card.gpu.synchronize()?;
            }
        }
        Ok(())
    }

    /// Tells where the experts lie that `left` card `c`.
    fn tell_left(&mut self, c: usize, left: &[Owner]) {
        for &expert in left {
            let before = self.card_with(expert).map_or(c, |card| card.min(c));
            self.tell_move(expert, Some(before));
        }
        self.vacated = true;
        if let Some(planned) = &mut self.planned {
            planned.lent_left();
        }
    }

    /// Readies the memory that conversations lend experts for a pass of `tokens` tokens: the loan becomes what
    /// `lending` leaves the experts, none beside a long pass where that is unknown. Passes of few tokens fill
    /// what is free again, some of it each.
    fn make_room(&mut self, tokens: usize, lending: Option<Lending>) -> Result<(), GpuError> {
        let Some(mut lending) = lending else {
            if tokens >= PREFETCH_TOKENS {
                for at in 0..self.loans.len() {
                    self.give_back_of(at, Bytes(usize::MAX))?;
                }
            }
            return Ok(());
        };
        let few = tokens <= STEP_TOKENS;
        let mut fills = false;
        for at in 0..self.loans.len() {
            let Loan { long, lent, .. } = &mut self.loans[at];
            // A card that runs only experts holds no sequence that grows.
            let room = if long.is_some() {
                lending.room
            } else {
                Some(0)
            };
            if !lent.counts_anew(tokens, room) {
                fills = true;
                continue;
            }
            let unused = self.unused(at, tokens, &mut lending)?;
            let change = self.change_loan(at, unused)?;
            if few && self.planned.is_none() {
                self.plan_copies(at, change.more);
                fills = true;
            }
        }
        if few && fills && !self.plan_fills(tokens) {
            self.fill_next()?;
        }
        Ok(())
    }

    /// The bytes that the card of the loan `at` may lend beside a pass of `pass` tokens and the graphs of later ones, those
    /// lent already among them.
    fn unused(&self, at: usize, pass: usize, lending: &mut Lending) -> Result<Bytes, GpuError> {
        let graphs = self.cards[self.loans[at].card].gpu.graphs_to_come();
        let unused = self.unused_by_passes(at, pass, lending)?;
        Ok(Bytes(unused.0.saturating_sub(graphs.0)))
    }

    /// As [`State::unused`], beside the pass alone.
    fn unused_by_passes(
        &self,
        at: usize,
        pass: usize,
        lending: &mut Lending,
    ) -> Result<Bytes, GpuError> {
        let Loan {
            card, long, lent, ..
        } = &self.loans[at];
        let lent = lent.loan();
        if long.is_some() {
            return (lending.unused)(Beside { pass, lent });
        }
        if pass >= PREFETCH_TOKENS {
            return Ok(Bytes(0));
        }
        let free = self.cards[*card].gpu.available()?;
        Ok(self.lends_of(*card, Bytes(free.0 + lent.0)))
    }

    /// What card `c`, which runs only experts, may lend of `free` bytes beside a pass shorter than those experts are
    /// copied for.
    fn lends_of(&self, c: usize, free: Bytes) -> Bytes {
        let beside = |(row, layer): (usize, &Option<Layer>)| {
            let layer = layer.as_ref()?;
            let size = (layer.routed.width(), layer.routed.hidden());
            let in_stq = self.cards[c].any_in_stq(row);
            Some(pass_beside(PREFETCH_TOKENS - 1, size, layer.used, in_stq))
        };
        let beside = (self.layers.iter().enumerate()).filter_map(beside).max();
        Bytes(free.0.saturating_sub(beside.unwrap_or(free).0))
    }

    /// [`Places::fill_unused`].
    fn fill_unused(&mut self, mut lending: Lending) -> Result<ExpertCount, GpuError> {
        // A plan's places include those lent.
        self.end_plan()?;
        for at in 0..self.loans.len() {
            let unused = self.unused(at, self.most_step.0 as usize, &mut lending)?;
            let change = self.change_loan(at, unused)?;
            self.plan_copies(at, change.more);
        }
        loop {
            self.fill_next()?;
            for card in &self.cards {
                card.gpu.mark_copies()?.wait()?;
            }
            self.arrive()?;
            if !self.loans.iter().any(|loan| loan.lent.fills()) {
                return Ok(self.in_loans());
            }
        }
    }

    /// Gives back what the loan `at` has more than the `unused` bytes; tells how it differed from them.
    fn change_loan(&mut self, at: usize, unused: Bytes) -> Result<Change, GpuError> {
        let change = self.loans[at].lent.change(unused);
        self.give_back_of(at, change.back)?;
        Ok(change)
    }

    /// How many copies lie in the memory lent to experts and in that of long passes.
    fn in_loans(&self) -> ExpertCount {
        let in_loan = |loan: &Loan| -> usize {
            let card = &self.cards[loan.card];
            let memories = loan.pieces.iter().chain(loan.long());
            memories.map(|memory| card.lent_in(memory).count()).sum()
        };
        ExpertCount(self.loans.iter().map(in_loan).sum())
    }

    /// Whether a plan's copies fill the memory lent to experts in a pass of `tokens` tokens, as it moves them.
    fn plan_fills(&self, tokens: usize) -> bool {
        self.moves_by_plan(tokens) && !self.unplanned
    }

    /// Has copies of the hottest experts that no card before or the loan's holds come into `more` bytes
    /// of the loan `at` and into the memory of long passes, unless that is full; a loan beside full memory
    /// grows by whole pieces.
    fn plan_copies(&mut self, at: usize, more: Bytes) {
        let loan = &mut self.loans[at];
        let (layers, cards) = (&self.layers, &self.cards[..=loan.card]);
        let heats = &self.heats;
        loan.lent.plan(more, || {
            let hottest = heats.hottest().into_iter();
            hottest
                .filter(|&expert| Self::may_come(layers, cards, expert))
                .map(|expert| (expert, Self::apart(layers, expert)))
                .collect()
        });
    }

    /// Whether memory holds `expert` of `layers` and none of `cards` does.
    fn may_come(layers: &[Option<Layer>], cards: &[Card], (row, id): Owner) -> bool {
        let backed = layers[row].as_ref().map(|layer| layer.backed[id.0]);
        backed == Some(Backed::Yes) && !cards.iter().any(|card| card.holds((row, id)))
    }

    /// The bytes a slot of a card takes for an expert of `layers`.
    fn span(layers: &[Option<Layer>], (row, id): Owner) -> Bytes {
        let layer = layers[row].as_ref().expect("a layer that joined");
        Slot::span(layer.routed.sizes(id).each())
    }

    /// The bytes the copy of an expert of `layers` takes of a memory.
    fn apart(layers: &[Option<Layer>], (row, id): Owner) -> Bytes {
        let layer = layers[row].as_ref().expect("a layer that joined");
        layer.routed.apart(id)
    }

    /// Queues the next of the copies to come, once those before are there, memory by memory: what is lent
    /// comes first, as the hottest stay there the longest.
    fn fill_next(&mut self) -> Result<(), GpuError> {
        for at in 0..self.loans.len() {
            let Loan {
                card, pieces, lent, ..
            } = &mut self.loans[at];
            if !lent.fills() {
                continue;
            }
            // The cards after it get what it leaves.
            if self.cards[*card].filling() {
                break;
            }
            let (layers, cards) = (&self.layers, &self.cards[..=*card]);
            let gpu = cards[*card].gpu;
            // Lending waits for copies queued before, so all memory comes first.
            let each = lent.next(
                |expert| Self::may_come(layers, cards, expert),
                |expert| Self::apart(layers, expert),
                |bytes| lend(gpu, pieces, bytes),
            );
            self.fill(at, each)?;
            if self.loans[at].lent.fills() {
                break;
            }
        }
        Ok(())
    }

    /// Lends the experts at once what copies are still to fill, and leaves it empty as places of the card for a
    /// plan: each memory cut as the copies would fill it, what is lent first, then the memories of long passes.
    pub(super) fn leave_empty(&mut self) {
        self.vacant.slots.resize_with(self.cards.len(), Vec::new);
        for loan in &mut self.loans {
            let c = loan.card;
            let (layers, cards) = (&self.layers, &self.cards[..=c]);
            let span = |expert| Self::span(layers, expert);
            let (gpu, pieces) = (cards[c].gpu, &mut loan.pieces);
            let each = loan.lent.rest(
                |expert| Self::may_come(layers, cards, expert),
                span,
                |bytes| lend(gpu, pieces, bytes),
            );
            let empty = each.into_iter().flat_map(|(memory, experts)| {
                let sizes = experts.into_iter().map(span);
                loan.memory(memory).slots(sizes)
            });
            self.vacant.slots[c].extend(empty.map(Place::lent));
        }
    }

    /// Whether copies that fill a memory are on their way, which later copies would wait behind.
    fn filling(&self) -> bool {
        self.cards.iter().any(Card::filling)
    }

    /// Whether plans alone move experts in a pass of `tokens` tokens, as on cards in a step of an
    /// answer.
    fn moves_by_plan(&self, tokens: usize) -> bool {
        self.moves == Moves::Plans && self.is_step(tokens) && !self.cards.is_empty()
    }

    /// Whether a pass of `tokens` tokens is a step.
    fn is_step(&self, tokens: usize) -> bool {
        tokens <= self.most_step.0 as usize
    }

    /// Notes that a pass through once-run layers begins: of a step, it ends what followed the last step's head.
    fn passes_once_run(&mut self, step: bool) {
        if let AfterHead::Since(gave) = mem::take(&mut self.after_head)
            && step
            && self.moves != Moves::Unnoticed
        {
            self.sampling.push(gave.elapsed().as_secs_f64());
        }
    }

    /// Learns from the step under way, if a plan's, what it copied and ran on the host, now that its logits were
    /// given `at` an instant; one that waited for the disk teaches nothing.
    fn stepped(&mut self, at: Option<Instant>) {
        let copied = mem::take(&mut self.copied);
        if let Some((step, at)) = self.stepping.take().zip(at)
            && step.waited == self.waited()
        {
            self.added.push(Stepped {
                tokens: step.tokens,
                took: at.saturating_duration_since(step.began),
                copied,
                on_host: step.on_host,
                guessed: step.guesses,
            });
        }
    }

    /// Whether copies fill a memory, or are to.
    #[cfg(test)]
    fn fills(&self) -> bool {
        self.filling() || self.loans.iter().any(|loan| loan.lent.fills())
    }

    /// Whether `expert` may give its place in memory to another: a card runs it for good.
    fn gives(&self, expert: Owner) -> bool {
        self.backed(expert) == Backed::Yes && gives(&self.cards, expert)
    }

    /// Whether experts that no card holds may leave memory for copies of the cards'.
    fn leaves(&self) -> bool {
        self.disk.is_some() && self.ram != Some(Bytes(0))
    }

    /// What it saves the host that a card runs `expert` rather than `old`, once steps were timed.
    fn saves(&self, expert: Owner, old: Owner) -> Option<PerToken> {
        let more = (self.heats.rate(expert) - self.heats.rate(old)).max(0.0);
        let pick = self.steps.pick(self.needs(expert))?;
        Some(PerToken(more * pick))
    }

    /// Whether `expert` is hot enough for a card before its own, where it is copied from memory.
    fn moves_on(&self, expert: Owner) -> bool {
        let span = Slot::span(self.layer(expert.0).routed.sizes(expert.1).each());
        let first = self.card_with(expert).unwrap_or(0);
        let heat = self.heats.of(expert);
        self.cards[..first]
            .iter()
            .any(|card| card.colder(span, heat))
    }

    /// The bytes `expert` takes of a place in memory.
    fn needs(&self, (row, id): Owner) -> Bytes {
        self.layer(row).needs(id)
    }

    /// Every expert of any layer that may give its place in memory to another.
    fn givers(&self) -> Givers {
        let mut backed: Vec<Owner> = self.cards.iter().flat_map(Card::backed).collect();
        backed.sort_unstable();
        backed.dedup();
        let mut givers = Givers::new();
        for expert in backed.into_iter().filter(|&expert| self.gives(expert)) {
            let space = self.layer(expert.0).routed.space(expert.1);
            let size = space.expect("an expert in memory").size();
            let card = self.card_with(expert).expect("an expert on a card");
            let givers = givers.entry(size).or_default();
            givers.push((self.heats.of(expert), card, expert));
        }
        givers
    }

    /// Takes the hottest of `givers` that `fit`, of those with the smallest places in memory that
    /// hold `expert`.
    fn giver(
        &self,
        expert: Owner,
        givers: &mut Givers,
        fit: impl Fn(Owner) -> bool,
    ) -> Option<Owner> {
        givers
            .range_mut(self.needs(expert)..)
            .find_map(|(_, givers)| {
                let mut unfit = Vec::new();
                let hottest = iter::from_fn(|| givers.pop()).find(|&(heat, card, from)| {
                    let fits = fit(from);
                    if !fits {
                        unfit.push((heat, card, from));
                    }
                    fits
                });
                givers.extend(unfit);
                hottest.map(|(.., from)| from)
            })
    }

    /// Brings `expert` back to memory, where memory lacks it and one of `givers` that `fit` gives it
    /// its place; these are gathered once one is needed.
    fn bring_back(
        &mut self,
        expert: Owner,
        givers: &mut Option<Givers>,
        fit: impl Fn(&Self, Owner) -> bool,
    ) {
        let mut cards = self.cards.iter();
        let card = cards.position(|card| card.runs_for_good(expert));
        let Some(card) = card.filter(|_| self.backed(expert) == Backed::No) else {
            return;
        };
        let givers = givers.get_or_insert_with(|| self.givers());
        if let Some(from) = self.giver(expert, givers, |from| fit(self, from)) {
            self.trade(card, expert, from);
        }
    }

    /// The experts that memory alone holds.
    fn coldest(&self) -> Coldest {
        let mut places: BTreeMap<Bytes, Vec<Reverse<(Heat, Owner)>>> = BTreeMap::new();
        for expert in self.experts() {
            if self.backed(expert) == Backed::Yes
                && !self.cards.iter().any(|card| card.holds(expert))
                && let Some(space) = self.layer(expert.0).routed.space(expert.1)
            {
                let heat = self.heats.of(expert);
                let alike = places.entry(space.size()).or_default();
                alike.push(Reverse((heat, expert)));
            }
        }
        let heaps = places.into_iter().map(|(size, alike)| (size, alike.into()));
        heaps.collect()
    }

    /// Brings `over` back to memory for the place of the coldest of `coldest`, which stays on disk from
    /// then on, where `expert` in the slot of `over` saves the host more than reading that one again
    /// costs. Until a read was timed, as many leave as a pass replaces.
    fn back_for_coldest(&mut self, expert: Owner, over: Owner, coldest: &mut Option<Coldest>) {
        let mut cards = self.cards.iter();
        let card = cards.position(|card| card.runs_for_good(over));
        // Where a card runs `expert`, the host saves nothing.
        let card = card.filter(|_| self.leaves() && self.card_with(expert).is_none());
        let Some((card, saves)) = card.zip(self.saves(expert, over)) else {
            return;
        };
        let (needs, heat) = (self.needs(over), self.heats.of(over));
        if (self.ram).is_some_and(|most| self.twice().0 + needs.0 > most.0) {
            return;
        }
        let coldest = coldest.get_or_insert_with(|| self.coldest());
        let fits = coldest
            .range_mut(needs..)
            .find(|(_, alike)| !alike.is_empty());
        let Some((&size, alike)) = fits else {
            return;
        };
        let Some(&Reverse((cold, from))) = alike.peek().filter(|Reverse((cold, _))| *cold <= heat)
        else {
            return;
        };
        let disk = self.disk.as_mut().expect("the experts' files");
        match disk.again(self.heats.rate(from), size) {
            Some(again) if again >= saves => return,
            None if disk.untimed >= READY => return,
            Some(_) => {}
            None => disk.untimed += 1,
        }
        // Its place may still be read by the copies of a pass on another card.
        drop(disk.queued.take());
        alike.pop();
        tracing::debug!(?from, ?cold, ?over, "an expert leaves memory for a copy");
        self.trade(card, over, from);
    }

    /// The bytes of memory that hold experts on the cards too, or will once they are back.
    fn twice(&self) -> Bytes {
        let twice = self.experts().filter(|&expert| {
            self.backed(expert) != Backed::No
                && self.cards.iter().any(|card| card.runs_for_good(expert))
        });
        Bytes(twice.map(|expert| self.needs(expert).0).sum())
    }

    /// Trades the place in memory of expert `from` for expert `back`, which `card` runs.
    fn trade(&mut self, card: usize, back: Owner, from: Owner) {
        let layer = self.layers[back.0].as_mut().expect("a layer that joined");
        layer.backed[back.1.0] = Backed::Soon;
        let home = self.free_home(from);
        self.trades.0.push(Trade {
            card,
            back,
            from,
            home,
        });
    }

    /// Chooses the trades that bring experts into memory which are to leave their slots soon, once
    /// the last ones are done and no copies fill a memory: the blocked with those in their way, card
    /// by card and the hottest first, then the [`READY`] coldest of each size, card by card and the
    /// coldest first. Each gets the place of one that needs it less by this order, so that none goes
    /// back and forth. Notes how many copies had no use.
    fn choose_trades(&mut self) {
        if !self.trades.0.is_empty() || self.filling() {
            return;
        }
        let mut blocked = mem::take(&mut self.blocked);
        blocked.sort_unstable_by_key(|&Blocked { card, expert }| {
            (card, Reverse((self.heats.of(expert), expert)))
        });
        blocked.dedup();
        for c in 0..self.cards.len() {
            let here = blocked.iter().filter(|blocked| blocked.card == c);
            (self.retries).extend(here.take(READY).copied());
        }
        blocked.clear();
        self.blocked = blocked;
        let (mut keep, mut givers, mut coldest) = (BTreeSet::new(), None, None);
        for (expert, over) in self.in_the_way(&mut givers) {
            if keep.contains(&expert) || keep.contains(&over) {
                continue;
            }
            keep.extend([expert, over]);
            let heat = self.heats.of(expert);
            let fit = |state: &Self, from| {
                let sooner = state.heats.of(from) > heat && state.moves_on(from);
                !keep.contains(&from) && !sooner
            };
            self.bring_back(expert, &mut givers, fit);
            self.bring_back(over, &mut givers, fit);
            if self.backed(over) == Backed::No {
                self.back_for_coldest(expert, over, &mut coldest);
            }
        }
        for c in 0..self.cards.len() {
            for size in self.cards[c].sizes() {
                self.back_coldest(c, size, &mut keep, &mut givers);
            }
        }
        self.trades.1 = self.trades.0.len();
        if self.disk.is_some() {
            let givers = givers.unwrap_or_else(|| self.givers());
            let unused = (givers.values().flatten()).filter(|(.., from)| !keep.contains(from));
            self.worth.unused(unused.count());
        }
    }

    /// The blocked experts, each with the copy that is to leave for it: the coldest that memory holds
    /// or else the coldest of those that one of `givers`, or one that may leave memory, has a place for,
    /// each copy for one.
    fn in_the_way(&mut self, givers: &mut Option<Givers>) -> Vec<(Owner, Owner)> {
        if self.retries.is_empty() {
            return Vec::new();
        }
        let givers = givers.get_or_insert_with(|| self.givers());
        let any = self.leaves().then_some(Bytes(usize::MAX));
        let Some(most) = any.or(givers.last_key_value().map(|(&most, _)| most)) else {
            return Vec::new();
        };
        let (mut taken, mut pairs) = (Vec::new(), Vec::new());
        for at in 0..self.retries.len() {
            let Blocked { card, expert } = self.retries[at];
            let span = Slot::span(self.layer(expert.0).routed.sizes(expert.1).each());
            // Experts too large for any of the givers' places are passed over.
            let tries = iter::once(Backed::Yes).chain(iter::repeat_n(Backed::No, READY));
            for backed in tries {
                let coldest = self.take_coldest(card, backed, span..);
                taken.extend(coldest.map(|(heat, over)| (card, backed, heat, over)));
                let colder = coldest.filter(|&(heat, _)| heat < self.heats.of(expert));
                match (colder, backed) {
                    (Some((_, over)), _) if backed == Backed::Yes || self.needs(over) <= most => {
                        pairs.push((expert, over));
                        break;
                    }
                    (None, Backed::No) => break,
                    _ => {}
                }
            }
        }
        for (card, backed, heat, over) in taken {
            self.cards[card].list(over, heat, backed);
        }
        pairs
    }

    /// Brings those of the [`READY`] coldest experts in lasting slots of `size` on card `c` that
    /// memory lacks back, each for a hotter one of `givers` or one on a later card; `keep` gets the
    /// coldest, whose places stay theirs.
    fn back_coldest(
        &mut self,
        c: usize,
        size: Bytes,
        keep: &mut BTreeSet<Owner>,
        givers: &mut Option<Givers>,
    ) {
        let mut coldest = Vec::new();
        for backed in [Backed::Yes, Backed::No] {
            let first = coldest.len();
            coldest.extend((0..READY).map_while(|_| self.take_coldest(c, backed, size..=size)));
            for &(heat, expert) in &coldest[first..] {
                self.cards[c].list(expert, heat, backed);
            }
        }
        // A copy in lent memory leaves with the loan.
        coldest.retain(|&(_, expert)| self.cards[c].runs_for_good(expert));
        coldest.sort_unstable();
        coldest.truncate(READY);
        // One that a card before runs too leaves without a place in memory.
        coldest.retain(|&(_, expert)| self.card_with(expert) == Some(c));
        for &(heat, expert) in &coldest {
            self.bring_back(expert, givers, |state, from| {
                let later = state.card_with(from) > Some(c);
                let less = later || state.heats.of(from) > heat;
                less && !keep.contains(&from) && !state.moves_on(from)
            });
        }
        keep.extend(coldest.into_iter().map(|(_, expert)| expert));
    }

    /// Takes the coldest copy in use on card `c` out of its list, of those whose experts are
    /// `backed` so and whose slots are of one of `sizes`.
    fn take_coldest(
        &mut self,
        c: usize,
        backed: Backed,
        sizes: impl std::ops::RangeBounds<Bytes>,
    ) -> Option<(Heat, Owner)> {
        let (before, rest) = self.cards.split_at_mut(c);
        let heat = |expert: Owner| {
            if before.iter().any(|card| card.holds(expert)) {
                Heat::MOVED
            } else {
                self.heats.of(expert)
            }
        };
        let layers = &self.layers;
        let now = |(row, id): Owner| {
            if before.iter().any(|card| card.runs_for_good((row, id))) {
                return Backed::Yes;
            }
            let layer = layers[row].as_ref().expect("a layer that joined");
            layer.backed[id.0]
        };
        rest[0].take_coldest(backed, sizes, heat, now)
    }

    /// Queues the trades up to the share `run` of `layers` layers of the pass, which hold up fewer
    /// of the GPUs' other copies spread over it than at once.
    fn queue_trades(&mut self, run: usize, layers: usize) -> Result<(), GpuError> {
        let count = self.trades.1;
        let left = count - (count * run).div_ceil(layers.max(1));
        while self.trades.0.len() > left
            && let Some(trade) = self.trades.0.pop()
        {
            let Trade {
                card,
                back,
                from,
                home,
            } = trade;
            self.copy_back(card, back, home)?;
            probes::expert_back(back.0, back.1.0, from.0, from.1.0);
        }
        Ok(())
    }

    /// Copies the hottest of `wanted` to card `c`, over the coldest experts there that memory holds too, in
    /// slots that hold them, where those are colder, until [`MOST_ARRIVING`] are on their way; gives
    /// the experts that got no slot and those that lost theirs.
    fn take_in(&mut self, c: usize, mut wanted: Vec<Owner>) -> Result<Vec<Owner>, GpuError> {
        wanted.retain(|&expert| !self.cards[..=c].iter().any(|card| card.holds(expert)));
        wanted.sort_unstable_by_key(|&expert| Reverse((self.heats.of(expert), expert)));
        wanted.dedup();
        let arriving = self.cards[c].arriving();
        let (mut copies, mut left, mut blocked) = (Vec::new(), Vec::new(), 0);
        for (tried, &expert) in wanted.iter().enumerate() {
            if arriving + copies.len() >= MOST_ARRIVING {
                probes::experts_refused(wanted.len() - tried, || Refusal::Full);
                left.extend_from_slice(&wanted[tried..]);
                break;
            }
            let span = Slot::span(self.layer(expert.0).routed.sizes(expert.1).each());
            let coldest = self.take_coldest(c, Backed::Yes, span..);
            let colder = coldest.filter(|&(heat, _)| heat < self.heats.of(expert));
            if let Some((_, old)) = colder
                && self.backed(expert) == Backed::Yes
            {
                if self.card_with(expert).is_none()
                    && let Some(saves) = self.saves(expert, old)
                {
                    self.worth.swapped(saves);
                }
                let place = self.free_slot(c, old);
                copies.push(self.copy_in(c, expert, place)?);
                left.push(old);
                continue;
            }
            let alone = match colder {
                Some(_) => None,
                None => self.take_coldest(c, Backed::No, span..),
            };
            let over = colder.or(alone.filter(|&(heat, _)| heat < self.heats.of(expert)));
            if over.is_some() && blocked < READY && self.moves == Moves::Picks {
                blocked += 1;
                let card = c;
                self.blocked.push(Blocked { card, expert });
            }
            let why = over.map_or(Refusal::Hotter, |_| Refusal::Alone);
            probes::experts_refused(1, || why);
            for (coldest, backed) in [(coldest, Backed::Yes), (alone, Backed::No)] {
                if let Some((heat, old)) = coldest {
                    self.cards[c].list(old, heat, backed);
                }
            }
            left.push(expert);
        }
        self.vacated |= !copies.is_empty();
        self.cards[c].expect(copies, false)?;
        Ok(left)
    }

    /// The hottest experts that memory alone holds, one for each slot of card `c` whose expert runs on
    /// a card before too, up to [`MOST_ARRIVING`] on their way there.
    fn refill(&mut self, c: usize) -> Vec<Owner> {
        let room = MOST_ARRIVING.saturating_sub(self.cards[c].arriving());
        self.vacated |= room == 0;
        let mut moved = Vec::new();
        while moved.len() < room
            && let Some((heat, old)) = self.take_coldest(c, Backed::Yes, ..)
        {
            moved.push((heat, old));
            if heat != Heat::MOVED {
                break;
            }
        }
        for &(heat, old) in &moved {
            self.cards[c].list(old, heat, Backed::Yes);
        }
        moved.retain(|&(heat, _)| heat == Heat::MOVED);
        if moved.is_empty() {
            return Vec::new();
        }
        let mut hottest = self.heats.hottest();
        hottest.retain(|&expert| {
            self.backed(expert) == Backed::Yes && self.card_with(expert).is_none()
        });
        let span = |(row, id): Owner| Slot::span(self.layer(row).routed.sizes(id).each());
        let slots = moved
            .iter()
            .filter_map(|&(_, old)| self.cards[c].size_of(old));
        slots
            .filter_map(|size| {
                let fits = hottest.iter().position(|&expert| span(expert) <= size)?;
                Some(hottest.remove(fits))
            })
            .collect()
    }

    /// Where the experts of `run` lie for a pass on card `here` that copies none.
    fn spread(&mut self, here: usize, run: Run) -> Spread<'_, 'a> {
        let (cards, heats) = (&*self.cards, &self.heats);
        Spread {
            cards,
            here,
            row: run.owner,
            steps: Some(&self.steps),
            disk: self.disk.as_mut().map(|disk| Fetch {
                disk,
                layers: &mut self.layers,
                cards,
                heats,
                run: run.row,
                again: &self.again,
                worth: &mut self.worth,
                reads: &mut self.reads,
                next: None,
                counts: self.watched.counts(),
            }),
            ..Spread::default()
        }
    }

    /// Keeps the experts that a read of `tokens` tokens through `rows` leaves out hot for steps, a drafter's after them too.
    fn keep_hot(&mut self, rows: Range<usize>, tokens: TokenCount) {
        for row in self.joined(self.with_looped(rows)) {
            let layer = self.layer(row);
            if layer.read_picks() == ExpertCount(0) {
                self.heats.left_out(row, tokens, ExpertCount(layer.used));
            }
        }
    }

    /// Learns that `run` ran `tokens` tokens, which picked `picked`; the first card wants those it lacks, unless
    /// copies fill a memory or the pass goes `by_plan`. A trial teaches nothing.
    fn learn(&mut self, run: Run, tokens: usize, picked: Vec<Picked>, by_plan: bool) {
        if self.moves.nothing() {
            return;
        }
        probes::layer_picked(run.row, tokens);
        let filling = self.filling();
        let weight = Weight::of(tokens);
        for Picked {
            expert,
            tokens: picks,
            first,
        } in picked
        {
            probes::expert_picked(run.row, expert.0, picks.0, first.0);
            let expert = (run.owner, expert);
            self.heats.picked(expert, picks, weight);
            if self.is_step(tokens) {
                self.step_heats.picked(expert);
            } else {
                self.read_heats.picked(expert, picks);
                if let Some(read) = &mut self.read {
                    read.picked(expert, picks);
                }
            }
            let first = self.cards.first();
            let wants = !filling && !by_plan;
            if wants && first.is_some_and(|card| !card.holds(expert)) {
                self.wanted.push(expert);
            }
        }
    }
}

/// How a pass moves experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// By what its layers pick.
    Picks,
    /// By a plan, a step of which it is.
    Plan,
    /// Not at all: it runs looped layers alone, beside a plan.
    Beside,
}

/// A pass's hold on every expert's place.
pub struct Held<'p, 'a> {
    state: MutexGuard<'p, State<'a>>,
    /// The card the pass runs on.
    here: usize,
    /// The rows of the layers it runs, and its tokens.
    rows: Range<usize>,
    tokens: usize,
    /// Those of a picture.
    pictured: Pictured,
    /// Whether its card runs every expert there is, so that none moves.
    settled: bool,
    way: Way,
    /// Whether the pass is still to choose its trades.
    trades: bool,
    /// Copies of layers' experts queued ahead of their runs, and their bytes.
    ahead: Vec<(Run, Copies<'a>, Bytes)>,
    /// What the routers of a step's layers to come picked before their turn.
    guesses: Vec<Guess<'a>>,
    /// The likely experts of the layer finished next on their way to cards.
    guessed: Option<Guessed<'a>>,
    /// Those of the layer after it that were guessed earlier.
    early: Option<Guessed<'a>>,
    /// The point after the picks of the layer started last went to the host.
    sent: Cell<Option<ForkPoint<'a>>>,
    /// The layer after the one finished next, when copies go over ahead of it.
    next: Option<Next<'a>>,
    /// The copies ahead of it once some may be queued.
    begun: Option<Ahead<'a>>,
    /// What the layer run last picked, out of how many tokens, until it is learned from.
    picked: Option<(Run, usize, Vec<Picked>)>,
    /// The same of layers whose picks are still on their way, for the pass's end.
    later: Vec<(Run, usize, Download<'a, u32>)>,
    /// The layer it is to time.
    turn: Option<Turn>,
    /// The layer under way in a long pass.
    long: Option<UnderWay>,
    /// The graph of the layer run next, beside whose end its experts run.
    running: Option<Running<'a>>,
    _awake: Option<Awake<'static>>,
}

impl<'a> Held<'_, 'a> {
    /// Whether the pass's card runs every expert of the layer of `moe`, those of work captured until its launch.
    pub(crate) fn whole(&self, moe: &Moe) -> bool {
        let card = &self.state.cards[self.here];
        card.copies(moe.run.owner).count() == moe.routed.count()
            && (!card.gpu.is_capturing() || self.still(moe))
    }

    /// Whether the experts of `moe` stay where they are until the pass has run it.
    pub(super) fn still(&self, moe: &Moe) -> bool {
        (self.state.planned.as_ref()).is_none_or(|planned| planned.still(moe.run.owner))
    }

    /// Whether captured work picks by the table of `moe` as the plan's moves leave it: the table stays where it
    /// is as long as one expert does, those of a layer being alike.
    fn keeps_table(&self, moe: &Moe) -> bool {
        let moves =
            (self.state.planned.as_ref()).map_or(0, |planned| planned.moves_of(moe.run.owner));
        self.state.cards[self.here].copies(moe.run.owner).count() > moves
    }

    /// Has the tokens `pictured` of the pass routed as a picture's.
    pub fn show(&mut self, pictured: Pictured) {
        self.pictured = pictured;
    }

    /// Those of a picture among the last `tokens` tokens of the pass.
    fn pictured_last(&self, tokens: usize) -> Pictured {
        if self.pictured.is_empty() {
            return Pictured::NONE;
        }
        self.pictured.since(self.tokens - tokens)
    }

    /// The lane for rows to copy beside the experts: while copies fill a memory, the work's, instead
    /// of behind them.
    #[must_use]
    pub fn lane(&self) -> Lane {
        if self.state.cards.get(self.here).is_some_and(Card::filling) {
            Lane::Work
        } else {
            Lane::Copies
        }
    }

    /// Readies the layers of `moes` for the GPU to pick among their experts by itself, before the
    /// pass queues its first.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold what it picks by.
    pub fn ready<'m>(&mut self, moes: impl IntoIterator<Item = &'m Moe<'a>>) -> Result<(), GpuError>
    where
        'a: 'm,
    {
        let State { cards, planned, .. } = &mut *self.state;
        // A plan has the tables updated as it moves experts.
        let changed = planned
            .as_mut()
            .is_none_or(|planned| planned.take_changed());
        let card = &mut cards[self.here];
        for moe in moes {
            moe.router.bias_on(card.gpu)?;
            if changed {
                card.ready(moe.run.owner)?;
            }
        }
        Ok(())
    }

    /// Whether the work of the layer of `moe` for `tokens` tokens may be captured ahead: the host reads its
    /// routes and has its experts run where they then lie, or it picks them by a table and they stay where they
    /// are until the pass has run it, or the table is brought up to date before the work is launched. Where any
    /// that the table picks may move, the pass's card has a price for a run of that size, which a capture does
    /// not time, or the pass is to teach none.
    #[must_use]
    pub fn captures(&self, moe: &Moe, tokens: usize) -> bool {
        if !self.picks_here(moe, tokens) {
            return true;
        }
        let card = &self.state.cards[self.here];
        let timed = (card.table(moe.run.owner))
            .is_some_and(|table| card.prices(tokens, table.over(tokens, moe.router.used())));
        let unnoticed = self.state.moves == Moves::Unnoticed;
        (self.settled || timed || unnoticed) && (self.still(moe) || self.keeps_table(moe))
    }

    /// Whether the GPU picks among the experts of `moe` by itself for `tokens` tokens, by
    /// [`Held::start_picks`]: a layer readied, of a few tokens.
    #[must_use]
    pub fn picks_here(&self, moe: &Moe, tokens: usize) -> bool {
        let table = || self.state.cards[self.here].table(moe.run.owner).is_some();
        tokens <= STEP_TOKENS && table()
    }

    /// What the bonus that steers the picks of `moe`, if any, lifts in those that the card makes: the experts that cards
    /// run, where some run elsewhere.
    #[must_use]
    pub fn lifted(&self, moe: &Moe) -> Option<Lifted> {
        let bonus = moe.steering.bonus()?;
        let mut on = vec![false; moe.routed.count()];
        for card in &self.state.cards {
            for (on, copy) in on.iter_mut().zip(&card.copies(moe.run.owner).experts) {
                *on |= copy.is_some();
            }
        }
        let on_cards = on.iter().enumerate().filter(|(_, on)| **on);
        (!on.iter().all(|on| *on))
            .then(|| Lifted::of(bonus.0, on_cards.map(|(id, _)| ExpertId(id))))
    }

    /// Runs `picks`, which routes the few tokens of the layer of `moe` and starts their picks, and beside it `work`, what
    /// else of the layer waits for no routes: where the host waits for the routes, only once these are on their way.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and the closures' own errors.
    pub fn beside_picks<T>(
        &self,
        moe: &Moe<'a>,
        work: impl FnOnce() -> Result<T, GpuError>,
        picks: impl FnOnce() -> Result<Picking<'a>, GpuError>,
    ) -> Result<(T, Picking<'a>), GpuError> {
        let gpu = self.state.cards[self.here].gpu;
        if self.whole(moe) {
            return gpu.beside(work, picks);
        }
        let mut picking = picks()?;
        let value = match picking.sent.take() {
            Some(sent) => gpu.fork_from(sent, work)?.join()?,
            None => work()?,
        };
        self.sent.set(picking.foresees.take());
        Ok((value, picking))
    }

    /// Runs the picks `chosen`, their experts' ids and weights, of the tokens of `x` on the pass's
    /// card, without waiting for the host to know them; called within [`Held::beside_picks`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// Unless [`Held::picks_here`].
    pub fn start_picks(
        &self,
        moe: &Moe<'a>,
        x: Tokens,
        chosen: (&Slice<u32>, &Slice<f32>),
    ) -> Result<Picking<'a>, GpuError> {
        let card = &self.state.cards[self.here];
        moe.start_picks(card, x, chosen, !self.settled, self.whole(moe))
    }

    /// The weighted outputs of the picks of `picking` for the tokens of `x`, a row each in the routes' order: each place
    /// runs the picked experts it holds, and the sum of a token's experts off the pass's card is in
    /// the row of the first of them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn finish_picks(
        &mut self,
        moe: &Moe<'a>,
        picking: Picking<'a>,
        x: Tokens,
    ) -> Result<Buffer<f32>, GpuError> {
        self.keep_up()?;
        let tokens = x.len() / moe.width();
        debug_assert!(
            self.state.cards[self.here].table(moe.run.owner).is_some(),
            "a layer's experts stay while it runs"
        );
        let mut guessed = self.guessed.take().filter(|guessed| guessed.run == moe.run);
        let spread = Spread {
            running: self.running.take(),
            guessed: guessed.as_mut(),
            ..self.state.spread(self.here, moe.run)
        };
        let bytes = picking.bytes;
        let (products, known) = moe.finish_picks(picking, x, spread)?;
        let State {
            cards, guessing, ..
        } = &mut *self.state;
        if let Some((guessed, guessing)) = guessed.as_ref().zip(guessing.as_mut()) {
            guessing.learn(guessed, cards);
        }
        let (picked, host) = match &known {
            Known::Picked(picked, host) => (&picked[..], *host),
            Known::Later(_) | Known::Nothing => (&[][..], None),
        };
        if let Some(guessed) = guessed {
            self.spared(moe.run, &guessed, picked);
        }
        self.ran(moe.run, Some(bytes), picked, host);
        match known {
            Known::Picked(picked, host) => {
                if let Some((bytes, took)) = host {
                    self.state.steps.push(bytes, took);
                }
                #[cfg(feature = "glados-program")]
                self.tell_picked(moe.run, &picked);
                self.picked = Some((moe.run, tokens, picked));
            }
            Known::Later(ids) => self.later.push((moe.run, tokens, ids)),
            Known::Nothing => {}
        }
        Ok(products)
    }

    /// Whether the router of the layer of `moe` is asked before its turn what `tokens` tokens pick: where the host runs
    /// some of a step's experts there, which a card may run from copies, and steps gain by it.
    #[must_use]
    pub fn guesses(&self, moe: &Moe<'a>, tokens: usize) -> bool {
        let stepping = self.state.stepping.as_ref();
        let gains = stepping.map_or_else(|| self.state.added.guesses_pay(), |step| step.guesses);
        gains && self.picks_here(moe, tokens) && !self.whole(moe)
    }

    /// The point after the picks of the layer started last went to the host, where [`Held::beside_picks`] started them.
    pub(crate) fn picks_sent(&self) -> Option<ForkPoint<'a>> {
        self.sent.take()
    }

    /// Whether the experts of a step's layers are guessed two layers early as well, for links too slow for a layer's notice.
    #[must_use]
    pub fn guesses_early(&self) -> bool {
        self.state.guessing.as_ref().is_some_and(Guessing::early)
    }

    /// Sends the host what `foresee` gives, the picks of layers' routers before their turn, for [`Held::copy_guessed`]: from
    /// the point `sent` on, where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work, and the errors of `foresee`.
    pub(crate) fn beside_sent(
        &mut self,
        sent: Option<ForkPoint<'a>>,
        foresee: impl FnOnce() -> Result<Vec<Foreseen>, GpuError>,
    ) -> Result<(), GpuError> {
        let Card { gpu, kernels, .. } = &self.state.cards[self.here];
        // Read as the next layer begins, whose work waits for the graph's end anyway.
        let told = ToldBy::Graph;
        let guess = || {
            let guess = |of: Foreseen| {
                Ok(Guess {
                    run: of.run,
                    early: of.early,
                    tokens: of.weights.len() / of.used,
                    used: of.used,
                    ids: kernels.picks_and_rows(&of.ids, &of.weights, None, told)?,
                })
            };
            foresee()?
                .into_iter()
                .map(guess)
                .collect::<Result<Vec<_>, GpuError>>()
        };
        let guesses = match sent {
            Some(sent) => gpu.fork_from(sent, guess)?.join()?,
            None => guess()?,
        };
        self.guesses.extend(guesses);
        Ok(())
    }

    /// Copies to the cards the likeliest experts of the layer of `moe`, which begins, and of the one of `next` after it, that
    /// no card holds, by what their routers picked early.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot queue the copies.
    pub fn copy_guessed(&mut self, moe: &Moe<'a>, next: Option<&Moe<'a>>) -> Result<(), GpuError> {
        let (here, picks) = (self.here, &mut self.guesses);
        let State {
            cards, guessing, ..
        } = &mut *self.state;
        let Some(guessing) = guessing else {
            return Ok(());
        };
        let mut take = |of: &Moe, early: usize| {
            let at =
                (picks.iter()).position(|guess| guess.run == of.run && guess.early == early)?;
            Some(picks.swap_remove(at))
        };
        let mut guessed = self.early.take().filter(|guessed| guessed.run == moe.run);
        if let Some(guess) = take(moe, 1) {
            let begin = || guessing.begin((moe.run, guess.tokens), &moe.routed, cards.len());
            let guessed = guessed.get_or_insert_with(begin);
            guessing.copy(&guess, guessed, &moe.routed, cards, here)?;
        }
        if let Some(guessed) = &mut guessed {
            guessed.starts();
        }
        self.guessed = guessed;
        if let Some((next, guess)) = next.and_then(|next| Some((next, take(next, 2)?))) {
            let mut guessed = guessing.begin((next.run, guess.tokens), &next.routed, cards.len());
            guessing.copy(&guess, &mut guessed, &next.routed, cards, here)?;
            self.early = Some(guessed);
        }
        Ok(())
    }

    /// Has the copies ahead of the layer of `moe`, through which `tokens` tokens run, go over while
    /// the layer finished next waits for other places; [`Held::copy_ahead`] queues the rest.
    pub fn announce(&mut self, moe: &Moe<'a>, tokens: usize) {
        self.next = self.copies_ahead(tokens).then(|| moe.next());
    }

    /// Whether experts are copied ahead of a layer that `tokens` tokens run through: those of a prompt pick many,
    /// while a step's experts move by its plan.
    fn copies_ahead(&self, tokens: usize) -> bool {
        tokens > STEP_TOKENS && !self.settled
    }

    /// Queues copies of the hottest experts of `moe` that no card holds ahead of the layer, for the `tokens` of a
    /// prompt that run through it: those that likely save more than the layer waits for them, once a layer
    /// told. Asked for once the layer before is queued, as its own copies would otherwise wait behind these.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or queue them.
    pub fn copy_ahead(&mut self, moe: &Moe<'a>, tokens: usize) -> Result<(), GpuError> {
        let run = moe.run;
        if !self.copies_ahead(tokens) || self.ahead.iter().any(|&(ahead, ..)| ahead == run) {
            return Ok(());
        }
        let State {
            cards,
            loans,
            read_heats,
            watched,
            ..
        } = &mut *self.state;
        let (Some(streaming), _) = Loan::of_prompts(loans, self.here) else {
            return Ok(());
        };
        // TODO: copy ahead to the other cards too, whose links are as idle before the routes are known.
        let gpu = cards[self.here].gpu;
        let (Turns { memories, spare }, _) = streaming.of(self.tokens);
        let memory = &mut memories[run.row % 2];
        let begun = self.begun.take().filter(|ahead| ahead.run() == run);
        let mut ahead = if let Some(begun) = begun {
            begun
        } else {
            let hottest = Hottest {
                layer: moe.next(),
                cards,
                reads: read_heats,
                weight: read_heats.weight(),
                tokens,
                spare: spare.as_ref(),
            };
            hottest.laid(gpu, memory)?
        };
        ahead.rest(gpu, memory)?;
        ahead.tell(&mut cards[self.here].link)?;
        let (bytes, copies) = (ahead.bytes(), ahead.copies(gpu, memory));
        watched.count_ahead(self.here, run.owner, &moe.routed, &copies);
        self.ahead.push((run, copies, bytes));
        Ok(())
    }

    /// Runs the layer of `moe` for the tokens of `x`, routed by their rows `by`, all in memory, into
    /// `out`: on the pass's card and the places after it, or where no card is one, on the host.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn apply(
        &mut self,
        moe: &Moe<'a>,
        by: &[f32],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let Some(gpu) = self.state.cards.get(self.here).map(|card| card.gpu) else {
            let pictured = self.pictured_last(x.len() / moe.width());
            return moe.apply(by, x, out, &pictured, self.state.spread(self.here, moe.run));
        };
        let (by, x) = (gpu.upload(by)?, gpu.upload(x)?);
        let early = self.start(moe, (&by).into(), (&x).into())?;
        let sums = self.finish(moe, (&x).into(), early)?;
        out.copy_from_slice(&gpu.download(&sums)?);
        Ok(())
    }

    /// Launches `graph`, the work up to the routes of the layer of `moe` for `tokens` tokens, on the pass's card.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the work.
    pub(crate) fn launch(
        &mut self,
        moe: &Moe,
        tokens: usize,
        graph: &mut Graph,
    ) -> Result<(), GpuError> {
        // Ended before the launch, as its end gives all memory kept to the work queued next.
        self.running = None;
        let running = self.state.cards[self.here].gpu.launch(graph)?;
        let beside = !self.picks_here(moe, tokens) || !self.whole(moe);
        self.running = beside.then_some(running);
        Ok(())
    }

    /// Starts the layer of `moe` for the tokens of `x`, routed by their rows `by`, on the pass's card:
    /// all of its work that waits for no routes.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn start(&self, moe: &Moe, by: Tokens, x: Tokens) -> Result<Early<'a>, GpuError> {
        let pictured = self.pictured_last(x.len() / moe.width());
        let kernels = &self.state.cards[self.here].kernels;
        moe.start_on_gpu(kernels, by, x, self.whole(moe), &pictured)
    }

    /// The rest of the layer of `moe` after the work `early`, for the tokens of `x`: once the routes
    /// are known, each place runs the picked experts it holds. Gives the tokens' outputs on the
    /// pass's card. Learns from the layer before first, while the GPU does the work `early` queued.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn finish(
        &mut self,
        moe: &Moe<'a>,
        x: Tokens,
        early: Early,
    ) -> Result<Buffer<f32>, GpuError> {
        self.keep_up()?;
        let (run, tokens) = (moe.run, x.len() / moe.width());
        self.routed(tokens)?;
        let ahead = self.ahead.iter().position(|&(ahead, ..)| ahead == run);
        let ahead = ahead.map(|i| self.ahead.swap_remove(i));
        let (next, running) = (self.next.take(), self.running.take());
        let step = self.state.is_step(tokens);
        let ahead_of_it = self.copies_ahead(tokens);
        let State {
            cards,
            loans,
            heats,
            read_heats,
            host,
            steps,
            worth,
            reads,
            layers,
            again,
            disk,
            watched,
            ..
        } = &mut *self.state;
        let heats = &*heats;
        let (read_heats, weight) = (&*read_heats, read_heats.weight());
        let lent = if ahead_of_it { loans } else { &mut [][..] };
        let (streaming, beside) = Loan::of_prompts(lent, self.here);
        let (turns, routed) = streaming.map(|long| long.of(self.tokens)).unzip();
        let card = &cards[self.here];
        let copies = tokens > 1 && !self.settled && card.gpu.tracks();
        let mut over = Vec::new();
        let spread = Spread {
            cards,
            here: self.here,
            row: run.owner,
            ahead: ahead.as_ref().map(|(_, copies, _)| copies),
            routed: routed.flatten(),
            beside,
            costs: copies.then(|| Costs::of(&card.link, host)),
            running,
            watched: watched.counting().then_some(&mut over),
            disk: disk.as_mut().map(|disk| Fetch {
                disk,
                layers,
                cards,
                heats,
                run: run.row,
                again,
                worth,
                reads,
                next: next.as_ref().map(|next| next.run.owner),
                counts: watched.counts(),
            }),
            ..Spread::default()
        };
        let (own, gpu) = (ahead.as_ref().map(|&(.., own)| own), card.gpu);
        let begin = |told: Option<Told>| {
            let Turns { memories, spare } = turns?;
            if let Some((told, own)) = told.zip(own) {
                spare.get_or_insert_default().learn(told, own);
            }
            let layer = next?;
            Some(Handing {
                gpu,
                memory: &mut memories[layer.run.row % 2],
                hottest: Some(Hottest {
                    layer,
                    cards,
                    reads: read_heats,
                    weight,
                    tokens,
                    spare: spare.as_ref(),
                }),
                ahead: None,
            })
        };
        let finished = moe.finish_on_gpu(&card.kernels, x, early, spread, begin)?;
        let Finished {
            out, picked, timed, ..
        } = finished;
        learn_links(cards, self.here, timed.copies)?;
        let card = &mut cards[self.here];
        self.begun = finished.ahead;
        if let Some(begun) = &mut self.begun {
            begun.tell(&mut card.link)?;
        }
        card.learn()?;
        if let Some((bytes, took)) = timed.host {
            let prices = if step { steps } else { host };
            prices.push(bytes, took);
        }
        self.ran(run, None, &picked, timed.host);
        self.summed()?;
        #[cfg(feature = "glados-program")]
        self.tell_picked(run, &picked);
        for (c, ids) in over {
            (self.state.watched).count_copies(c, run.owner, &moe.routed, ids);
        }
        self.picked = Some((run, tokens, picked));
        Ok(out)
    }

    /// Notes in a timed read's layer that the routes of its `tokens` are known.
    fn routed(&mut self, tokens: usize) -> Result<(), GpuError> {
        if let Some(layer) = self.long.take() {
            let reached = self.state.cards[self.here].gpu.reached()?;
            self.long = Some(layer.routed(tokens, reached));
        }
        Ok(())
    }

    /// Notes in a timed read's layer that the outputs of its experts are summed.
    fn summed(&mut self) -> Result<(), GpuError> {
        if let Some(layer) = self.long.take() {
            let reached = self.state.cards[self.here].gpu.reached()?;
            self.long = Some(layer.summed(reached));
        }
        Ok(())
    }

    /// Counts for the step those of the `picked` experts of `run` that cards ran from copies `guessed`, as if the host had.
    fn spared(&mut self, run: Run, guessed: &Guessed, picked: &[Picked]) {
        let State {
            stepping, layers, ..
        } = &mut *self.state;
        let layer = layers[run.owner].as_ref().expect("a layer that joined");
        if let Some(step) = stepping.as_mut().filter(|_| self.way == Way::Plan) {
            for &Picked { expert, tokens, .. } in picked.iter().filter(|of| guessed.ran(of.expert))
            {
                let of = Loose {
                    id: expert,
                    tokens: tokens.0 as usize,
                    bytes: layer.needs(expert),
                };
                step.on_host.0 += of.on_host().0;
            }
        }
    }

    /// Tells the step's program which place ran each of the experts `picked` in `run`.
    #[cfg(feature = "glados-program")]
    fn tell_picked(&self, run: Run, picked: &[Picked]) {
        let runs = |id| {
            let mut cards = self.state.cards.iter();
            cards.position(|card| card.runs((run.owner, id)))
        };
        program::picked(run.row, picked.iter().map(|picked| picked.expert), runs);
    }

    /// Notes what ran the experts of `run`, for a page that watches and where that is to be timed: the host as `host` says, and each card the `picked` ones it holds, the pass's `here` bytes where told.
    fn ran(
        &mut self,
        run: Run,
        here: Option<Bytes>,
        picked: &[Picked],
        host: Option<(Bytes, Duration)>,
    ) {
        if self.way == Way::Plan
            && let Some((step, (bytes, _))) = self.state.stepping.as_mut().zip(host)
        {
            step.on_host.0 += bytes.0;
        }
        let timed = (self.turn.as_ref()).is_some_and(|turn| turn.times(Part::Layer(run.row)));
        if !timed && !self.state.watched.counting() {
            return;
        }
        let (state, tokens) = (&*self.state, self.tokens);
        let step = state.is_step(tokens);
        let over = gone_over::by_card(
            picked,
            state.cards.len(),
            self.here,
            here,
            |c, id| state.cards[c].runs((run.owner, id)),
            |id| state.needs((run.owner, id)),
        );
        let State { cards, watched, .. } = &mut *self.state;
        let takes = |c: usize, bytes| cards[c].takes(tokens, bytes);
        watched.count_ran(&over, host, (!step).then_some(&takes));
        let Some(turn) = self.turn.as_mut().filter(|_| timed) else {
            return;
        };
        let ran = Ran {
            host: host.map_or(Duration::ZERO, |(_, took)| took),
            cards: over
                .into_iter()
                .enumerate()
                .filter(|(_, bytes)| bytes.0 > 0)
                .collect(),
        };
        turn.ran(run.row, ran);
    }

    /// Goes on to the layer of `moe`, or past the last: a part that this pass times ends there, and the
    /// next that it is to time begins.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it.
    pub fn enter(&mut self, moe: Option<&Moe<'a>>) -> Result<(), GpuError> {
        if self.under_way().is_some() {
            self.timed()?;
        }
        let (row, way) = (moe.map(|moe| moe.run.row), self.way);
        #[cfg(feature = "glados-program")]
        if let Some(card) = self.state.cards.get(self.here) {
            program::queued(card.gpu);
        }
        self.count_entered(row);
        (self.state).by_plan(|planned, state| {
            if way == Way::Beside {
                planned.again(state, row)
            } else {
                planned.enter(state, row)
            }
        })?;
        #[cfg(feature = "glados-program")]
        if let Some(card) = self.state.cards.get(self.here) {
            if way != Way::Beside {
                program::enters(card.gpu, row);
            }
            program::queues(card.gpu);
        }
        let to = row.map_or(Part::Head, Part::Layer);
        if let Some(turn) = self.turn.as_mut().filter(|turn| turn.times(to)) {
            let gpu = self.state.cards[self.here].gpu;
            turn.begin(to, gpu.reached()?, self.state.waited());
        }
        if self.tokens >= PREFETCH_TOKENS
            && self.state.moves != Moves::Unnoticed
            && let Some(card) = self.state.cards.get(self.here)
        {
            let gpu = card.gpu;
            if let Some(layer) = self.long.take() {
                self.state.long.ended(layer, gpu.reached()?);
            }
            self.long = match row {
                Some(row) => Some(UnderWay::new(row, gpu.reached()?)),
                None => None,
            };
        }
        Ok(())
    }

    /// The part this pass is timing.
    fn under_way(&self) -> Option<Part> {
        self.turn.as_ref().and_then(Turn::under_way)
    }

    /// Ends the part this pass is timing.
    fn timed(&mut self) -> Result<(), GpuError> {
        if let Some(turn) = &mut self.turn {
            let end = self.state.cards[self.here].gpu.reached()?;
            let (tokens, read) = (TokenCount::of(self.tokens), self.state.waited());
            self.state.besides.ended(turn, tokens, end, read);
        }
        Ok(())
    }

    /// Learns from what the layer run last picked, and goes on with the moves that a plan, or else the
    /// pass's trades, have due; nothing is left of it until another layer is run.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot queue the copies.
    pub fn keep_up(&mut self) -> Result<(), GpuError> {
        let state = &mut *self.state;
        if let Some(disk) = &mut state.disk {
            for expert in mem::take(&mut disk.alone) {
                state.list(expert);
            }
        }
        if self.way != Way::Picks {
            if let Some((run, tokens, picked)) = self.picked.take() {
                state.learn(run, tokens, picked, true);
            }
            // A layer whole on the card ends within its capture, which takes in no copies.
            if state.cards[self.here].gpu.is_capturing() {
                return Ok(());
            }
            return state.by_plan(|planned, state| planned.poll(state).map(drop));
        }
        if mem::take(&mut self.trades) {
            state.choose_trades();
        }
        let Some((run, tokens, picked)) = self.picked.take() else {
            return Ok(());
        };
        if !state.filling() {
            let ran = run.row + 1 - self.rows.start;
            state.queue_trades(ran, self.rows.len())?;
        }
        state.learn(run, tokens, picked, false);
        Ok(())
    }

    /// Counts the picks of the layers that were still on their way, and learns from them.
    fn catch_up(&mut self) -> Result<(), GpuError> {
        for (run, tokens, ids) in mem::take(&mut self.later) {
            let ids = ids.values()?;
            let each = (ids.len() / tokens.max(1)).max(1);
            let mut ids: Vec<(u32, usize)> = (ids.iter().enumerate())
                .map(|(at, id)| (*id, at / each))
                .collect();
            ids.sort_unstable();
            let picked: Vec<Picked> = (ids.chunk_by(|a, b| a.0 == b.0))
                .map(|same| Picked {
                    expert: ExpertId(same[0].0 as usize),
                    tokens: Picks(u32::try_from(same.len()).expect("picks fit in u32")),
                    first: FirstTokens::of(same.iter().map(|pick| pick.1)),
                })
                .collect();
            #[cfg(feature = "glados-program")]
            self.tell_picked(run, &picked);
            for Picked { expert, tokens, .. } in &picked {
                let routed = &self.state.layer(run.owner).routed;
                routed.count_picks(*expert, *tokens, PickedIn::Steps);
            }
            self.state
                .learn(run, tokens, picked, self.way != Way::Picks);
        }
        Ok(())
    }

    /// Ends the pass: learns from its last layer, passes the experts each card leaves on to the next,
    /// and fills the slots of those that moved on to a card before. Tells a tracer of every card's
    /// work.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot queue the copies.
    pub fn end(mut self) -> Result<(), GpuError> {
        let step = self.state.is_step(self.tokens) && !self.state.looped_alone(&self.rows);
        if step {
            self.state.after_head = AfterHead::Stepped;
        }
        if self.under_way() == Some(Part::Head) {
            self.timed()?;
        }
        #[cfg(feature = "glados-program")]
        if let Some(card) = self.state.cards.get(self.here) {
            if self.way != Way::Beside {
                program::ends(card.gpu);
            }
            program::queued(card.gpu);
        }
        self.keep_up()?;
        self.catch_up()?;
        if self.way != Way::Picks {
            if self.way == Way::Beside {
                self.state
                    .by_plan(|planned, state| planned.again(state, None))?;
            } else {
                self.state.by_plan(ByPlan::end)?;
            }
            self.tell_watch(step);
            return self.report();
        }
        let retries = mem::take(&mut self.state.retries);
        let again = |c| {
            let here = retries.iter().filter(move |retry| retry.card == c);
            here.map(|retry| retry.expert)
        };
        let mut left = mem::take(&mut self.state.wanted);
        for card in 0..self.state.cards.len() {
            left.extend(again(card));
            left = self.state.take_in(card, left)?;
        }
        if mem::take(&mut self.state.vacated) {
            for card in 1..self.state.cards.len() {
                let hottest = self.state.refill(card);
                self.state.take_in(card, hottest)?;
            }
        }
        let State { cards, disk, .. } = &mut *self.state;
        let card = cards.get(self.here).filter(|_| self.tokens > 1);
        if let Some((disk, card)) = disk.as_mut().zip(card) {
            disk.queued = Some(Copied::queued(card.gpu)?);
        }
        self.tell_watch(step);
        self.report()
    }

    /// Learns what every card's runs took, and tells a tracer of its work.
    fn report(&mut self) -> Result<(), GpuError> {
        self.state.cards.iter_mut().try_for_each(|card| {
            card.learn()?;
            card.gpu.report()
        })
    }
}
