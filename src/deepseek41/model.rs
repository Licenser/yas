//! The DeepSeek-V4.1 model: runs a sequence's tokens through every block and gives each the
//! logits of the token after it.

pub mod draft;
mod later;
#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{
    self, Attention, GpuHandoff, Handoff, Memory, Vectors, key_bytes,
};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::engram::{self, Engram};
use crate::deepseek41::hyper::{HyperConnection, Mix, Step, collapse, expand_and_collapse};
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Columns, Kernels, PART_KEYS, PARTS_BYTES};
use crate::deepseek41::load::{LoadError, Loader, Sublayer};
use crate::deepseek41::model::later::Later;
use crate::deepseek41::moe::{
    Alone, Early, Expert, ExpertBonus, ExpertId, Home, Moe, MoveError, Picked, Picks, Prefetched,
    STEP_TOKENS, Spare, Streamed, prefetch_layers,
};
use crate::deepseek41::profile::Profile;
use crate::gguf::Gguf;
use crate::gpu::{
    Arena, Buffer, Bytes, CopyMemory, Download, Gpu, GpuError, Graph, Lane, Marker, SPAN_ALIGN,
    TokenFloats, Tokens,
};
use crate::matrix::{Matrix, Resident};
use crate::ngram::{Hashes, Lookback, NgramHash};
use crate::ops::rms_norm;
use crate::probes::{self, Refusal};
use crate::rows::RowKernels;
use crate::threads::crew;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Placed, Plan, Planned, Reading};
use cudarc::driver::CudaSlice;
use rayon::prelude::*;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// A DeepSeek-V4.1 model: the weights it multiplies read from its GGUF files once, into memory
/// or onto GPUs; its engram tables looked up in the files.
#[derive(Debug)]
pub struct Model<'a> {
    config: Config,
    embedding: Resident,
    blocks: Vec<Block<'a>>,
    norm: Vec<f32>,
    head: Weights<'a>,
    ngrams: Option<NgramHash>,
    /// What runs the blocks on the first GPU, when there is one.
    on_gpu: Option<OnGpu<'a>>,
    /// The most tokens a pass through the blocks takes.
    pass: usize,
    /// With a profile, each layer's experts hottest first.
    ranks: Option<Vec<Vec<ExpertId>>>,
    /// With a profile, every layer's experts hottest first, for the copies kept between long passes.
    hottest: Option<Vec<(usize, ExpertId)>>,
    /// With a profile, each layer's experts' shares of its picks, by which they are placed.
    shares: Option<Vec<Vec<f64>>>,
    /// The memory of the experts following profiles moved, kept between calls.
    following: Spare,
    /// The first GPU's experts' memory, within which following moves them.
    arena: Option<Arena>,
}

/// The kernels that keep each token's residual streams on a GPU between the blocks, and the
/// weights of the norms the streams collapse by there.
#[derive(Debug)]
struct OnGpu<'a> {
    kernels: Kernels<'a>,
    /// Per block, the attention's norm and the experts'.
    norms: Vec<[Buffer<f32>; 2]>,
    /// Per block, the norms and sinks inside attention.
    attention: Vec<Vectors>,
    /// The norm before the head.
    norm: Buffer<f32>,
    eps: f32,
    copies: Mutex<Copies<'a>>,
    /// Per block, its work up to its routes for a pass of a few tokens, captured.
    graphs: Mutex<Vec<Graph>>,
}

/// GPU memory for the streamed experts: those of a layer and of the layer after copied ahead,
/// taken in turn, and those a layer's routes pick of the others, which a layer copies only once
/// the layer before is done; between long passes, the copies kept in it and in memory `lent`, and
/// at all times those kept in `standing`.
#[derive(Debug)]
struct Copies<'a> {
    ahead: [CopyMemory; 2],
    routed: CopyMemory,
    lent: Option<Lent>,
    standing: CopyMemory,
    kept: Option<Kept<'a>>,
}

/// Room of long passes lent to kept copies.
#[derive(Debug)]
struct Lent {
    memory: CopyMemory,
    /// The most tokens a sequence holds beside it.
    beside: usize,
}

impl Copies<'_> {
    /// Lets go of the copies kept in the memory of long passes, and gives `gpu` the memory lent to
    /// them back.
    fn let_go(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        if let Some(kept) = &mut self.kept {
            kept.leave();
        }
        match self.lent.take() {
            Some(lent) => {
                drop(lent);
                gpu.take_back()
            }
            None => Ok(()),
        }
    }

    /// Lets go of the copies kept in the memory of long passes where a sequence that holds `tokens`
    /// needs the memory lent to them.
    fn make_room(&mut self, gpu: &Gpu, tokens: usize) -> Result<(), GpuError> {
        match &self.lent {
            Some(lent) if lent.beside < tokens => self.let_go(gpu),
            _ => Ok(()),
        }
    }
}

/// Copies of the hottest streamed experts: those in standing memory, which every pass runs from,
/// and those in the memory a long pass copies into, which the short passes run from until the next
/// long one; hotter experts that miss take the places of the coldest.
#[derive(Debug)]
struct Kept<'a> {
    /// Each layer's copies in use.
    layers: Vec<Prefetched<'a>>,
    /// Whether the memory of long passes holds copies.
    filled: bool,
    heats: Heats,
    wanted: Vec<Wanted>,
    arriving: Vec<Arriving<'a>>,
    /// The trades of the running pass to come, the last first, out of how many.
    trades: (Vec<Trade>, usize),
    returning: Vec<Returning>,
    /// The experts the running pass missed that got no place, and those that lost theirs.
    left: Vec<(usize, ExpertId)>,
    /// The GPUs after this one, in turn, which keep the hottest of those.
    later: Vec<Later<'a>>,
}

/// An expert the running pass missed that may take a kept copy's place.
#[derive(Debug)]
struct Wanted {
    expert: (usize, ExpertId),
    /// The sizes of its matrices.
    sizes: [Bytes; 3],
    heat: Heat,
}

/// The most experts on their way over kept copies that a pass of several tokens adds to: more hold
/// up the GPU's other copies for longer than they save.
const MOST_ARRIVING: usize = 16;

/// Copies of experts on their way, over kept copies' places or to fill a memory.
#[derive(Debug)]
struct Arriving<'a> {
    copies: Vec<((usize, ExpertId), Expert<'a>)>,
    fills: bool,
    /// Reached once the copies are done.
    copied: Marker,
}

/// A copy to go back to memory, over that of a hotter expert of its layer, whose copy stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Trade {
    layer: usize,
    back: ExpertId,
    from: ExpertId,
}

/// An expert on its way back to memory.
#[derive(Debug)]
struct Returning {
    expert: (usize, ExpertId),
    home: Home,
    /// Reached once it is there.
    copied: Marker,
}

impl<'a> Kept<'a> {
    /// No copies yet, of experts as hot as `heats`, and those `later` GPUs keep.
    fn new(heats: Heats, later: Vec<Later<'a>>) -> Self {
        let layers = heats.experts.iter();
        Self {
            layers: layers.map(|layer| Prefetched::none(layer.len())).collect(),
            filled: false,
            heats,
            wanted: Vec::new(),
            arriving: Vec::new(),
            trades: (Vec::new(), 0),
            returning: Vec::new(),
            left: Vec::new(),
            later,
        }
    }

    /// Holds `alone`, an expert of layer `layer`, through every pass.
    fn hold(&mut self, layer: usize, alone: Alone<'a>) {
        let Alone { id, copy, sizes } = alone;
        self.layers[layer].put(id, copy);
        self.heats.start((layer, id), sizes, true, Backed::No);
        self.heats.arrived((layer, id));
    }

    /// Starts a pass of a few tokens through `blocks`.
    fn next(&mut self, blocks: &[Block<'a>]) -> Result<(), GpuError> {
        self.heats.next();
        self.wanted.clear();
        self.left.clear();
        self.arrive()?;
        for later in &mut self.later {
            later.arrive(blocks)?;
        }
        self.settle(blocks)
    }

    /// The pass's upkeep once the first `ran` of `blocks` ran its `tokens` tokens, the last of them
    /// with the experts they `picked`.
    fn keep_up(
        &mut self,
        gpu: &'a Gpu,
        blocks: &[Block<'a>],
        ran: usize,
        tokens: usize,
        picked: &[Picked],
    ) -> Result<(), GpuError> {
        if let Some(layer) = ran.checked_sub(1) {
            return self.learn(gpu, blocks, layer, tokens, picked);
        }
        self.choose_trades();
        Ok(())
    }

    /// Chooses trades by the heats, once the last ones are done and no copies fill a memory.
    fn choose_trades(&mut self) {
        if self.trades.0.is_empty() && !self.filling() {
            let trades = self.heats.trades();
            self.trades = (trades, 0);
            self.trades.1 = self.trades.0.len();
        }
    }

    /// Makes the memory of the experts back there by now theirs.
    fn settle(&mut self, blocks: &[Block]) -> Result<(), GpuError> {
        let mut waiting = Vec::new();
        for returning in mem::take(&mut self.returning) {
            if returning.copied.reached()? {
                let (layer, id) = returning.expert;
                blocks[layer].moe.settle(id, returning.home);
                self.heats.returned((layer, id));
            } else {
                waiting.push(returning);
            }
        }
        self.returning = waiting;
        Ok(())
    }

    /// Queues layer `layer`'s share of the pass's trades, which hold up fewer of the GPU's other
    /// copies spread over `blocks` than at once.
    fn trade(&mut self, gpu: &Gpu, blocks: &[Block], layer: usize) -> Result<(), GpuError> {
        let (trades, count) = &mut self.trades;
        let left = *count - (*count * (layer + 1)).div_ceil(blocks.len());
        while trades.len() > left
            && let Some(Trade { layer, back, from }) = trades.pop()
        {
            for later in &self.later {
                later.wait_for((layer, from))?;
            }
            let copy = (self.layers[layer].get(back)).expect("a kept copy");
            // SAFETY: the copy of `from` is in use, so done, and that of `back` stays until it is
            // in memory.
            let home = unsafe { blocks[layer].moe.copy_home(gpu, copy, from) }?;
            self.returning.push(Returning {
                expert: (layer, back),
                home,
                copied: gpu.mark_copies()?,
            });
            probes::expert_back(layer, back.0, from.0);
        }
        Ok(())
    }

    /// Puts the copies that are done in use.
    fn arrive(&mut self) -> Result<(), GpuError> {
        let mut waiting = Vec::new();
        for arriving in mem::take(&mut self.arriving) {
            if !arriving.copied.reached()? {
                waiting.push(arriving);
                continue;
            }
            for (expert, copy) in arriving.copies {
                self.layers[expert.0].put(expert.1, copy);
                self.heats.arrived(expert);
            }
        }
        self.arriving = waiting;
        Ok(())
    }

    /// Whether copies that fill a memory are on their way, which later copies would wait behind.
    fn filling(&self) -> bool {
        self.arriving.iter().any(|arriving| arriving.fills)
    }

    /// The lane the engrams' rows take: while copies fill a memory, the work's, instead of behind
    /// them.
    fn lane(&self) -> Lane {
        if self.filling() {
            Lane::Work
        } else {
            Lane::Copies
        }
    }

    /// Lets go of the copies in the memory of long passes.
    fn leave(&mut self) {
        self.filled = false;
        self.heats.leave();
        for (layer, copies) in self.layers.iter_mut().enumerate() {
            copies.retain(|id| self.heats.holds((layer, id)));
        }
        for arriving in &mut self.arriving {
            (arriving.copies).retain(|&(expert, _)| self.heats.holds(expert));
        }
        self.arriving.retain(|arriving| !arriving.copies.is_empty());
    }

    /// Takes in what layer `layer` of `blocks` `picked` in a pass of `tokens`. Those that missed go
    /// over colder kept copies, a single token's, which are few, while the next layers run, several
    /// tokens' after the last layer.
    fn learn(
        &mut self,
        gpu: &'a Gpu,
        blocks: &[Block<'a>],
        layer: usize,
        tokens: usize,
        picked: &[Picked],
    ) -> Result<(), GpuError> {
        let filling = self.filling();
        if !filling {
            self.trade(gpu, blocks, layer)?;
        }
        for &Picked { expert, tokens } in picked {
            let sizes = blocks[layer].moe.streamed_sizes(gpu, expert);
            let expert = (layer, expert);
            let Some(heat) = self.heats.picked(expert, tokens).filter(|_| !filling) else {
                continue;
            };
            match sizes {
                Some(sizes) => self.wanted.push(Wanted {
                    expert,
                    sizes,
                    heat,
                }),
                None => self.left.push(expert),
            }
        }
        let last = layer + 1 == blocks.len();
        match tokens {
            1 => self.promote(gpu, blocks, usize::MAX)?,
            _ if last => self.promote(gpu, blocks, MOST_ARRIVING)?,
            _ => {}
        }
        if last {
            self.pass_on(gpu, blocks)?;
        }
        Ok(())
    }

    /// Passes the experts of `blocks` without a place on `gpu` on to the later GPUs in turn, each
    /// of which keeps the hottest.
    fn pass_on(&mut self, gpu: &Gpu, blocks: &[Block<'a>]) -> Result<(), GpuError> {
        let heats = &self.heats;
        let here = |(layer, id): (usize, ExpertId)| {
            heats.holds((layer, id)) || blocks[layer].moe.is_on(gpu, id)
        };
        let mut left = mem::take(&mut self.left);
        left.retain(|&expert| !here(expert));
        for later in &mut self.later {
            let this = later.gpu();
            let before = |(layer, id): (usize, ExpertId)| {
                let cached = blocks[layer].moe.cached_on(id);
                here((layer, id)) || cached.is_some_and(|gpu| !std::ptr::eq(gpu, this))
            };
            left = later.take_in(blocks, heats, before, left)?;
        }
        Ok(())
    }

    /// Copies the experts of `blocks` wanted so far, the hottest first, over the coldest kept
    /// copies of their sizes, where those are colder, until `most` are on their way.
    fn promote(&mut self, gpu: &'a Gpu, blocks: &[Block], most: usize) -> Result<(), GpuError> {
        let arriving: usize = self.arriving.iter().map(|a| a.copies.len()).sum();
        let mut wanted = mem::take(&mut self.wanted);
        wanted.sort_by_key(|wanted| Reverse(wanted.heat));
        let mut copies = Vec::new();
        for (tried, &Wanted { expert, sizes, .. }) in wanted.iter().enumerate() {
            if arriving + copies.len() >= most {
                probes::experts_refused(wanted.len() - tried, || Refusal::Full);
                (self.left).extend(wanted[tried..].iter().map(|wanted| wanted.expert));
                break;
            }
            let Some(place) = self.heats.place(expert, sizes) else {
                probes::experts_refused(1, || self.heats.refusal(expert, sizes));
                self.left.push(expert);
                continue;
            };
            probes::expert_placed(expert.0, expert.1.0, place.0, place.1.0);
            self.left.push(place);
            let old = self.layers[place.0].take(place.1).expect("a kept copy");
            let moe = &blocks[expert.0].moe;
            copies.push((expert, moe.copy_over(gpu, expert.1, old)?));
        }
        if !copies.is_empty() {
            (self.arriving).push(Arriving {
                copied: gpu.mark_copies()?,
                copies,
                fills: false,
            });
        }
        Ok(())
    }
}

/// Passes of a few tokens over which the weight of an expert's picks halves.
const HALVED_OVER: f64 = 32.0;

/// The weight of an expert's picks, the later ones weighing more: its logarithm to base 2, as if
/// weighed in pass 0, so heats noted in different passes compare.
#[derive(Clone, Copy, Debug)]
struct Heat(f64);

impl Ord for Heat {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Heat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Heat {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Heat {}

impl Heat {
    /// Colder than any expert's.
    const NONE: Self = Self(f64::NEG_INFINITY);

    /// That of an expert with `picks` in every pass before pass 0.
    fn steady(picks: f64) -> Self {
        Self((picks / (1.0 - (-1.0 / HALVED_OVER).exp2())).log2())
    }

    /// This heat with the picks of `tokens` tokens in `pass` added.
    fn picked(self, tokens: Picks, pass: u32) -> Self {
        let halvings = f64::from(pass) / HALVED_OVER;
        Self(((self.0 - halvings).exp2() + f64::from(tokens.0)).log2() + halvings)
    }
}

/// A kept copy: the sizes of its matrices, whether it stays through long passes, whether it is
/// still on its way, and whether memory holds its expert too.
#[derive(Clone, Copy, Debug)]
struct Copied {
    sizes: [Bytes; 3],
    stays: bool,
    arriving: bool,
    backed: Backed,
}

impl Copied {
    /// Whether its expert may give its place in memory to another.
    fn gives(self) -> bool {
        self.stays && !self.arriving && self.backed == Backed::Yes
    }
}

/// Whether memory holds a kept copy's expert too, so that another may take the copy's place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backed {
    Yes,
    /// A [`Trade`] takes it there.
    Soon,
    No,
}

/// The coldest copies of a size that memory is to hold too: as many as a pass replaces.
const READY: usize = MOST_ARRIVING;

/// An expert's heat, and its kept copy, if any.
#[derive(Debug)]
struct Noted {
    heat: Heat,
    copy: Option<Copied>,
}

/// The heat of each layer's experts as of the running pass of a few tokens, and the kept copies.
#[derive(Debug)]
struct Heats {
    pass: u32,
    experts: Vec<Vec<Noted>>,
    /// The copies in use, by the sizes of their matrices. Between restarts a heat only grows.
    coldest: BTreeMap<[Bytes; 3], Coldest>,
}

/// Copies in use of one size, by a heat each had: those whose experts memory holds too, and those
/// it does not hold.
#[derive(Debug, Default)]
struct Coldest {
    backed: BTreeSet<(Heat, (usize, ExpertId))>,
    alone: BTreeSet<(Heat, (usize, ExpertId))>,
}

impl Coldest {
    /// Lists the copy of `expert`, unless it is on its way back to memory.
    fn list(&mut self, heat: Heat, expert: (usize, ExpertId), backed: Backed) {
        match backed {
            Backed::Yes => self.backed.insert((heat, expert)),
            Backed::No => self.alone.insert((heat, expert)),
            Backed::Soon => false,
        };
    }
}

/// Takes the first of `coldest` by the heats `experts` have by now; those whose copies are not in
/// use or not `backed` so leave the list.
fn take_coldest(
    coldest: &mut BTreeSet<(Heat, (usize, ExpertId))>,
    experts: &[Vec<Noted>],
    backed: Backed,
) -> Option<(Heat, (usize, ExpertId))> {
    loop {
        let (had, expert) = coldest.pop_first()?;
        let Noted { heat, copy } = &experts[expert.0][expert.1.0];
        if !copy.is_some_and(|copy| !copy.arriving && copy.backed == backed) {
            continue;
        }
        if *heat <= had {
            return Some((had, expert));
        }
        coldest.insert((*heat, expert));
    }
}

impl Heats {
    /// For layers whose experts got `shares` of the picks so far, `each` by a token, without
    /// copies.
    fn new(shares: &[Vec<f64>], each: Picks) -> Self {
        let cold = |_: &f64| Noted {
            heat: Heat::NONE,
            copy: None,
        };
        let mut heats = Self {
            pass: 0,
            experts: (shares.iter())
                .map(|layer| layer.iter().map(cold).collect())
                .collect(),
            coldest: BTreeMap::new(),
        };
        heats.restart(shares, each);
        heats
    }

    /// Takes the heats from `shares` again, as [`Heats::new`], and keeps the copies.
    fn restart(&mut self, shares: &[Vec<f64>], each: Picks) {
        self.pass = 0;
        self.coldest.clear();
        for (layer, (experts, shares)) in self.experts.iter_mut().zip(shares).enumerate() {
            for (id, (noted, share)) in experts.iter_mut().zip(shares).enumerate() {
                noted.heat = Heat::steady(share * f64::from(each.0));
                if let Some(copy) = noted.copy.filter(|copy| !copy.arriving) {
                    let coldest = self.coldest.entry(copy.sizes).or_default();
                    coldest.list(noted.heat, (layer, ExpertId(id)), copy.backed);
                }
            }
        }
    }

    fn of(&mut self, (layer, expert): (usize, ExpertId)) -> &mut Noted {
        &mut self.experts[layer][expert.0]
    }

    /// How hot `expert` is.
    fn heat(&self, (layer, expert): (usize, ExpertId)) -> Heat {
        self.experts[layer][expert.0].heat
    }

    /// Whether a copy of `expert` is kept or on its way.
    fn holds(&self, (layer, expert): (usize, ExpertId)) -> bool {
        self.experts[layer][expert.0].copy.is_some()
    }

    /// Starts the next pass.
    fn next(&mut self) {
        self.pass += 1;
    }

    /// Notes the picks of `expert` by `tokens` tokens of the pass; gives its heat when no copy of
    /// it is kept.
    fn picked(&mut self, expert: (usize, ExpertId), tokens: Picks) -> Option<Heat> {
        let pass = self.pass;
        let noted = self.of(expert);
        noted.heat = noted.heat.picked(tokens, pass);
        noted.copy.is_none().then_some(noted.heat)
    }

    /// Notes a copy of `expert`, of matrices of `sizes`, on its way to a place of its own, which
    /// `stays` through long passes or not, its expert `backed` by memory or not.
    fn start(&mut self, expert: (usize, ExpertId), sizes: [Bytes; 3], stays: bool, backed: Backed) {
        self.of(expert).copy = Some(Copied {
            sizes,
            stays,
            arriving: true,
            backed,
        });
    }

    /// Notes that memory holds the expert of the kept copy of `expert` again.
    fn returned(&mut self, expert: (usize, ExpertId)) {
        let copy = self.of(expert).copy.as_mut();
        copy.expect("a kept copy").backed = Backed::Yes;
        self.list(expert);
    }

    /// Lists the copy of `expert`, in use, by its heat.
    fn list(&mut self, expert: (usize, ExpertId)) {
        let &Noted { heat, copy } = &self.experts[expert.0][expert.1.0];
        let copy = copy.expect("a kept copy");
        let coldest = self.coldest.entry(copy.sizes).or_default();
        coldest.list(heat, expert, copy.backed);
    }

    /// Gives `expert`, of matrices of `sizes`, the place of the coldest copy of those sizes in use
    /// that memory holds too, which it lets go of; none where that is as hot.
    fn place(&mut self, expert: (usize, ExpertId), sizes: [Bytes; 3]) -> Option<(usize, ExpertId)> {
        let wanted = self.of(expert).heat;
        let backed = &mut self.coldest.get_mut(&sizes)?.backed;
        let (heat, place) = take_coldest(backed, &self.experts, Backed::Yes)?;
        if heat >= wanted {
            backed.insert((heat, place));
            return None;
        }
        let left = self.of(place).copy.take().expect("a kept copy");
        self.start(expert, sizes, left.stays, Backed::Yes);
        Some(place)
    }

    /// Why [`Heats::place`] gave `expert`, of matrices of `sizes`, no place.
    fn refusal(&self, expert: (usize, ExpertId), sizes: [Bytes; 3]) -> Refusal {
        let noted = |(layer, id): (usize, ExpertId)| &self.experts[layer][id.0];
        let wanted = noted(expert).heat;
        let colder = self
            .coldest
            .get(&sizes)
            .is_some_and(|Coldest { alone, .. }| {
                (alone.iter().take_while(|(had, _)| *had < wanted))
                    .map(|&(_, copy)| noted(copy))
                    .any(|copy| copy.copy.is_some() && copy.heat < wanted)
            });
        if colder {
            Refusal::Alone
        } else {
            Refusal::Hotter
        }
    }

    /// The trades that bring back to memory those of the [`READY`] coldest copies of each size that
    /// it does not hold, each for the hottest expert of its layer that stays and that memory holds,
    /// where that is hotter.
    fn trades(&mut self) -> Vec<Trade> {
        let mut trades = Vec::new();
        for Coldest { backed, alone } in self.coldest.values_mut() {
            let experts = &mut self.experts;
            let held: Vec<_> = (0..READY)
                .map_while(|_| take_coldest(backed, experts, Backed::Yes))
                .collect();
            let next: Vec<_> = (0..READY)
                .map_while(|_| take_coldest(alone, experts, Backed::No))
                .collect();
            for (before, &(heat, (layer, back))) in next.iter().enumerate() {
                let colder = held.iter().take_while(|(held, _)| *held < heat).count();
                let hotter = || {
                    (experts[layer].iter().enumerate())
                        .filter(|(_, noted)| noted.heat > heat)
                        .filter(|(_, noted)| noted.copy.is_some_and(Copied::gives))
                        .max_by_key(|(_, noted)| noted.heat)
                        .map(|(id, noted)| (ExpertId(id), noted.heat))
                };
                let leaves_soon = before + colder < READY;
                let Some((from, hot)) = leaves_soon.then(hotter).flatten() else {
                    alone.insert((heat, (layer, back)));
                    continue;
                };
                for (id, backed) in [(back, Backed::Soon), (from, Backed::No)] {
                    let copy = experts[layer][id.0].copy.as_mut();
                    copy.expect("a kept copy").backed = backed;
                }
                alone.insert((hot, (layer, from)));
                trades.push(Trade { layer, back, from });
            }
            backed.extend(held);
        }
        trades
    }

    /// Puts the copy of `expert` in use.
    fn arrived(&mut self, expert: (usize, ExpertId)) {
        let copy = self.of(expert).copy.as_mut();
        copy.expect("a copy on its way").arriving = false;
        self.list(expert);
    }

    /// Lets go of the copies that do not stay through long passes; [`Heats::restart`] comes before
    /// the next [`Heats::place`].
    fn leave(&mut self) {
        for noted in self.experts.iter_mut().flatten() {
            noted.copy.take_if(|copy| !copy.stays);
        }
    }
}

/// Of `hottest`, each layer's expert by its share of the picks, hottest first, those `bytes` gives
/// a size for, in turn into memories of `rooms` bytes: each takes the next while it fits.
fn kept(
    hottest: &[(usize, ExpertId)],
    bytes: impl Fn(usize, ExpertId) -> Option<Bytes>,
    rooms: &[Bytes],
) -> Vec<Vec<(usize, ExpertId)>> {
    let mut streaming = (hottest.iter())
        .filter_map(|&(layer, id)| Some(((layer, id), bytes(layer, id)?.0)))
        .peekable();
    let fill = |room: &Bytes| {
        let mut left = room.0;
        let mut memory = Vec::new();
        while let Some(&(expert, size)) = streaming.peek()
            && size <= left
        {
            left -= size;
            memory.push(expert);
            streaming.next();
        }
        memory
    };
    rooms.iter().map(fill).collect()
}

/// Where block `i`'s streamed experts come from: those `prefetched` for it and those `kept`, the
/// others copied into `routed`; else the `kept`.
fn streamed<'p, 'g>(
    prefetched: Option<&'p Prefetched<'g>>,
    routed: &'p mut CopyMemory,
    kept: Option<&'p Kept<'g>>,
    i: usize,
) -> Option<Streamed<'p, 'g>> {
    let kept = kept.map(|kept| &kept.layers[i]);
    match (prefetched, kept) {
        (Some(ahead), kept) => Some(Streamed {
            ahead,
            kept,
            routed: Some(routed),
        }),
        (None, Some(kept)) => Some(Streamed {
            ahead: kept,
            kept: None,
            routed: None,
        }),
        (None, None) => None,
    }
}

/// Each of `layers` layers' shares of its picks by `profile`, for its `experts` experts.
fn shares(profile: &Profile, layers: usize, experts: usize) -> Vec<Vec<f64>> {
    let layer = |layer| {
        (0..experts)
            .map(|e| profile.share(layer, ExpertId(e)))
            .collect()
    };
    (0..layers).map(layer).collect()
}

/// Every layer's experts, hottest first by their share of their layer's picks in `shares`.
fn hottest(shares: &[Vec<f64>]) -> Vec<(usize, ExpertId)> {
    let mut all: Vec<(usize, ExpertId)> = (shares.iter().enumerate())
        .flat_map(|(layer, shares)| (0..shares.len()).map(move |e| (layer, ExpertId(e))))
        .collect();
    all.sort_by(|a, b| shares[b.0][b.1.0].total_cmp(&shares[a.0][a.1.0]));
    all
}

impl<'a> OnGpu<'a> {
    /// The kernels on `gpu`, the norms of `blocks` and the head's `norm` copied to it, and buffers
    /// for the streamed experts: two of `bytes[0]` for those copied ahead, one of `bytes[1]` for
    /// those copied after routing.
    fn new(
        gpu: &'a Gpu,
        blocks: &[Block],
        norm: &[f32],
        eps: f32,
        bytes: [usize; 2],
    ) -> Result<Self, GpuError> {
        let norms = (blocks.iter())
            .map(|b| Ok([gpu.upload(&b.attention_norm)?, gpu.upload(&b.moe_norm)?]))
            .collect::<Result<_, GpuError>>()?;
        let attention = (blocks.iter())
            .map(|b| b.attention.vectors(gpu))
            .collect::<Result<_, GpuError>>()?;
        Ok(Self {
            kernels: Kernels::new(gpu)?,
            norms,
            attention,
            norm: gpu.upload(norm)?,
            eps,
            copies: Mutex::new(Copies {
                ahead: [
                    CopyMemory::new(gpu, bytes[0])?,
                    CopyMemory::new(gpu, bytes[0])?,
                ],
                routed: CopyMemory::new(gpu, bytes[1])?,
                lent: None,
                standing: CopyMemory::default(),
                kept: None,
            }),
            graphs: Mutex::new(blocks.iter().map(|_| Graph::default()).collect()),
        })
    }

    /// Keeps copies of experts as hot as `heats`, those in `standing` bytes through every pass, and
    /// on the GPUs `after` this one those the load put there at first. Where copies stay through
    /// every pass, the experts of `blocks` on the GPU become such as well; `mapped` is every
    /// expert's matrices in the model's file, layer by layer.
    fn keep(
        &mut self,
        heats: Heats,
        standing: Bytes,
        after: &'a [Gpu],
        blocks: &mut [Block<'a>],
        mapped: &[[Matrix<'a>; 3]],
    ) -> Result<(), GpuError> {
        let gpu = self.kernels.gpu;
        let copies = (self.copies.get_mut()).unwrap_or_else(PoisonError::into_inner);
        copies.standing = CopyMemory::new(gpu, standing.0)?;
        let later = after.iter().map(|gpu| Later::new(gpu, blocks)).collect();
        let mut kept = Kept::new(heats, later);
        if standing > Bytes(0) {
            let layers = mapped.chunks(mapped.len() / blocks.len());
            for (layer, (block, mapped)) in blocks.iter_mut().zip(layers).enumerate() {
                for alone in block.moe.hand_over(gpu, mapped) {
                    kept.hold(layer, alone);
                }
            }
        }
        copies.kept = Some(kept);
        Ok(())
    }
}

/// A sublayer's output, while it is still to be added to the streams, and its coefficients.
struct Pending {
    output: Option<Buffer<f32>>,
    coefficients: Buffer<f32>,
}

impl Pending {
    /// Adds the output, when it is still to be added, to `streams`; the next block reads them as
    /// they are then. `norm` is the next block's attention norm.
    fn add(
        &mut self,
        kernels: &Kernels,
        streams: &mut CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<(), GpuError> {
        if let Some(output) = self.output.take() {
            let c = &self.coefficients;
            expand_and_collapse(kernels, Some(&output), streams, c, norm, eps)?;
        }
        Ok(())
    }

    /// Without its first `skip` tokens, of `dim` values each.
    fn without_first(self, gpu: &Gpu, skip: usize, dim: usize) -> Result<Self, GpuError> {
        Ok(Self {
            output: (self.output.map(|o| gpu.suffix(&o, skip * dim))).transpose()?,
            coefficients: gpu.suffix(&self.coefficients, skip * COEFFICIENTS)?,
        })
    }
}

/// What a forward hands out for its last `tokens` tokens: each of `layers`' input after its
/// engram, averaged over the copies of the token's stream, as the `DSpark` stages read them; and
/// the compressed positions each of `picks` attended to, as the `DFly2` stages read them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Taps<'t> {
    pub layers: &'t [usize],
    pub picks: &'t [usize],
    pub tokens: usize,
}

/// What a tapped forward gives.
#[derive(Debug)]
pub struct Tapped {
    /// The logits after the tokens asked for, a row of [`Model::vocab`] values a token.
    pub logits: Vec<f32>,
    /// The rows the head read for those logits: the streams collapsed and normalized.
    pub normed: Vec<f32>,
    /// The tapped tokens' inputs, the layers' one after another: a row of `layers × dim` a token.
    pub hidden: Vec<f32>,
    /// The tapped tokens' picks: a list a layer of [`Taps::picks`], a token after another.
    pub picks: Vec<Vec<Vec<usize>>>,
}

/// A pass's taps as it runs: the streams of its tapped tokens at each tapped layer, and their
/// picks at each layer whose picks it hands out.
struct Tapping<'t> {
    taps: Taps<'t>,
    streams: Vec<Option<Vec<f32>>>,
    on_gpu: Vec<(usize, Buffer<f32>)>,
    picks: Vec<Option<Vec<Vec<usize>>>>,
}

impl<'t> Tapping<'t> {
    /// `taps` for a pass whose last `tokens` they take.
    fn new(taps: Taps<'t>, tokens: usize) -> Self {
        Self {
            taps: Taps { tokens, ..taps },
            streams: taps.layers.iter().map(|_| None).collect(),
            on_gpu: Vec::new(),
            picks: taps.picks.iter().map(|_| None).collect(),
        }
    }

    /// Whether the pass taps nothing.
    const fn is_empty(&self) -> bool {
        self.taps.tokens == 0 || (self.taps.layers.is_empty() && self.taps.picks.is_empty())
    }

    /// Which of the taps reads `layer`'s input, when one does.
    fn of(&self, layer: usize) -> Option<usize> {
        let tapped = (!self.is_empty()).then_some(self.taps.layers)?;
        tapped.iter().position(|tapped| *tapped == layer)
    }

    /// The layers whose inputs the pass taps.
    fn layers(&self) -> &'t [usize] {
        if self.is_empty() {
            &[]
        } else {
            self.taps.layers
        }
    }

    /// Whether the pass hands out no picks.
    const fn picks_none(&self) -> bool {
        self.is_empty() || self.taps.picks.is_empty()
    }

    /// Which of the taps hands out `layer`'s picks, when one does.
    fn picks_of(&self, layer: usize) -> Option<usize> {
        let tapped = (!self.is_empty()).then_some(self.taps.picks)?;
        tapped.iter().position(|tapped| *tapped == layer)
    }

    /// Takes tap `tap`'s picks from a list a token of the pass.
    fn take_picks(&mut self, tap: usize, picks: &[Vec<usize>]) {
        let taken = self.taps.tokens;
        assert!(taken <= picks.len(), "the layer runs the tapped tokens");
        self.picks[tap] = Some(picks[picks.len() - taken..].to_vec());
    }

    /// The tapped tokens' picks, a list a layer of `picks` for each token.
    fn token_picks(&mut self) -> Vec<Vec<Vec<usize>>> {
        let layers: Vec<Vec<Vec<usize>>> = (self.picks.iter_mut())
            .map(|p| p.take().expect("each layer whose picks are tapped runs"))
            .collect();
        (0..self.taps.tokens)
            .map(|token| layers.iter().map(|layer| layer[token].clone()).collect())
            .collect()
    }

    /// Takes tap `tap` from the tokens' streams, `width` values a token.
    fn take(&mut self, tap: usize, streams: &[f32], width: usize) {
        let taken = self.taps.tokens * width;
        assert!(taken <= streams.len(), "the layer runs the tapped tokens");
        self.streams[tap] = Some(streams[streams.len() - taken..].to_vec());
    }

    /// [`Tapping::take`] from streams on `gpu`, which [`Tapping::download`] then brings over.
    fn take_on_gpu(
        &mut self,
        gpu: &Gpu,
        tap: usize,
        streams: &CudaSlice<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        let taken = self.taps.tokens * width;
        assert!(taken <= streams.len(), "the layer runs the tapped tokens");
        self.on_gpu
            .push((tap, gpu.suffix(streams, streams.len() - taken)?));
        Ok(())
    }

    /// Brings the taps taken on `gpu` over.
    fn download(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        for (tap, streams) in self.on_gpu.drain(..) {
            self.streams[tap] = Some(gpu.download(&streams)?);
        }
        Ok(())
    }

    /// Each tapped token's row: its streams' `copies` copies of `dim` values averaged, at each
    /// tapped layer in turn.
    fn hidden(&mut self, copies: usize, dim: usize) -> Vec<f32> {
        let streams: Vec<Vec<f32>> = (self.streams.iter_mut())
            .map(Option::take)
            .map(|s| s.expect("each tapped layer runs"))
            .collect();
        let layers = streams.len();
        if layers == 0 {
            return Vec::new();
        }
        #[expect(clippy::cast_precision_loss, reason = "copies are few")]
        let count = copies as f32;
        let mut hidden = vec![0.0; self.taps.tokens * layers * dim];
        for (token, row) in hidden.chunks_exact_mut(layers * dim).enumerate() {
            for (tap, row) in streams.iter().zip(row.chunks_exact_mut(dim)) {
                let token = &tap[token * copies * dim..(token + 1) * copies * dim];
                for copy in token.chunks_exact(dim) {
                    row.iter_mut()
                        .zip(copy)
                        .for_each(|(row, value)| *row += value);
                }
                for value in row {
                    *value /= count;
                }
            }
        }
        hidden
    }
}

/// Tokens of a pass from which each layer's streamed experts are copied a layer ahead, as nearly
/// all of them run.
const PREFETCH_TOKENS: usize = 1024;

/// Passes of up to this many tokens run untracked, through graphs and with the crew awake: a single
/// token's, and a step's with its drafts.
const UNTRACKED_TOKENS: usize = STEP_TOKENS;

/// The share of a layer's streamed experts copied ahead of it, the hottest by the profile; the
/// others its routes pick are copied once they are known.
const AHEAD_SHARE: Share = Share { part: 1, whole: 2 };

/// A share of a count, `part` of every `whole`.
#[derive(Clone, Copy, Debug)]
struct Share {
    part: usize,
    whole: usize,
}

impl Share {
    /// The share of `count`, rounded up.
    const fn of(self, count: usize) -> usize {
        (count * self.part).div_ceil(self.whole)
    }

    /// The share the rest of the whole makes.
    const fn rest(self) -> Self {
        Self {
            part: self.whole - self.part,
            whole: self.whole,
        }
    }
}

/// GPU memory the routed experts leave free on a GPU that runs only experts, for their tokens.
const SPARE: Bytes = Bytes::gib(2);

/// GPU memory a pass takes besides its tokens' buffers: the pool's chunks they leave part-used,
/// small buffers, and the streamed experts' copies in flight.
const PASS_SLACK: Bytes = Bytes::mib(512);

/// GPU memory a pass of `tokens` takes beyond the weights on the GPU that runs the blocks and the
/// sequence's keys: what a layer holds at its widest and attention's output matrix.
fn pass_bytes(config: &Config, tokens: usize) -> Bytes {
    let a = &config.attention;
    let heads = a.heads * a.head_dim;
    // The streams, the last sublayer's output, the collapsed row and attention's output.
    let rows = (config.hyper.copies + 3) * config.dim + 2 * COEFFICIENTS;
    // The rotations, the low-rank query, the queries, the key, its list, the heads' outputs and
    // the output matrices' rows.
    let listed = a.window + config.indexer.top_k;
    let attention = a.rope_dim + a.q_rank + 2 * heads + a.head_dim + listed + 1;
    let output = a.out_groups * a.out_rank + heads / a.out_groups + a.out_rank;
    // An int8 row takes under two bytes a value, and the output matrix's input is the widest.
    let int8 = 2 * a.out_groups * a.out_rank;
    let per_token = size_of::<f32>() * (rows + attention + output) + int8;
    let parts = a.heads * listed.div_ceil(PART_KEYS) * (a.head_dim + 2) * size_of::<f32>();
    let parts = (tokens * parts).min(PARTS_BYTES.max(parts));
    // The sequence's, and those of its marks.
    let windows = (1 + MARKS) * config.layers.len() * a.window * a.head_dim * size_of::<f32>();
    Bytes(tokens * per_token + parts + windows + PASS_SLACK.0)
}

/// Tokens whose keys the first GPU keeps room for at the least, also beside short passes.
const LEAST_KEPT: usize = 4096;

/// GPU memory the first GPU keeps for a pass and the sequence's keys: a pass of `pass` tokens, and
/// the keys of as many or of [`LEAST_KEPT`].
fn room(config: &Config, pass: usize) -> Bytes {
    Bytes(pass_bytes(config, pass).0 + key_bytes(config, pass.max(LEAST_KEPT)).0)
}

/// Whether a pass of `tokens`, after `held` tokens of a sequence, fits beside the keys it leaves in
/// the room for passes of `pass`.
fn fits(config: &Config, pass: usize, held: usize, tokens: usize) -> bool {
    let needs = pass_bytes(config, tokens).0 + key_bytes(config, held + tokens).0;
    needs <= room(config, pass).0
}

/// Tokens a sequence may add before its keys take the memory lent to kept copies back.
const LENT_AHEAD: usize = 8192;

/// GPU memory that passes of fewer than [`PREFETCH_TOKENS`] tokens leave unused of the room for
/// passes of `pass`, while a sequence holds up to `tokens`.
fn unused(config: &Config, pass: usize, tokens: usize) -> Bytes {
    let needs = pass_bytes(config, PREFETCH_TOKENS - 1).0 + key_bytes(config, tokens).0;
    Bytes(room(config, pass).0.saturating_sub(needs))
}

/// The tokens of the next pass of a sequence on the GPU, `held` fed and `left` to feed: as many as
/// fit, at most `pass`; none when not even one does.
fn pass_tokens(config: &Config, pass: usize, held: usize, left: usize) -> usize {
    largest(pass.min(left), |tokens| fits(config, pass, held, tokens))
}

/// How many passes of as many tokens as fit read `left` tokens after `held`; none when a token
/// does not fit.
fn pass_count(config: &Config, pass: usize, mut held: usize, mut left: usize) -> Option<usize> {
    let mut count = 0;
    while left > 0 {
        let tokens = pass_tokens(config, pass, held, left);
        if tokens == 0 {
            return None;
        }
        held += tokens;
        left -= tokens;
        count += 1;
    }
    Some(count)
}

/// The tokens of the next pass of a sequence on the GPU, `held` fed and `left` to feed: an even
/// share among the fewest passes that read them, or all that fit where the rest needs as many
/// after it. A short pass costs about what a long one does.
fn even_pass_tokens(config: &Config, pass: usize, held: usize, left: usize) -> usize {
    let most = pass_tokens(config, pass, held, left);
    if most == left {
        return most;
    }
    let Some(count) = pass_count(config, pass, held, left) else {
        return most;
    };
    let share = left.div_ceil(count);
    // Later passes hold fewer tokens beside more keys: the share stands when they read the rest.
    let rest = pass_count(config, pass, held + share, left - share);
    if rest.is_some_and(|rest| rest < count) {
        share
    } else {
        most
    }
}

/// The most tokens a sequence on the GPU holds with room for passes of `pass`: at most `most`.
fn sequence_tokens(config: &Config, pass: usize, most: usize) -> usize {
    largest(most, |tokens| {
        tokens == 0 || fits(config, pass, tokens - 1, 1)
    })
}

/// The most tokens a pass through the model's blocks takes, as the server runs it.
pub const PASS: TokenCount = TokenCount(8192);

/// The most tokens a sequence of the model `config` describes holds when it runs on a GPU, passes
/// taking at most `pass`: the model's context, or fewer where the GPU keeps room for the keys of
/// fewer beside a pass of one.
#[must_use]
pub fn gpu_context(config: &Config, pass: TokenCount) -> TokenCount {
    let most = sequence_tokens(config, (pass.0 as usize).max(1), config.context);
    TokenCount(u32::try_from(most).unwrap_or(u32::MAX))
}

/// The largest count up to `most` that `fits`, which holds up to some count and fails after it.
fn largest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut fit, mut over) = (0, most + 1);
    while over - fit > 1 {
        let mid = fit + (over - fit) / 2;
        if fits(mid) {
            fit = mid;
        } else {
            over = mid;
        }
    }
    fit
}

/// One layer: the engram's lookup where the layer has one, then attention and the experts, each
/// between hyper-connections.
#[derive(Debug)]
struct Block<'a> {
    layer: usize,
    engram: Option<Engram<'a>>,
    attention_hyper: HyperConnection<'a>,
    attention_norm: Vec<f32>,
    attention: Attention<'a>,
    moe_hyper: HyperConnection<'a>,
    moe_norm: Vec<f32>,
    moe: Moe<'a>,
}

impl<'a> Block<'a> {
    /// Layer `layer`, its weights still in the model's file, with the engram `ngrams` hashes for
    /// where the layer has one.
    fn load(
        loader: &Loader<'a>,
        layer: usize,
        ngrams: Option<&NgramHash>,
    ) -> Result<Self, LoadError> {
        let (attention_norm, moe_norm) = loader.norms(layer)?;
        Ok(Self {
            layer,
            engram: match ngrams {
                Some(ngrams) => loader.engram(layer, ngrams)?,
                None => None,
            },
            attention_hyper: loader.hyper(layer, Sublayer::Attention)?,
            attention_norm,
            attention: loader.attention(layer)?,
            moe_hyper: loader.hyper(layer, Sublayer::FeedForward)?,
            moe_norm,
            moe: loader.moe(layer)?,
        })
    }

    /// The matrices the layer multiplies every token with, and each routed expert's three.
    fn weights_mut(
        &mut self,
    ) -> (
        impl Iterator<Item = &mut Weights<'a>>,
        impl Iterator<Item = [&mut Weights<'a>; 3]>,
    ) {
        let (moe, routed) = self.moe.weights_mut();
        let engram = self.engram.as_mut().map(Engram::weights_mut);
        let hypers = [
            self.attention_hyper.weights_mut(),
            self.moe_hyper.weights_mut(),
        ];
        let always = (engram.into_iter().chain(hypers))
            .chain(self.attention.weights_mut())
            .chain(moe);
        (always, routed)
    }
}

/// The matrix of `weights`, which the loader leaves in the model's file.
fn mapped<'a>(weights: &Weights<'a>) -> Matrix<'a> {
    weights
        .mapped()
        .expect("the loader leaves the weights in the model's file")
}

/// Places `matrix` on `gpu` when it has a kernel for its type, else in memory.
fn plan_dense<'a>(
    plan: &mut Plan<'a>,
    gpu: Option<&'a Gpu>,
    matrix: Matrix<'a>,
) -> Result<Planned, GpuError> {
    match gpu {
        Some(gpu) if gpu.multiplies(matrix.kind()) => plan.gpu(gpu, matrix),
        _ => Ok(plan.memory(matrix)),
    }
}

/// Bytes of host memory locked for the GPUs to a byte of the page tables each GPU keeps of it: an
/// 8-byte entry a 4 KiB page.
const LOCKED_PER_TABLE_BYTE: usize = 512;

/// The most bytes routed experts take of each GPU, and those on the first GPU of host memory.
#[derive(Clone, Copy, Debug)]
struct Limits {
    gpu: Bytes,
    ram: Bytes,
}

/// The order routed experts, each of `owners`' layer and id, take GPU memory in: from the last on,
/// but with a `profile` those of the largest shares of their layers' picks first.
fn placement(profile: Option<&Profile>, owners: &[(usize, ExpertId)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..owners.len()).rev().collect();
    if let Some(profile) = profile {
        let shares: Vec<f64> = (owners.iter())
            .map(|&(layer, expert)| profile.share(layer, expert))
            .collect();
        order.sort_by(|&a, &b| shares[b].total_cmp(&shares[a]));
    }
    order
}

/// Each layer's experts, the hottest by its `shares` first.
fn ranked(shares: &[Vec<f64>]) -> Vec<Vec<ExpertId>> {
    let ranked = |shares: &Vec<f64>| {
        let mut ids: Vec<ExpertId> = (0..shares.len()).map(ExpertId).collect();
        ids.sort_by(|a, b| shares[b.0].total_cmp(&shares[a.0]));
        ids
    };
    shares.iter().map(ranked).collect()
}

/// The most experts [`Model::follow`] brings onto the GPU, which bounds its copies between answers.
const MOVES: usize = 256;

/// The share of the GPU's room for experts within which, by order, an expert there keeps its
/// place, so that experts near the edge stay where they are.
const STAY: Share = Share { part: 5, whole: 4 };

/// An expert of the model, its layer and its id there, the bytes it takes in the arena when it is
/// on the GPU or can come onto it, and whether it is on the GPU.
#[derive(Clone, Copy, Debug)]
struct Held {
    expert: (usize, ExpertId),
    span: Option<Bytes>,
    on: bool,
}

/// Experts that leave the GPU, `out`, to make room for one that comes onto it, `into`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Move {
    out: Vec<(usize, ExpertId)>,
    into: (usize, ExpertId),
}

/// The moves, at most `most`, that bring onto the GPU the first of `experts` by `order` whose spans
/// fit in the arena, each into `free` bytes or those left by experts past them and past `stay` of
/// it, the last first, while the free bytes fall short of it; one they would fall short of were all
/// those gone stays off.
fn moves(experts: &[Held], order: &[usize], free: Bytes, stay: Share, most: usize) -> Vec<Move> {
    let span = |i: usize| experts[i].span.map_or(0, |span| span.0);
    let held: usize = (0..experts.len())
        .filter(|&i| experts[i].on)
        .map(span)
        .sum();
    let room = held + free.0;
    let (mut left, mut end) = (room, 0);
    let (mut coming, mut leaving) = (Vec::new(), Vec::new());
    for &i in order.iter().filter(|&&i| experts[i].span.is_some()) {
        let fits = span(i) <= left;
        if fits {
            left -= span(i);
        }
        end += span(i);
        let on = experts[i].on;
        if fits && !on {
            coming.push(i);
        } else if !fits && on && end > stay.of(room) {
            leaving.push(i);
        }
    }
    let (mut free, mut leaves) = (free.0, leaving.iter().map(|&i| span(i)).sum::<usize>());
    let mut moves = Vec::new();
    for into in coming {
        if moves.len() == most {
            break;
        }
        if free + leaves < span(into) {
            continue;
        }
        let mut out = Vec::new();
        while free < span(into) {
            let i = leaving
                .pop()
                .expect("experts to leave, as all of them make room");
            (free, leaves) = (free + span(i), leaves - span(i));
            out.push(experts[i].expert);
        }
        free -= span(into);
        let into = experts[into].expert;
        moves.push(Move { out, into });
    }
    moves
}

/// What [`Model::follow`] made of its moves: how many experts came onto the GPU and went off it,
/// and the bytes of those compacting the arena moved and how long it took, when it did.
#[derive(Debug)]
struct Made {
    came: usize,
    went: usize,
    compacted: Option<(Bytes, Duration)>,
}

/// Where an expert's matrices go, and the copy a later GPU, by its index, keeps of one that
/// stays in memory.
#[derive(Debug)]
struct ExpertPlace {
    matrices: [Planned; 3],
    cached: Option<(usize, [Planned; 3])>,
}

/// `order` with the first of its experts, as many as `lent` holds of their `sizes`, after the rest.
fn after_lent(
    order: impl Iterator<Item = usize>,
    sizes: impl Fn(usize) -> Bytes,
    lent: Bytes,
) -> Vec<usize> {
    let mut order: Vec<usize> = order.collect();
    let held = order.iter().scan(0, |held, &i| {
        *held += sizes(i).0;
        Some(*held)
    });
    let first = held.take_while(|&held| held <= lent.0).count();
    order.rotate_left(first);
    order
}

/// Gives `blocks` the copies of experts `cached` on GPUs of `gpus` after the first, as `placed`
/// holds them, and each of those GPUs kernels of its own to run them with.
fn cache_copies<'a>(
    gpus: &'a [Gpu],
    blocks: &mut [Block<'a>],
    cached: impl Iterator<Item = ((usize, ExpertId), Option<(usize, [Planned; 3])>)>,
    placed: &mut Placed<'a>,
) -> Result<(), GpuError> {
    let kernels = (gpus.iter().skip(1))
        .map(|gpu| RowKernels::new(gpu).map(Arc::new))
        .collect::<Result<Vec<_>, GpuError>>()?;
    for block in &mut *blocks {
        block.moe.keep_caches(&kernels);
    }
    for ((layer, id), cached) in cached {
        if let Some((gpu, cached)) = cached {
            let weights = cached.map(|planned| placed.take(planned));
            blocks[layer].moe.cache(&gpus[gpu], id, weights);
        }
    }
    Ok(())
}

/// Where routed experts go, the arena the first GPU's lie in, and the memory it keeps to run
/// others from copies of.
struct Spots {
    places: Vec<ExpertPlace>,
    arena: Option<Arena>,
    standing: Bytes,
}

/// Places `experts` on each GPU of `rooms` in turn, in `order`, each whose types it has kernels
/// for and that fits in what is left of its room beside the page tables of what stays in memory;
/// the rest, and those on a later GPU as well, in memory; and the first GPU's last too, as many as
/// `ram` holds. The later GPUs take the experts last that the first GPU keeps copies of in
/// `borrowed` bytes between long passes.
fn plan_experts<'a>(
    plan: &mut Plan<'a>,
    experts: &[[Matrix<'a>; 3]],
    order: &[usize],
    rooms: &mut [(&'a Gpu, Bytes)],
    borrowed: Bytes,
    ram: Bytes,
) -> Result<Spots, GpuError> {
    let bytes = |expert: &[Matrix; 3]| expert.iter().map(|m| m.bytes().len()).sum::<usize>();
    let span = |expert: &[Matrix; 3]| Arena::span(expert.map(|m| Bytes(m.bytes().len()))).0;
    let mut ram = ram.0.min(rooms.first().map_or(0, |(_, room)| room.0));
    let mut held = ram + plan.in_memory().0 + experts.iter().map(bytes).sum::<usize>();
    let mut gpu_of: Vec<Option<usize>> = vec![None; experts.len()];
    let mut later = Vec::new();
    for (g, (gpu, room)) in rooms.iter_mut().enumerate() {
        if g == 1 {
            let left = order.iter().copied().filter(|&i| gpu_of[i].is_none());
            later = after_lent(left, |i| Bytes(span(&experts[i])), borrowed);
        }
        for &i in if g == 0 { order } else { &later } {
            let expert = &experts[i];
            // A later GPU's experts stay in memory too, for the first GPU to stream them.
            let stays = if g == 0 { held - bytes(expert) } else { held };
            let fits = || {
                let tables = stays.div_ceil(LOCKED_PER_TABLE_BYTE);
                span(expert) + tables <= room.0 && expert.iter().all(|m| gpu.multiplies(m.kind()))
            };
            if gpu_of[i].is_none() && fits() {
                gpu_of[i] = Some(g);
                room.0 -= span(expert);
                held = stays;
            }
        }
    }
    let (mut stands, mut standing) = (vec![false; experts.len()], 0);
    for &i in order.iter().rev().filter(|&&i| gpu_of[i] == Some(0)) {
        let Some(left) = ram.checked_sub(bytes(&experts[i])) else {
            break;
        };
        (ram, stands[i]) = (left, true);
        standing += span(&experts[i]);
    }
    let first: Vec<usize> = (0..experts.len())
        .filter(|&i| gpu_of[i] == Some(0) && !stands[i])
        .collect();
    let mut arena = match rooms.first() {
        Some((gpu, _)) if !first.is_empty() => {
            Some(gpu.arena(Bytes(first.iter().map(|&i| span(&experts[i])).sum()))?)
        }
        _ => None,
    };
    let mut places: Vec<Option<(usize, [Planned; 3])>> = vec![None; experts.len()];
    for (i, expert) in experts.iter().enumerate() {
        let Some(g) = gpu_of[i].filter(|_| !stands[i]) else {
            continue;
        };
        let gpu = rooms[g].0;
        let [gate, up, down] = *expert;
        let planned = match (g, &mut arena) {
            (0, Some(arena)) => {
                let copies = arena.place(gpu, expert)?;
                let [g, u, d] = copies.expect("an arena that holds the first GPU's experts");
                [(gate, g), (up, u), (down, d)].map(|(matrix, copy)| plan.gpu_in(gpu, matrix, copy))
            }
            _ => [
                plan.gpu(gpu, gate)?,
                plan.gpu(gpu, up)?,
                plan.gpu(gpu, down)?,
            ],
        };
        places[i] = Some((g, planned));
    }
    let rest = places.into_iter().zip(experts);
    let places = rest
        .map(|(place, expert)| match place {
            Some((0, matrices)) => ExpertPlace {
                matrices,
                cached: None,
            },
            cached => ExpertPlace {
                matrices: expert.map(|matrix| plan.memory(matrix)),
                cached,
            },
        })
        .collect();
    Ok(Spots {
        places,
        arena,
        standing: Bytes(standing),
    })
}

/// How many experts of a layer each token picks.
fn picks_each(config: &Config) -> Picks {
    Picks(u32::try_from(config.moe.used).expect("picks fit in u32"))
}

/// Where a single token runs a routed expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// On the first GPU, which holds it or a copy of it.
    Gpu,
    /// On the cache GPU at this index among the model's GPUs.
    Cache(usize),
    /// On the host, from memory.
    Host,
}

/// What a sequence keeps between its chunks.
#[derive(Clone, Debug)]
pub struct Sequence {
    memory: Memory,
    lookback: Lookback,
    /// The position of the sequence's next token.
    next: Position,
    /// Where it can go back to, earliest first.
    marks: Vec<Mark>,
}

impl Sequence {
    /// The position of the sequence's next token.
    #[must_use]
    pub const fn next(&self) -> Position {
        self.next
    }
}

/// How many marks a sequence keeps: its latest.
pub const MARKS: usize = 3;

/// The most tokens a pass after a mark reads for [`Model::cut`] to take it back.
pub const KEPT_TOKENS: usize = 16;

/// A sequence in host memory, with its marks.
#[derive(Clone, Debug)]
pub struct Saved {
    memory: attention::SavedMemory,
    lookback: Lookback,
    next: Position,
    marks: Vec<(Position, Lookback, attention::SavedMark)>,
}

impl Saved {
    /// Where the sequence can go back to, earliest first.
    #[must_use]
    pub fn marks(&self) -> Vec<Position> {
        self.marks.iter().map(|(at, _, _)| *at).collect()
    }

    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        let marks = self.marks.iter().map(|(_, _, mark)| mark.bytes());
        Bytes(self.memory.bytes() + marks.sum::<usize>())
    }
}

/// What a sequence held between two chunks, with `at` the position of its next token.
#[derive(Clone, Debug)]
struct Mark {
    at: Position,
    lookback: Lookback,
    memory: attention::Mark,
}

impl<'a> Model<'a> {
    /// The model in `gguf`, which `config` describes: the weights it multiplies on the first of
    /// `gpus` where it has a kernel for them, then as many routed experts as fit on each of them in
    /// turn, hottest first by `profile` or else from the last layer back; the rest, and those on a
    /// later GPU as well, in memory. The files are read as `reading` says.
    /// A pass through the blocks takes at most `pass` tokens, and the first GPU keeps room for one.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault, or when the weights cannot be read to their
    /// places.
    pub fn load<'p>(
        gguf: &'a Gguf,
        config: Config,
        gpus: &'a [Gpu],
        reading: impl Into<Reading<'p>>,
        pass: TokenCount,
        profile: Option<&Profile>,
    ) -> Result<Self, LoadError> {
        let ram = Bytes(0);
        Self::load_following(gguf, config, gpus, reading, pass, profile, ram)
    }

    /// [`Model::load`], the first GPU's coldest experts by `profile` copies of as many as `ram`
    /// bytes of host memory hold, which make way for hotter ones.
    ///
    /// # Errors
    ///
    /// As [`Model::load`].
    pub fn load_following<'p>(
        gguf: &'a Gguf,
        config: Config,
        gpus: &'a [Gpu],
        reading: impl Into<Reading<'p>>,
        pass: TokenCount,
        profile: Option<&Profile>,
        ram: Bytes,
    ) -> Result<Self, LoadError> {
        let limits = Limits {
            gpu: Bytes(usize::MAX),
            ram: profile.map_or(Bytes(0), |_| ram),
        };
        Self::load_within(gguf, config, gpus, reading.into(), pass, profile, limits)
    }

    /// [`Model::load`] within `limits`.
    fn load_within(
        gguf: &'a Gguf,
        config: Config,
        gpus: &'a [Gpu],
        reading: Reading,
        pass: TokenCount,
        profile: Option<&Profile>,
        limits: Limits,
    ) -> Result<Self, LoadError> {
        let loader = Loader::new(gguf, config.clone());
        let ngrams = loader.ngram_hash()?;
        let mut blocks = (0..config.layers.len())
            .map(|layer| Block::load(&loader, layer, ngrams.as_ref()))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let (norm, mut head) = loader.head()?;
        let mut plan = Plan::new(gguf);
        let embedding = plan.memory(loader.embedding()?);
        let (mut dense, mut routed, mut owners) = (vec![&mut head], Vec::new(), Vec::new());
        for block in &mut blocks {
            let layer = block.layer;
            let (always, experts) = block.weights_mut();
            dense.extend(always);
            let before = routed.len();
            routed.extend(experts);
            owners.extend((0..routed.len() - before).map(|e| (layer, ExpertId(e))));
        }
        // The weights every token needs take their GPU memory before the experts measure theirs.
        let mut planned = (dense.iter())
            .map(|weights| plan_dense(&mut plan, gpus.first(), mapped(weights)))
            .collect::<Result<Vec<_>, _>>()?;
        let pass = pass.0 as usize;
        let experts: Vec<[Matrix<'a>; 3]> = (routed.iter())
            .map(|expert| expert.each_ref().map(|weights| mapped(weights)))
            .collect();
        let size = |expert: &[Matrix; 3]| expert.iter().map(|m| m.bytes().len()).sum::<usize>();
        let layers = experts.chunks(config.moe.experts.max(1));
        let largest = layers
            .map(|l| l.iter().map(size).sum::<usize>())
            .max()
            .unwrap_or(0);
        let expert = experts.iter().map(size).max().unwrap_or(0);
        // With a profile, a layer's hottest streamed experts are copied ahead and the rest it picks
        // after routing; room for each span to start aligned, a span at most to a matrix.
        let aligned = 3 * config.moe.experts * SPAN_ALIGN;
        let part = |share: Share| share.of(largest) + aligned;
        let copied = match profile {
            _ if pass < PREFETCH_TOKENS => [0, 0],
            Some(_) => [part(AHEAD_SHARE) + expert, part(AHEAD_SHARE.rest())],
            None => [largest, 0],
        };
        // The first GPU runs the blocks, so it keeps room for a pass and the streamed experts.
        let spares = [Bytes(room(&config, pass).0 + 2 * copied[0] + copied[1])]
            .into_iter()
            .chain(std::iter::repeat(SPARE));
        let mut rooms = (gpus.iter().zip(spares))
            .map(|(gpu, spare)| {
                let left = gpu.free()?.0.saturating_sub(spare.0);
                Ok((gpu, Bytes(left.min(limits.gpu.0))))
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let order = placement(profile, &owners);
        let lent = match profile {
            Some(_) => 2 * copied[0] + copied[1] + unused(&config, pass, LENT_AHEAD).0,
            None => 0,
        };
        let (lent, ram) = (Bytes(lent), limits.ram);
        let spots = plan_experts(&mut plan, &experts, &order, &mut rooms, lent, ram)?;
        let (matrices, cached): (Vec<_>, Vec<_>) = (spots.places.into_iter())
            .map(|place| (place.matrices, place.cached))
            .unzip();
        planned.extend(matrices.into_iter().flatten());
        let mut placed = plan.read(reading)?;
        let weights = dense.into_iter().chain(routed.into_iter().flatten());
        for (weights, planned) in weights.zip(planned) {
            *weights = placed.take(planned);
        }
        cache_copies(
            gpus,
            &mut blocks,
            owners.iter().copied().zip(cached),
            &mut placed,
        )?;
        let Weights::Host(embedding) = placed.take(embedding) else {
            unreachable!("the embedding is planned in memory");
        };
        let by_share = profile.map(|p| shares(p, config.layers.len(), config.moe.experts));
        let ranks = by_share.as_deref().map(ranked);
        let hottest = by_share.as_deref().map(hottest);
        let mut on_gpu = (gpus.first())
            .map(|gpu| OnGpu::new(gpu, &blocks, &norm, config.norm_eps, copied))
            .transpose()?;
        if let (Some(on_gpu), Some(shares)) = (&mut on_gpu, &by_share) {
            let heats = Heats::new(shares, picks_each(&config));
            on_gpu.keep(heats, spots.standing, &gpus[1..], &mut blocks, &experts)?;
        }
        let model = Self {
            config,
            embedding,
            blocks,
            norm,
            head,
            ngrams,
            on_gpu,
            pass,
            ranks,
            hottest,
            shares: by_share,
            following: Spare::default(),
            arena: spots.arena.filter(|_| spots.standing == Bytes(0)),
        };
        model.stand()?;
        Ok(model)
    }

    /// Fills the standing memory with copies, and waits for them.
    fn stand(&self) -> Result<(), GpuError> {
        let Some(on_gpu) = &self.on_gpu else {
            return Ok(());
        };
        let gpu = on_gpu.kernels.gpu;
        let mut copies = on_gpu.copies.lock().unwrap_or_else(PoisonError::into_inner);
        let Copies {
            standing,
            kept: Some(kept),
            ..
        } = &mut *copies
        else {
            return Ok(());
        };
        self.fill(gpu, kept, vec![standing], true)?;
        gpu.synchronize()?;
        kept.arrive()?;
        let moving = (kept.heats.experts.iter().flatten()).filter(|noted| noted.copy.is_some());
        let fixed = self.blocks.iter().map(|block| block.moe.on(gpu).count());
        let (moving, fixed) = (moving.count(), fixed.sum::<usize>());
        tracing::info!("{moving} experts on the GPU make way for hotter ones, {fixed} stay there");
        Ok(())
    }

    /// Lets go of the kept copies before a pass of `tokens` after `held` that needs their memory,
    /// and keeps copies for the passes of a few tokens, each of which starts them; frees the spare
    /// memory of few tokens' passes before a pass of many.
    fn keep_for(
        &self,
        gpu: &'a Gpu,
        tokens: usize,
        held: usize,
        copies: &mut Copies<'a>,
    ) -> Result<(), GpuError> {
        if tokens > UNTRACKED_TOKENS {
            gpu.free_spare();
        }
        if tokens >= PREFETCH_TOKENS {
            return copies.let_go(gpu);
        }
        copies.make_room(gpu, held + tokens)?;
        if tokens <= UNTRACKED_TOKENS
            && let Some(kept) = &mut copies.kept
        {
            kept.next(&self.blocks)?;
            if !kept.filled {
                // Filling starts the heats anew, so the trades go by those of the passes before.
                kept.choose_trades();
                self.keep_again(gpu, held, copies)?;
            }
        }
        Ok(())
    }

    /// Keeps copies anew, in the memory of `copies` and in what a sequence that holds `held` tokens
    /// leaves unused of the room for long passes.
    fn keep_again(
        &self,
        gpu: &'a Gpu,
        held: usize,
        copies: &mut Copies<'a>,
    ) -> Result<(), GpuError> {
        let beside = held + LENT_AHEAD;
        let bytes = unused(&self.config, self.pass, beside);
        if copies.lent.is_none() && bytes.0 > 0 {
            match CopyMemory::lent(gpu, bytes) {
                Ok(memory) => copies.lent = Some(Lent { memory, beside }),
                Err(err) => tracing::warn!("cannot lend the kept experts memory: {err}"),
            }
        }
        let Copies {
            ahead: [first, second],
            routed,
            lent,
            kept: Some(kept),
            ..
        } = copies
        else {
            return Ok(());
        };
        let lent = lent.as_mut().map(|lent| &mut lent.memory);
        let memories = [first, second, routed].into_iter().chain(lent);
        self.fill(gpu, kept, memories.collect(), false)?;
        kept.filled = true;
        Ok(())
    }

    /// Queues copies of the hottest experts, by the profile, that stream to `gpu` and have none in
    /// `held` into `memories` in turn, as many as each holds, which `stay` through long passes or
    /// not; every expert's heat starts from the profile again.
    fn fill(
        &self,
        gpu: &'a Gpu,
        held: &mut Kept<'a>,
        memories: Vec<&mut CopyMemory>,
        stay: bool,
    ) -> Result<(), GpuError> {
        let (Some(hottest), Some(shares)) = (&self.hottest, &self.shares) else {
            return Ok(());
        };
        held.heats.restart(shares, picks_each(&self.config));
        let sizes = |layer: usize, id| self.blocks[layer].moe.streamed_sizes(gpu, id);
        let bytes = |layer: usize, id| {
            let sizes = sizes(layer, id).filter(|_| !held.heats.holds((layer, id)))?;
            Some(Arena::span(sizes))
        };
        let rooms: Vec<Bytes> = memories.iter().map(|memory| memory.size()).collect();
        let chosen = kept(hottest, bytes, &rooms);
        let mut copies = Vec::new();
        for (memory, chosen) in memories.into_iter().zip(&chosen) {
            let mut ids: Vec<Vec<ExpertId>> = self.blocks.iter().map(|_| Vec::new()).collect();
            for &(layer, id) in chosen {
                ids[layer].push(id);
            }
            let named: Vec<(&Moe, Vec<ExpertId>)> = self
                .blocks
                .iter()
                .map(|block| &block.moe)
                .zip(ids)
                .collect();
            let mut layers = prefetch_layers(gpu, &named, memory)?;
            for &(layer, id) in chosen {
                let copy = layers[layer]
                    .take(id)
                    .expect("a copy of each expert chosen");
                let sizes = sizes(layer, id).expect("an expert that streams");
                (held.heats).start((layer, id), sizes, stay, Backed::Yes);
                copies.push(((layer, id), copy));
            }
        }
        held.arriving.push(Arriving {
            copied: gpu.mark_copies()?,
            copies,
            fills: true,
        });
        Ok(())
    }

    /// The streamed experts of `block` copied ahead of it: with a profile, the hottest
    /// [`AHEAD_SHARE`] of them, but for those `kept`.
    fn ahead(&self, gpu: &Gpu, block: &Block, kept: Option<&Prefetched>) -> Vec<ExpertId> {
        let copied = |id: &ExpertId| kept.is_some_and(|kept| kept.holds(*id));
        let streamed: Vec<ExpertId> = (block.moe.streamed(gpu)).filter(|id| !copied(id)).collect();
        let Some(ranks) = &self.ranks else {
            return streamed;
        };
        let take = AHEAD_SHARE.of(streamed.len());
        let ranked = ranks[block.layer]
            .iter()
            .filter(|id| streamed.binary_search(id).is_ok());
        ranked.take(take).copied().collect()
    }

    /// Takes from `profile` the experts long passes copy ahead and the copies kept for short
    /// passes, from the next long pass on, when a profile placed the model; and moves up to
    /// [`MOVES`] experts onto the first GPU, others off it, toward what a start placed by `profile`
    /// holds, within the GPU memory its experts took at load. Gives how many it moved on.
    pub fn follow(&mut self, profile: &Profile) -> usize {
        let (layers, experts) = (self.config.layers.len(), self.config.moe.experts);
        if self.ranks.is_some() {
            let by_share = shares(profile, layers, experts);
            self.ranks = Some(ranked(&by_share));
            self.hottest = Some(hottest(&by_share));
            self.shares = Some(by_share);
        }
        let Some(gpu) = self.on_gpu.as_ref().map(|on_gpu| on_gpu.kernels.gpu) else {
            return 0;
        };
        let Some(arena) = &self.arena else {
            return 0;
        };
        let held = self.held(gpu);
        let owners: Vec<(usize, ExpertId)> = held.iter().map(|held| held.expert).collect();
        let order = placement(Some(profile), &owners);
        let wanted = moves(&held, &order, arena.holes().free(), STAY, usize::MAX);
        let (made, result) = self.make(gpu, &wanted[..wanted.len().min(MOVES)]);
        if let Err(err) = result {
            tracing::warn!("cannot move experts between the GPU and memory: {err}");
        }
        let Made { came, went, .. } = made;
        if let Some(arena) = &self.arena
            && came > 0
        {
            let holes = arena.holes();
            let (free, largest) = (holes.free().0 >> 20, holes.largest().0 >> 20);
            let (more, mapped) = (wanted.len() - came, self.following.mapped().0 >> 20);
            let compacted = made.compacted.map_or(String::new(), |(moved, took)| {
                format!(
                    ", compacting {} MiB of them in {} ms",
                    moved.0 >> 20,
                    took.as_millis()
                )
            });
            tracing::info!(
                "moved {came} experts onto the GPU and {went} off it{compacted}, {more} more \
                 wanted; {free} MiB free on it for experts, {largest} MiB the most in one range, \
                 {mapped} MiB mapped for experts off it"
            );
        }
        came
    }

    /// The model's experts, layer by layer, with the bytes they take in the arena when they are on
    /// `gpu` or stream there, and whether they are on it.
    fn held(&self, gpu: &Gpu) -> Vec<Held> {
        let experts = self.config.moe.experts;
        (self.blocks.iter().enumerate())
            .flat_map(|(layer, block)| {
                let mut on = vec![false; experts];
                for id in block.moe.on(gpu) {
                    on[id.0] = true;
                }
                (0..experts).map(move |e| Held {
                    expert: (layer, ExpertId(e)),
                    span: block.moe.sizes(gpu, ExpertId(e)).map(Arena::span),
                    on: on[e],
                })
            })
            .collect()
    }

    /// Makes `steps` on `gpu`: every expert they take off leaves first, then each they bring
    /// comes, the arena compacted once no hole holds one, which once is enough as all have left.
    fn make(&mut self, gpu: &'a Gpu, steps: &[Move]) -> (Made, Result<(), MoveError>) {
        let mut made = Made {
            came: 0,
            went: 0,
            compacted: None,
        };
        // The later GPUs may still copy experts from the memory the moves take.
        if let Some(on_gpu) = &mut self.on_gpu {
            let copies = (on_gpu.copies.get_mut()).unwrap_or_else(PoisonError::into_inner);
            for later in copies.kept.iter().flat_map(|kept| &kept.later) {
                if let Err(err) = later.wait() {
                    return (made, Err(err.into()));
                }
            }
        }
        let (spare, arena) = (&mut self.following, self.arena.as_mut());
        let arena = arena.expect("an arena the experts move within");
        for &(layer, id) in steps.iter().flat_map(|step| &step.out) {
            if let Err(err) = self.blocks[layer].moe.evict(gpu, id, spare, arena) {
                return (made, Err(err));
            }
            made.went += 1;
        }
        for &(layer, id) in steps.iter().map(|step| &step.into) {
            let mut came = self.blocks[layer].moe.admit(gpu, id, spare, arena);
            if matches!(came, Err(MoveError::NoRoom)) && made.compacted.is_none() {
                let start = Instant::now();
                let experts =
                    (self.blocks.iter_mut()).flat_map(|block| block.moe.matrices_on_mut(gpu));
                match arena.compact(gpu, experts) {
                    Ok(moved) => made.compacted = Some((moved, start.elapsed())),
                    Err(err) => return (made, Err(err.into())),
                }
                came = self.blocks[layer].moe.admit(gpu, id, spare, arena);
            }
            if let Err(err) = came {
                return (made, Err(err));
            }
            made.came += 1;
        }
        (made, Ok(()))
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        Sequence {
            memory: Memory::new(&self.config),
            lookback: Lookback::default(),
            next: Position(0),
            marks: Vec::new(),
        }
    }

    /// Marks where `sequence` stands between two chunks, to go back to, and gives whether it made
    /// a mark there: a sequence keeps its `MARKS` latest marks, each at a position of its own.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the mark; the sequence goes on without it.
    pub fn mark(&self, sequence: &mut Sequence) -> Result<bool, GpuError> {
        let at = sequence.next;
        if sequence.marks.last().is_some_and(|mark| mark.at == at) {
            return Ok(false);
        }
        // The earliest leaves first: the GPU's room counts `MARKS` of them.
        if sequence.marks.len() == MARKS {
            sequence.marks.remove(0);
        }
        let memory = sequence.memory.mark(self.gpu())?;
        let lookback = sequence.lookback.clone();
        sequence.marks.push(Mark {
            at,
            lookback,
            memory,
        });
        Ok(true)
    }

    /// Takes `sequence` back to `to`, inside the pass it read last after its latest mark, keeping
    /// what that pass wrote before `to`, without reading `kept`, the tokens from the mark to `to`,
    /// again; gives whether it could, the sequence left as it is when it could not: a pass of more
    /// than [`KEPT_TOKENS`] tokens, a mark more than a window back, or keys on the host.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the keys back; the sequence is then of no use.
    ///
    /// # Panics
    ///
    /// When `to` lies outside the tokens read since the latest mark, or `kept` is not as long as
    /// the tokens before it.
    pub fn cut(
        &self,
        sequence: &mut Sequence,
        to: Position,
        kept: &[TokenId],
    ) -> Result<bool, GpuError> {
        let Some(mark) = sequence.marks.last() else {
            return Ok(false);
        };
        assert_eq!(kept.len(), (to.0 - mark.at.0) as usize, "the tokens kept");
        let positions = (mark.at, to, sequence.next);
        let memory = &mut sequence.memory;
        if !memory.cut(&mark.memory, positions, &self.config, self.gpu())? {
            return Ok(false);
        }
        sequence.lookback.clone_from(&mark.lookback);
        if let Some(ngrams) = &self.ngrams {
            ngrams.follow(kept, &mut sequence.lookback);
        }
        sequence.next = to;
        Ok(true)
    }

    /// Drops the latest mark of `sequence` when it stands at `at`.
    pub fn unmark(&self, sequence: &mut Sequence, at: Position) {
        if sequence.marks.last().is_some_and(|mark| mark.at == at) {
            sequence.marks.pop();
        }
    }

    /// Takes `sequence` back to its last mark at or before `to`, without what it read since and
    /// its later marks, and gives the mark's position; `None`, the sequence left as it is, when
    /// it has no such mark.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the mark back; the sequence is then of no use.
    pub fn rewind(
        &self,
        sequence: &mut Sequence,
        to: Position,
    ) -> Result<Option<Position>, GpuError> {
        let Some(last) = sequence.marks.iter().rposition(|mark| mark.at <= to) else {
            return Ok(None);
        };
        sequence.marks.truncate(last + 1);
        let mark = &sequence.marks[last];
        sequence.memory.rewind(&mark.memory, self.gpu())?;
        sequence.lookback.clone_from(&mark.lookback);
        sequence.next = mark.at;
        Ok(Some(mark.at))
    }

    /// Where `sequence` can go back to, earliest first.
    #[must_use]
    pub fn marks(&self, sequence: &Sequence) -> Vec<Position> {
        sequence.marks.iter().map(|mark| mark.at).collect()
    }

    /// GPU memory `sequence` holds at the most, on a GPU that runs the blocks: its keys, and the
    /// windows of its own and of each of its marks.
    #[must_use]
    pub fn holds(&self, sequence: &Sequence) -> Bytes {
        let held = sequence.next.0 as usize;
        if self.on_gpu.is_none() || held == 0 {
            return Bytes(0);
        }
        let a = &self.config.attention;
        let window = self.config.layers.len() * a.window * a.head_dim * size_of::<f32>();
        Bytes(key_bytes(&self.config, held).0 + (1 + sequence.marks.len()) * window)
    }

    /// A copy of `sequence` in host memory, with its marks.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub fn save(&self, sequence: &Sequence) -> Result<Saved, GpuError> {
        let gpu = self.gpu();
        let mark = |mark: &Mark| Ok((mark.at, mark.lookback.clone(), mark.memory.save(gpu)?));
        Ok(Saved {
            memory: sequence.memory.save(gpu)?,
            lookback: sequence.lookback.clone(),
            next: sequence.next,
            marks: sequence
                .marks
                .iter()
                .map(mark)
                .collect::<Result<_, GpuError>>()?,
        })
    }

    /// The sequence `saved` holds, its keys on the GPU that runs the blocks where they were on one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(&self, saved: &Saved) -> Result<Sequence, GpuError> {
        let gpu = self.gpu();
        if let Some(on_gpu) = &self.on_gpu {
            let mut copies = on_gpu.copies.lock().unwrap_or_else(PoisonError::into_inner);
            copies.make_room(on_gpu.kernels.gpu, saved.next.0 as usize)?;
        }
        let mark = |(at, lookback, memory): &(Position, Lookback, attention::SavedMark)| {
            Ok(Mark {
                at: *at,
                lookback: lookback.clone(),
                memory: attention::Mark::restore(memory, gpu)?,
            })
        };
        Ok(Sequence {
            memory: Memory::restore(&saved.memory, gpu)?,
            lookback: saved.lookback.clone(),
            next: saved.next,
            marks: saved
                .marks
                .iter()
                .map(mark)
                .collect::<Result<_, GpuError>>()?,
        })
    }

    /// GPU memory other sequences may hold beside the one that answers: none on a GPU, whose room
    /// beside the experts is that sequence's passes' and keys'; any on the host.
    #[must_use]
    pub fn room(&self) -> Bytes {
        match self.on_gpu {
            Some(_) => Bytes(0),
            None => Bytes(usize::MAX),
        }
    }

    /// The GPU that runs the blocks, when one does.
    fn gpu(&self) -> Option<&Gpu> {
        self.on_gpu.as_ref().map(|on_gpu| on_gpu.kernels.gpu)
    }

    /// The tokens of a sequence's next pass, from position `next` with `left` to feed: on a GPU,
    /// an even share among the fewest passes that fit beside the keys they leave.
    fn next_pass(&self, next: Position, left: usize) -> usize {
        let held = next.0 as usize;
        let tokens = match self.on_gpu {
            Some(_) => even_pass_tokens(&self.config, self.pass.max(1), held, left),
            None => self.pass.max(1).min(left),
        };
        assert!(tokens > 0, "the sequence fits the model's context");
        tokens
    }

    /// How many tokens the model knows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.head.rows()
    }

    /// Steers the picks of each step's tokens, in every layer, to the experts on its GPU by `bonus`.
    pub fn steer(&mut self, bonus: Option<ExpertBonus>) {
        for block in &mut self.blocks {
            block.moe.steer(bonus);
        }
    }

    /// How often each layer picked each of its experts since the last call.
    #[must_use]
    pub fn take_picks(&self) -> Vec<Vec<Picks>> {
        let taken = |block: &Block| block.moe.take_picks();
        self.blocks.iter().map(taken).collect()
    }

    /// Each layer's experts' shares of its picks since the model was loaded.
    #[must_use]
    pub fn picked(&self) -> Vec<Vec<f64>> {
        self.blocks.iter().map(|block| block.moe.picked()).collect()
    }

    /// With a profile, each layer's experts' shares of its picks by the one that places them.
    #[must_use]
    pub fn shares(&self) -> Option<&[Vec<f64>]> {
        self.shares.as_deref()
    }

    /// Where a single token runs each layer's experts: on the first GPU when it holds the expert or
    /// a copy, else on the cache GPU with a copy, else on the host. `gpus` are those the model was
    /// loaded on.
    ///
    /// # Panics
    ///
    /// When a cache GPU is none of `gpus`.
    #[must_use]
    pub fn places(&self, gpus: &[Gpu]) -> Vec<Vec<Place>> {
        let copies = (self.on_gpu.as_ref())
            .map(|on_gpu| on_gpu.copies.lock().unwrap_or_else(PoisonError::into_inner));
        let kept = copies.as_ref().and_then(|copies| copies.kept.as_ref());
        let index = |cache: &Gpu| {
            let index = gpus.iter().position(|gpu| std::ptr::eq(gpu, cache));
            index.expect("a cache GPU among the model's")
        };
        let places = |(layer, block): (usize, &Block)| {
            let place = |id: ExpertId| {
                if kept.is_some_and(|kept| kept.heats.holds((layer, id))) {
                    return Place::Gpu;
                }
                let cache = block.moe.cached_on(id);
                cache.map_or(Place::Host, |cache| Place::Cache(index(cache)))
            };
            let mut places: Vec<Place> = (0..self.config.moe.experts)
                .map(|id| place(ExpertId(id)))
                .collect();
            for id in self.gpu().into_iter().flat_map(|gpu| block.moe.on(gpu)) {
                places[id.0] = Place::Gpu;
            }
            places
        };
        self.blocks.iter().enumerate().map(places).collect()
    }

    /// Runs `tokens` through the blocks on the host, `ahead` more of the prompt after them, into
    /// `tapping`; gives the `rows` tokens' streams collapsed and normalized for the head.
    fn run(
        &self,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping,
    ) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let mut stream = self.embedded(tokens);
        let mut pre = first_alone(tokens.len(), copies);
        let mut handoff = Handoff::new(tokens.len());
        for block in &self.blocks {
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                engram.apply(hashes.expect("a model with an engram hashes"), &mut stream);
                probes::engram_done(block.layer);
            }
            if let Some(tap) = tapping.of(block.layer) {
                tapping.take(tap, &stream, copies * dim);
            }
            pre = block.forward(
                &mut stream,
                &pre,
                sequence.next,
                &mut sequence.memory,
                &mut handoff,
                &self.config,
            );
            if let Some(tap) = tapping.picks_of(block.layer) {
                tapping.take_picks(tap, handoff.picks());
            }
        }
        head_start(ahead);
        let first = rows.first(tokens.len());
        let stream = &stream[first * copies * dim..];
        let pre = &pre[first * copies..];
        collapsed(stream, pre, copies, &self.norm, self.config.norm_eps)
    }

    /// [`Model::run`] with the streams on the GPU of `on_gpu`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's tokens and what it hands out"
    )]
    fn run_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping,
    ) -> Result<Read, GpuError> {
        let (kernels, eps) = (&on_gpu.kernels, on_gpu.eps);
        let (dim, width) = (self.config.dim, self.config.hyper.copies * self.config.dim);
        let mut kept = tokens.len();
        let gpu = kernels.gpu;
        let mut streams = self.streams_on_gpu(kernels, tokens)?;
        let mut last = Pending {
            output: None,
            coefficients: gpu.upload(&first_alone(tokens.len(), COEFFICIENTS))?,
        };
        let mut handoff = GpuHandoff::new(tokens.len());
        let mut next = None;
        let mut copies = on_gpu.copies.lock().unwrap_or_else(PoisonError::into_inner);
        self.keep_for(gpu, tokens.len(), sequence.next.0 as usize, &mut copies)?;
        // SAFETY: a pass of a few tokens reads kept copies once their markers are reached, copies
        // only over them, and streams no experts while untracked.
        let few = tokens.len() <= UNTRACKED_TOKENS;
        let _untracked = few.then(|| unsafe { gpu.untracked() });
        let Copies {
            ahead: buffers,
            routed,
            kept: held,
            ..
        } = &mut *copies;
        let lane = held.as_ref().map_or(Lane::Copies, Kept::lane);
        let mut looked_up = LookedUp::new(gpu, &self.blocks, hashes, lane);
        let captures = self.captures(gpu, tokens.len(), ahead, tapping);
        let mut layers = Layers::new(on_gpu, &self.blocks, captures, tapping.layers());
        // The kept copies' upkeep runs while the GPU does the work queued before it.
        let keep_up = |held: &mut Option<Kept<'a>>, ran: usize, picked: &[Picked]| match held {
            Some(held) if few => held.keep_up(gpu, &self.blocks, ran, tokens.len(), picked),
            _ => Ok(()),
        };
        let mut picked = Vec::new();
        for (i, (block, [attention_norm, _])) in self.blocks.iter().zip(&on_gpu.norms).enumerate() {
            let tail = reaching(&self.config, block.layer, ahead);
            if tail == 0 {
                keep_up(held, i, &picked)?;
                return Ok(Read::default());
            }
            if tail < kept {
                let skip = kept - tail;
                streams = gpu.suffix(&streams, skip * width)?;
                last = last.without_first(gpu, skip, dim)?;
                handoff.keep_last(gpu, tail)?;
                kept = tail;
            }
            let skipped = u32::try_from(tokens.len() - kept).expect("passes fit in u32");
            looked_up.copy(i)?;
            // A large pass's streamed experts are copied a layer ahead, beside the work before them.
            let prefetched = match next.take() {
                Some(prefetched) => Some(prefetched),
                None if kept >= PREFETCH_TOKENS => {
                    let ids = self.ahead(gpu, block, held.as_ref().map(|held| &held.layers[i]));
                    Some(block.moe.prefetch(gpu, ids, &mut buffers[i % 2])?)
                }
                None => None,
            };
            let tap = tapping.of(block.layer);
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                last.add(kernels, &mut streams, attention_norm, eps)?;
                let hashes = hashes.expect("a model with an engram hashes");
                engram.apply_on_gpu(kernels, hashes, &*looked_up.take(i)?, &mut streams)?;
                probes::engram_done(block.layer);
            }
            if let Some(tap) = tap {
                last.add(kernels, &mut streams, attention_norm, eps)?;
                tapping.take_on_gpu(gpu, tap, &streams, width)?;
            }
            let started = layers.start(
                i,
                &mut streams,
                &last,
                Position(sequence.next.0 + skipped),
                &mut sequence.memory,
                &mut handoff,
            )?;
            keep_up(held, i, &picked)?;
            let copies = streamed(prefetched.as_ref(), routed, held.as_ref(), i);
            (last, picked) = layers.finish(i, started, copies)?;
            if let Some(tap) = tapping.picks_of(block.layer) {
                tapping.take_picks(tap, &handoff.picks(gpu)?);
            }
            // The next engram's rows go over before the next layer's experts, which would hold them up.
            looked_up.copy(i + 1)?;
            // Queued after the layer's uploads, which would otherwise wait behind the copy.
            if let Some(following) = self.blocks.get(i + 1)
                && reaching(&self.config, following.layer, ahead).min(kept) >= PREFETCH_TOKENS
            {
                let held = held.as_ref().map(|held| &held.layers[i + 1]);
                let ids = self.ahead(gpu, following, held);
                next = Some(
                    following
                        .moe
                        .prefetch(gpu, ids, &mut buffers[(i + 1) % 2])?,
                );
            }
        }
        head_start(ahead);
        // The head runs while the host takes in the last picks and what is tapped.
        let normed = self.collapse_on_gpu(on_gpu, &last, &mut streams, rows.first(kept))?;
        let queued = self.head_on_gpu(gpu, &normed, ahead)?;
        keep_up(held, self.blocks.len(), &picked)?;
        tapping.download(gpu)?;
        let read = self.read(queued.normed.values()?, queued.logits, ahead)?;
        gpu.report()?;
        Ok(read)
    }

    /// Queues the copies of the rows `normed` to the host and, with none of the prompt `ahead` and
    /// the head on `gpu`, of their logits.
    fn head_on_gpu<'g>(
        &self,
        gpu: &'g Gpu,
        normed: &CudaSlice<f32>,
        ahead: usize,
    ) -> Result<Queued<'g>, GpuError> {
        let logits = || gpu.queue_download(&*self.head.apply_on_gpu(gpu, normed)?);
        let here = ahead == 0 && self.head.is_on(gpu);
        Ok(Queued {
            logits: here.then(logits).transpose()?,
            normed: gpu.queue_download(normed)?,
        })
    }

    /// The rows `normed` of a pass and, with none of the prompt `ahead`, their logits: those
    /// `queued`, or else multiplied here.
    fn read(
        &self,
        normed: Vec<f32>,
        queued: Option<Download<f32>>,
        ahead: usize,
    ) -> Result<Read, GpuError> {
        let logits = match queued {
            Some(queued) => queued.values()?,
            None if ahead == 0 => {
                let mut logits = vec![0.0; normed.len() / self.config.dim * self.vocab()];
                self.head.apply(&normed, &mut logits);
                logits
            }
            None => Vec::new(),
        };
        Ok(Read { normed, logits })
    }

    /// The rows of `streams` from token `first` on, `last` added to them, collapsed and normalized
    /// for the head on the GPU of `on_gpu`.
    fn collapse_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        last: &Pending,
        streams: &mut CudaSlice<f32>,
        first: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let kernels = &on_gpu.kernels;
        let (output, c) = (last.output.as_deref(), &last.coefficients);
        let x = expand_and_collapse(kernels, output, streams, c, &on_gpu.norm, on_gpu.eps)?;
        match first {
            0 => Ok(x),
            _ => kernels.gpu.suffix(&x, first * self.config.dim),
        }
    }

    /// Whether a pass of `tokens` tokens on `gpu`, `ahead` more of the prompt after them, captures
    /// each block's work up to its routes into a graph.
    fn captures(&self, gpu: &Gpu, tokens: usize, ahead: usize, tapping: &Tapping) -> bool {
        // Picks are read between two blocks, where the next block's capture has replaced them; a
        // block's capture runs every token of the pass, so each block must reach them all.
        let reached = |block: &Block| reaching(&self.config, block.layer, ahead) >= tokens;
        tokens <= UNTRACKED_TOKENS
            && ahead == 0
            && self.blocks.iter().all(reached)
            && tapping.picks_none()
            && gpu.captures()
    }

    /// On the GPU of `kernels`, each of `tokens`' embedding in each copy of its stream.
    fn streams_on_gpu(
        &self,
        kernels: &Kernels,
        tokens: &[TokenId],
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let (dim, width) = (self.config.dim, self.config.hyper.copies * self.config.dim);
        let embeddings = gpu.upload(&self.embeddings(tokens))?;
        // SAFETY: the copies below write each copy's columns, together the whole width.
        let mut streams = unsafe { gpu.unwritten(tokens.len() * width) }?;
        let embedding = Columns {
            width: dim,
            offset: 0,
        };
        for copy in 0..self.config.hyper.copies {
            let to = Columns {
                width,
                offset: copy * dim,
            };
            kernels.copy_columns(&embeddings, embedding, &mut streams, to, dim)?;
        }
        Ok(streams)
    }

    /// Each of `tokens`' embedding, in each copy of its stream.
    fn embedded(&self, tokens: &[TokenId]) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let rows = self.embeddings(tokens);
        let mut stream = vec![0.0; tokens.len() * copies * dim];
        for (row, copies) in rows
            .chunks_exact(dim)
            .zip(stream.chunks_exact_mut(copies * dim))
        {
            for copy in copies.chunks_exact_mut(dim) {
                copy.copy_from_slice(row);
            }
        }
        stream
    }

    /// The embedding of each of `tokens`, one after another.
    fn embeddings(&self, tokens: &[TokenId]) -> Vec<f32> {
        let dim = self.config.dim;
        let matrix = self.embedding.matrix();
        let mut rows = vec![0.0; tokens.len() * dim];
        (tokens.par_iter().zip(rows.par_chunks_exact_mut(dim)))
            .for_each(|(token, row)| matrix.row(token.0 as usize, row));
        rows
    }

    /// Feeds `tokens` to `sequence` and gives the logits of the token after the last of them.
    ///
    /// # Panics
    ///
    /// When `tokens` is empty, a token is outside the vocabulary, `sequence` is not of this model,
    /// or the tokens take it past [`gpu_context`] on a GPU.
    pub fn forward(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        (self.forward_tapped(tokens, sequence, Rows::Last, Taps::default())).logits
    }

    /// Feeds `tokens` to `sequence` and gives the logits after each of them, a row of
    /// [`Model::vocab`] values a token.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_each(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        (self.forward_tapped(tokens, sequence, Rows::Each, Taps::default())).logits
    }

    /// Feeds `tokens` to `sequence` and gives the logits after the `rows` tokens, and what `taps`
    /// take.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`], and when `taps` take more tokens than `tokens`, or a layer the model
    /// lacks or one that runs only the last tokens of a pass.
    pub fn forward_tapped(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        taps: Taps,
    ) -> Tapped {
        assert!(!tokens.is_empty(), "a chunk holds a token");
        assert!(taps.tokens <= tokens.len(), "taps of the chunk's tokens");
        probes::forward_start(tokens.len(), sequence.next);
        let passes = |sequence: &mut Sequence| {
            let (mut read, mut hidden, mut picks) = (Read::default(), Vec::new(), Vec::new());
            let mut rest = tokens;
            while !rest.is_empty() {
                let (pass, after) = rest.split_at(self.next_pass(sequence.next, rest.len()));
                let taken = taps.tokens.saturating_sub(after.len()).min(pass.len());
                let mut tapping = Tapping::new(taps, taken);
                match rows {
                    Rows::Last => {
                        read = self.pass(pass, sequence, after.len(), rows, &mut tapping);
                    }
                    Rows::Each => {
                        // Every block runs each token whose row the head reads.
                        let each = self.pass(pass, sequence, 0, rows, &mut tapping);
                        let rows = each.normed.len() / self.config.dim;
                        assert_eq!(rows, pass.len(), "a row a token");
                        read.append(each);
                    }
                }
                if !tapping.is_empty() {
                    hidden.extend(tapping.hidden(self.config.hyper.copies, self.config.dim));
                    picks.extend(tapping.token_picks());
                }
                rest = after;
            }
            (read, hidden, picks)
        };
        let engrams: Vec<&Engram> = self
            .blocks
            .iter()
            .filter_map(|b| b.engram.as_ref())
            .collect();
        let (Read { normed, logits }, hidden, picks) = match &self.ngrams {
            Some(ngrams) if !engrams.is_empty() => {
                let hashes = ngrams.hash(tokens, &mut sequence.lookback.clone());
                engram::reading_ahead(&engrams, &hashes, || passes(sequence))
            }
            _ => passes(sequence),
        };
        probes::head_done();
        probes::forward_done(tokens.len());
        Tapped {
            logits,
            normed,
            hidden,
            picks,
        }
    }

    /// The keys a draft reads at `layer` after the last token `sequence` holds: the layer's
    /// window, oldest first, then the compressed keys the layer reads at `picks`, as stored.
    ///
    /// # Panics
    ///
    /// When `sequence` holds no token or is not of this model, the model lacks `layer`, a pick is
    /// past the compressed keys, or the GPU cannot hand the keys over.
    #[must_use]
    pub fn context(&self, sequence: &Sequence, layer: usize, picks: &[usize]) -> Vec<f32> {
        let block = (self.blocks.iter().find(|block| block.layer == layer)).expect("the layer");
        let last = Position(sequence.next.0.checked_sub(1).expect("a token held"));
        let memory = &sequence.memory;
        (block.attention.context(memory, last, picks, self.gpu())).expect("the GPU's keys")
    }

    /// Feeds `tokens` to `sequence` in one pass through the blocks, `ahead` more of the prompt
    /// after them, into `tapping`; gives the `rows` tokens' streams collapsed and normalized for
    /// the head, and with no more after them their logits.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping,
    ) -> Read {
        let hashes = self
            .ngrams
            .as_ref()
            .map(|n| n.hash(tokens, &mut sequence.lookback));
        // A short pass right after a mark keeps what a cut takes its groups back from.
        let marked = (sequence.marks.last()).is_some_and(|mark| mark.at == sequence.next);
        (sequence.memory).keep_recent(marked && tokens.len() <= KEPT_TOKENS);
        let hashes = hashes.as_ref();
        let read = if let Some(on_gpu) = &self.on_gpu {
            // A few tokens' layers ask the crew for their host experts in quick succession.
            let _awake = (tokens.len() <= UNTRACKED_TOKENS).then(|| crew().awake());
            (self.run_on_gpu(on_gpu, tokens, hashes, sequence, ahead, rows, tapping))
                .expect("the GPU runs the blocks")
        } else {
            let normed = self.run(tokens, hashes, sequence, ahead, rows, tapping);
            (self.read(normed, None, ahead)).expect("nothing is on its way")
        };
        let fed = u32::try_from(tokens.len()).expect("passes fit in u32");
        sequence.next = Position(sequence.next.0 + fed);
        read
    }
}

impl Block<'_> {
    /// Runs the tokens of `stream` through attention, its copies collapsed by `pre`, then through
    /// the experts; gives the weights that collapse the copies for the next block.
    fn forward(
        &self,
        stream: &mut [f32],
        pre: &[f32],
        start: Position,
        memory: &mut Memory,
        handoff: &mut Handoff,
        config: &Config,
    ) -> Vec<f32> {
        let attend = |x: &[f32], out: &mut [f32]| {
            self.attention.forward(x, start, memory, handoff, out);
        };
        self.around(stream, pre, config, attend, None)
    }

    /// Runs the tokens of `stream` through `attend`, its copies collapsed by `pre`, then through
    /// the experts, on the GPU of `kernels` where their router is; gives the weights that
    /// collapse the copies for the next block.
    fn around(
        &self,
        stream: &mut [f32],
        pre: &[f32],
        config: &Config,
        attend: impl FnOnce(&[f32], &mut [f32]),
        kernels: Option<&Kernels>,
    ) -> Vec<f32> {
        let (copies, eps) = (config.hyper.copies, config.norm_eps);
        let tokens = stream.len() / (copies * config.dim);
        probes::attention_start(self.layer, tokens);
        let attention_mixes = self.attention_hyper.mix(stream);
        let x = collapsed(stream, pre, copies, &self.attention_norm, eps);
        let mut out = vec![0.0; x.len()];
        attend(&x, &mut out);
        expand(&attention_mixes, &out, stream);
        probes::attention_done(self.layer);
        probes::moe_start(self.layer, tokens);
        let moe_mixes = self.moe_hyper.mix(stream);
        // The experts read the copies as attention's coefficients collapse them.
        let x = collapsed(stream, &pres(&attention_mixes), copies, &self.moe_norm, eps);
        match kernels.filter(|kernels| self.moe.routes_on(kernels.gpu)) {
            Some(kernels) => self.experts_on_gpu(kernels, &x, &mut out),
            None => self.moe.apply(&x, &mut out),
        }
        expand(&moe_mixes, &out, stream);
        probes::moe_done(self.layer);
        pres(&moe_mixes)
    }
}

impl Block<'_> {
    /// The experts' outputs for the tokens of `x` into `out`, run on the GPU of `kernels` as a
    /// pass there runs them: one upload, one queue, one download.
    fn experts_on_gpu(&self, kernels: &Kernels, x: &[f32], out: &mut [f32]) {
        let gpu = kernels.gpu;
        let x = gpu.upload(x).expect("the GPU takes the tokens");
        let (sums, _) =
            (self.moe.apply_on_gpu(&kernels.rows, &x, None)).expect("the GPU runs the experts");
        out.copy_from_slice(&gpu.download(&sums).expect("the GPU gives the sums"));
    }
}

/// A block's work queued up to its routes, and what the rest of the block reads of it.
struct Started<'g> {
    /// The experts' input.
    x: TokenFloats,
    /// The coefficients of the experts' hyper-connection.
    mixes: Buffer<f32>,
    experts: Early<'g>,
}

impl Block<'_> {
    /// [`Block::forward`] with `streams` on the GPU of `on_gpu`, after `output` of the block before
    /// is added to them by its `coefficients`, as far as it goes before its routes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's state and the pass's"
    )]
    fn start_on_gpu<'g>(
        &self,
        on_gpu: &OnGpu<'g>,
        streams: &mut CudaSlice<f32>,
        output: Option<&CudaSlice<f32>>,
        coefficients: &CudaSlice<f32>,
        start: Position,
        memory: &mut Memory,
        handoff: &mut GpuHandoff,
    ) -> Result<Started<'g>, GpuError> {
        let (kernels, vectors) = (&on_gpu.kernels, &on_gpu.attention[self.layer]);
        let attend = |x: Tokens| {
            (self.attention).forward_on_gpu(kernels, vectors, x, start, memory, handoff)
        };
        self.start_around(on_gpu, streams, output, coefficients, attend)
    }

    /// [`Block::around`] with `streams` on the GPU of `on_gpu`, after `output` of the block before
    /// is added to them by its `coefficients`, as far as it goes before its routes.
    fn start_around<'g>(
        &self,
        on_gpu: &OnGpu<'g>,
        streams: &mut CudaSlice<f32>,
        output: Option<&CudaSlice<f32>>,
        coefficients: &CudaSlice<f32>,
        attend: impl FnOnce(Tokens) -> Result<Buffer<f32>, GpuError>,
    ) -> Result<Started<'g>, GpuError> {
        let (kernels, eps) = (&on_gpu.kernels, on_gpu.eps);
        let [attention_norm, moe_norm] = &on_gpu.norms[self.layer];
        let next = &self.attention_hyper;
        // Attention's lane takes in its hyper-connection's mix, as on the host.
        let tokens = streams.len() / (COPIES * attention_norm.len());
        probes::attention_start(self.layer, tokens);
        let step = Step {
            kernels,
            coefficients,
            weight: attention_norm,
            eps,
        };
        let rounded = self.attention.reads_int8(kernels.gpu, tokens);
        let (_, attention_mixes, output) =
            step.mix_beside(output, streams, next, rounded, |x| attend(x.tokens()))?;
        probes::attention_done(self.layer);
        probes::moe_start(self.layer, tokens);
        // The experts read the copies as attention's coefficients collapse them.
        let step = Step {
            coefficients: &attention_mixes,
            weight: moe_norm,
            ..step
        };
        let rounded = self.moe.reads_int8(kernels.gpu, tokens);
        let start = |x: &TokenFloats| self.moe.start_on_gpu(&kernels.rows, x.tokens());
        let (x, mixes, experts) =
            step.mix_beside(Some(&output), streams, &self.moe_hyper, rounded, start)?;
        Ok(Started { x, mixes, experts })
    }

    /// The rest of the block after `started`, once its routes are back; gives the experts' output
    /// and coefficients, and the experts its tokens picked.
    fn finish_on_gpu(
        &self,
        on_gpu: &OnGpu,
        started: Started,
        streamed: Option<Streamed>,
    ) -> Result<(Pending, Vec<Picked>), GpuError> {
        let Started { x, mixes, experts } = started;
        let (output, picked) =
            (self.moe).finish_on_gpu(&on_gpu.kernels.rows, x.tokens(), experts, streamed)?;
        probes::moe_done(self.layer);
        let pending = Pending {
            output: Some(output),
            coefficients: mixes,
        };
        Ok((pending, picked))
    }
}

/// A pass's blocks on the GPU of `on_gpu`, run in turn; where the pass captures, each block's work
/// up to its routes goes into its graph while the block before waits for its routes, and is
/// launched once that block's work is queued.
struct Layers<'p, 'a> {
    on_gpu: &'p OnGpu<'a>,
    blocks: &'p [Block<'a>],
    /// Each block's graph, where the pass captures.
    graphs: Option<MutexGuard<'p, Vec<Graph>>>,
    /// The next block's work up to its routes, captured into its graph.
    captured: Option<Started<'a>>,
    /// The layers whose input the pass taps, which the pass adds to the streams ahead of them.
    tapped: &'p [usize],
}

impl<'p, 'a> Layers<'p, 'a> {
    fn new(
        on_gpu: &'p OnGpu<'a>,
        blocks: &'p [Block<'a>],
        captures: bool,
        tapped: &'p [usize],
    ) -> Self {
        let graphs = (on_gpu.graphs.lock()).unwrap_or_else(PoisonError::into_inner);
        Self {
            on_gpu,
            blocks,
            graphs: captures.then_some(graphs),
            captured: None,
            tapped,
        }
    }

    /// Queues block `i` up to its routes on `streams`, after `last` is added to them, and captures
    /// the same work of the block after it when the pass captures.
    fn start(
        &mut self,
        i: usize,
        streams: &mut CudaSlice<f32>,
        last: &Pending,
        start: Position,
        memory: &mut Memory,
        handoff: &mut GpuHandoff,
    ) -> Result<Started<'a>, GpuError> {
        let (on_gpu, block) = (self.on_gpu, &self.blocks[i]);
        let gpu = on_gpu.kernels.gpu;
        let started =
            if let (Some(started), Some(graphs)) = (self.captured.take(), &mut self.graphs) {
                gpu.launch(&mut graphs[i])?;
                started
            } else {
                let (output, c) = (last.output.as_deref(), &last.coefficients);
                block.start_on_gpu(on_gpu, streams, output, c, start, memory, handoff)?
            };
        if let (Some(graphs), Some(following)) = (&mut self.graphs, self.blocks.get(i + 1)) {
            // An engram's step and a tap add the output to the streams ahead of their block.
            let added = following.engram.is_some() || self.tapped.contains(&following.layer);
            let output = (!added)
                .then(|| (started.experts.output()).expect("a single token's shared expert"));
            let (output, c) = (output.map(|o| &**o), &started.mixes);
            let work =
                || following.start_on_gpu(on_gpu, streams, output, c, start, memory, handoff);
            self.captured = Some(gpu.capture(&mut graphs[i + 1], work)?);
        }
        Ok(started)
    }

    /// The rest of block `i` after the work `started`; gives the experts' output and coefficients,
    /// and the experts its tokens picked.
    fn finish(
        &self,
        i: usize,
        started: Started,
        streamed: Option<Streamed>,
    ) -> Result<(Pending, Vec<Picked>), GpuError> {
        self.blocks[i].finish_on_gpu(self.on_gpu, started, streamed)
    }
}

/// How many of the prompt's last tokens, `ahead` of them after the pass, the block `layer` runs:
/// past the last block that compresses or looks up, tokens reach the end through windows.
fn reaching(config: &Config, layer: usize, ahead: usize) -> usize {
    let writes = |l: &config::Layer| {
        l.engram
            || matches!(
                l.attention,
                config::Attention::Compressed {
                    compresses: true,
                    ..
                }
            )
    };
    match config.layers.iter().rposition(writes) {
        Some(last) if layer > last => {
            (config.attention.window * (config.layers.len() - layer)).saturating_sub(ahead)
        }
        _ => usize::MAX,
    }
}

/// The rows each engram of a pass looks up, on the GPU, copied on `lane`: among the experts' copies
/// ahead of those of its layer and the layer before.
struct LookedUp<'m, 'b> {
    gpu: &'m Gpu,
    blocks: &'m [Block<'b>],
    hashes: Option<&'m Hashes>,
    lane: Lane,
    /// Each block's rows, once their copy is queued.
    rows: Vec<Option<Buffer<f32>>>,
}

impl<'m, 'b> LookedUp<'m, 'b> {
    fn new(gpu: &'m Gpu, blocks: &'m [Block<'b>], hashes: Option<&'m Hashes>, lane: Lane) -> Self {
        let rows = blocks.iter().map(|_| None).collect();
        Self {
            gpu,
            blocks,
            hashes,
            lane,
            rows,
        }
    }

    /// Queues the copy of block `i`'s rows, unless it is queued or the block has no engram.
    fn copy(&mut self, i: usize) -> Result<(), GpuError> {
        let engram = self.blocks.get(i).and_then(|block| block.engram.as_ref());
        if let (Some(engram), Some(hashes), Some(rows @ None)) =
            (engram, self.hashes, self.rows.get_mut(i))
        {
            *rows = Some(engram.look_up_on_gpu(self.gpu, hashes, self.lane)?);
        }
        Ok(())
    }

    /// Block `i`'s rows, their copy queued.
    fn take(&mut self, i: usize) -> Result<Buffer<f32>, GpuError> {
        self.copy(i)?;
        Ok(self.rows[i].take().expect("rows for each engram"))
    }
}

/// Weights for `tokens` tokens, `stride` a token, that read the first copy alone, as the first
/// attention does.
fn first_alone(tokens: usize, stride: usize) -> Vec<f32> {
    let mut weights = vec![0.0; tokens * stride];
    weights
        .iter_mut()
        .step_by(stride)
        .for_each(|weight| *weight = 1.0);
    weights
}

/// What the head reads of a pass, on its way to the host, as are the logits it gives on the GPU.
struct Queued<'g> {
    normed: Download<'g, f32>,
    logits: Option<Download<'g, f32>>,
}

/// What the head reads of a pass and gives for it.
#[derive(Debug, Default)]
struct Read {
    /// Rows collapsed and normalized.
    normed: Vec<f32>,
    /// Their logits, once every token of the prompt is run.
    logits: Vec<f32>,
}

impl Read {
    /// Puts the rows of the pass after behind its own.
    fn append(&mut self, after: Read) {
        if self.normed.is_empty() {
            *self = after;
        } else {
            self.normed.extend(after.normed);
            self.logits.extend(after.logits);
        }
    }
}

/// The tokens of a forward whose logits it gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    Last,
    Each,
}

impl Rows {
    /// The first of these among `tokens` tokens.
    const fn first(self, tokens: usize) -> usize {
        match self {
            Self::Last => tokens - 1,
            Self::Each => 0,
        }
    }
}

/// Opens the head's lane in a forward's last pass, which has none of the prompt `ahead`: the head
/// reads that pass alone.
fn head_start(ahead: usize) {
    if ahead == 0 {
        probes::head_start();
    }
}

/// Each token's `pre` weights, in turn.
fn pres(mixes: &[Mix]) -> Vec<f32> {
    mixes.iter().flat_map(Mix::pre).copied().collect()
}

/// Each token's `copies` copies in `stream` collapsed by its weights in `pre`, then normalized by
/// `weight`.
fn collapsed(stream: &[f32], pre: &[f32], copies: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let dim = weight.len();
    let mut one = vec![0.0; dim];
    let mut out = vec![0.0; stream.len() / copies];
    let per_token = stream
        .chunks_exact(copies * dim)
        .zip(pre.chunks_exact(copies))
        .zip(out.chunks_exact_mut(dim));
    for ((token, pre), out) in per_token {
        collapse(token, pre, &mut one);
        rms_norm(&one, weight, eps, out);
    }
    out
}

/// Writes each token's new copies into `stream`: its sublayer output in `out` and its old copies,
/// mixed as `mixes` give.
fn expand(mixes: &[Mix], out: &[f32], stream: &mut [f32]) {
    let dim = out.len() / mixes.len();
    let width = stream.len() / mixes.len();
    let mut residual = vec![0.0; width];
    let per_token = mixes
        .iter()
        .zip(out.chunks_exact(dim))
        .zip(stream.chunks_exact_mut(width));
    for ((mix, x), copies) in per_token {
        residual.copy_from_slice(copies);
        mix.expand(x, &residual, copies);
    }
}
