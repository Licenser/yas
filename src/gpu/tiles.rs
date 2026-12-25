//! Which form of a kernel's tiles runs the soonest on a GPU. The forms give the same floats, so those of each
//! shape of a model's matrices are timed once, between answers, and its launches take the soonest from then on.

#[cfg(test)]
mod tests;

use super::launches::Launched;
use super::{
    Buffer, Bytes, Gpu, GpuError, GpuMatrix, GroupedKernels, INT8_BLOCKS, INT8_ROWS, INT8_WIDE,
    Kind, Lane, Slice, int8_row_bytes,
};
use crate::backend::{Grouped, Many, TileForm};
use crate::quant::WeightType;
use crate::timings::Timings;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock, MutexGuard, PoisonError};
use std::time::Duration;

/// How often each form is timed with a count of tiles, in turn with the others.
const TURNS: usize = 7;

/// The turns in which a form took less time than the one launches begin with, for it to replace that one: all
/// but one, as something else on the GPU or its host may lengthen a time.
const LESS: usize = TURNS - 1;

/// The most rounds of blocks that a timed launch fills the GPU with: a longer one is more rounds of the same.
const ROUNDS: u32 = 16;

/// The rounds of blocks that the launches of one time come to, at least.
const TIMED_ROUNDS: u32 = 2;

/// Bytes of the most matrices that timed launches multiply in turn: as many as the largest caches of GPUs hold.
const STAND_IN: usize = 128 << 20;

/// Random bytes that stand-ins repeat: kernels that look weights up find them as spread as a model's.
static SCATTERED: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let mut bytes = vec![0; 1 << 20];
    StdRng::seed_from_u64(0).fill_bytes(&mut bytes);
    bytes
});

/// Tiles of 128 tokens in a launch, of all its matrices together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TileCount(pub u32);

impl TileCount {
    /// Those that hold `tokens` tokens of one matrix.
    // TODO: tell apart how full the last tile is: a 2080 Ti took 200 tokens up to 5% longer in one of 256.
    pub(super) const fn holding(tokens: u32) -> Self {
        Self(tokens.div_ceil(INT8_WIDE))
    }
}

/// The launches that a form is chosen for together: of matrices of one type and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TileShape {
    pub launched: Launched,
    #[serde(rename = "type")]
    pub kind: WeightType,
    pub rows: u32,
    pub columns: u32,
    /// The parts that the columns of each matrix are split into.
    pub parts: u32,
}

impl TileShape {
    /// Of launches of `matrix`, or of several like it as `launched` says, where its weights are of a type.
    pub(super) fn of(launched: Launched, matrix: &GpuMatrix) -> Option<Self> {
        Some(Self {
            launched,
            kind: matrix.kind()?,
            rows: matrix.rows.unsigned_abs(),
            columns: matrix.cols.unsigned_abs(),
            parts: match launched {
                Launched::Alone => matrix.column_parts,
                // Launches of many matrices split none.
                Launched::Together => 1,
            },
        })
    }

    /// Blocks of a launch of `tiles` tiles.
    const fn blocks(&self, TileCount(tiles): TileCount) -> u32 {
        self.rows.div_ceil(INT8_ROWS) * tiles * self.parts
    }

    /// Bytes of one of the matrices.
    fn bytes(&self) -> usize {
        let layout = self.kind.format().layout();
        self.rows as usize * (self.columns as usize / layout.block * layout.bytes)
    }
}

/// The form that launches of a shape take from each count of tiles on, the fewest first.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Soonest(Vec<(TileCount, TileForm)>);

impl Soonest {
    /// The form of a launch of `tiles` tiles: that of the nearest fewer ones, or of the fewest.
    fn at(&self, tiles: TileCount) -> Option<TileForm> {
        let reached = self.0.iter().rev().find(|(from, _)| *from <= tiles);
        reached.or(self.0.first()).map(|(_, form)| *form)
    }

    /// Adds that launches take `form` from `tiles` tiles on, more than those known.
    fn push(&mut self, tiles: TileCount, form: TileForm) {
        if self.0.last().is_none_or(|(_, last)| *last != form) {
            self.0.push((tiles, form));
        }
    }

    /// Its forms, once each stands after fewer tiles than the next.
    fn forms(&self) -> Option<impl Iterator<Item = TileForm>> {
        let ordered = self.0.is_sorted_by(|(a, _), (b, _)| a < b);
        (ordered && !self.0.is_empty()).then(|| self.0.iter().map(|(_, form)| *form))
    }
}

/// What a GPU knows of the forms of its tiles.
#[derive(Default)]
pub(super) struct Tiles {
    soonest: BTreeMap<TileShape, Soonest>,
    /// The shapes whose forms are yet to be timed.
    lacking: BTreeSet<TileShape>,
    timing: Option<Timing>,
    /// The shapes that the GPU had no room to time.
    passed: BTreeSet<TileShape>,
}

impl Tiles {
    /// The soonest form of a launch of `tiles` tiles of `shape`, which is to be timed where it is not known.
    fn soonest(&mut self, shape: TileShape, tiles: TileCount) -> Option<TileForm> {
        if let Some(known) = self.soonest.get(&shape) {
            return known.at(tiles);
        }
        self.expect(shape);
        None
    }

    /// Has `shape` timed, unless it was or is.
    fn expect(&mut self, shape: TileShape) {
        let timing = (self.timing.as_ref()).is_some_and(|timing| timing.shape == shape);
        if !timing && !self.soonest.contains_key(&shape) && !self.passed.contains(&shape) {
            self.lacking.insert(shape);
        }
    }

    /// Takes what was timed of `shape` before.
    fn know(&mut self, shape: TileShape, soonest: Soonest) {
        self.lacking.remove(&shape);
        self.soonest.insert(shape, soonest);
    }

    /// Ends `timing`, which the GPU had no room for where it timed nothing.
    fn end(&mut self, timing: Timing) {
        if timing.soonest.0.is_empty() {
            self.passed.insert(timing.shape);
        } else {
            self.soonest.insert(timing.shape, timing.soonest);
        }
    }
}

/// What was timed of a form with a count of tiles.
#[derive(Clone, Debug, Default)]
struct Timed {
    times: Timings<TURNS, TURNS>,
    /// Its time in the turn under way.
    last: Duration,
    /// The turns in which it took less than the first form.
    less: usize,
}

/// The forms of one shape as they are timed, a launch after another.
#[derive(Clone, Debug)]
struct Timing {
    shape: TileShape,
    /// The counts of tiles yet to time, the next one last, each with the forms of its launches, the one that
    /// they begin with first.
    left: Vec<(TileCount, Vec<TileForm>)>,
    /// What was timed of each form with the next of them.
    timed: Vec<Timed>,
    runs: usize,
    soonest: Soonest,
}

impl Timing {
    /// Of `shape` with each of `counts`, the fewest tiles first, in its forms.
    fn new(shape: TileShape, mut counts: Vec<(TileCount, Vec<TileForm>)>) -> Self {
        counts.reverse();
        let mut timing = Self {
            shape,
            left: counts,
            timed: Vec::new(),
            runs: 0,
            soonest: Soonest::default(),
        };
        timing.settle();
        timing
    }

    /// Passes over the counts whose launches have one form, up to the next one to time.
    fn settle(&mut self) {
        while let Some((tiles, forms)) = self.left.pop_if(|(_, forms)| forms.len() == 1) {
            self.soonest.push(tiles, forms[0]);
        }
        let forms = self.left.last().map_or(0, |(_, forms)| forms.len());
        (self.timed, self.runs) = (vec![Timed::default(); forms], 0);
    }

    /// The next launch to time: its tiles, and its form by its place among those of the count.
    fn next(&self) -> Option<(TileCount, usize, TileForm)> {
        let (tiles, forms) = self.left.last()?;
        let (turn, place) = (self.runs / forms.len(), self.runs % forms.len());
        // Every other turn goes backwards, so that a GPU whose clock changes favours no form.
        let place = if turn.is_multiple_of(2) {
            place
        } else {
            forms.len() - 1 - place
        };
        Some((*tiles, place, forms[place]))
    }

    /// Learns that the next launch took `time`, its form at `place`.
    fn learn(&mut self, place: usize, time: Duration) {
        let timed = &mut self.timed[place];
        timed.times.push(time.as_secs_f64());
        timed.last = time;
        self.runs += 1;
        if !self.runs.is_multiple_of(self.timed.len()) {
            return;
        }
        let first = self.timed[0].last;
        (self.timed.iter_mut()).for_each(|timed| timed.less += usize::from(timed.last < first));
        if self.runs == TURNS * self.timed.len()
            && let Some((tiles, forms)) = self.left.pop()
        {
            self.soonest.push(tiles, forms[quickest(&self.timed)]);
            self.settle();
        }
    }
}

/// The place of the form that typically took the least time among those that took less than the first in
/// [`LESS`] turns, and the first where none did.
fn quickest(timed: &[Timed]) -> usize {
    let typical = |place: &usize| timed[*place].times.typical().unwrap_or(f64::INFINITY);
    (0..timed.len())
        .filter(|&place| timed[place].less >= LESS)
        .min_by(|a, b| typical(a).total_cmp(&typical(b)))
        .unwrap_or(0)
}

/// Whether a launch of `tiles` tiles of a matrix of `rows` rows begins in tiles of 256 tokens: where it has more
/// than one tile, whose blocks fill a GPU's `multiprocessors` `rounds` times or more.
pub(super) fn begins_wider(
    rows: u32,
    TileCount(tiles): TileCount,
    rounds: u32,
    multiprocessors: u32,
) -> bool {
    tiles > 1 && rows.div_ceil(INT8_ROWS) * tiles >= rounds * multiprocessors
}

/// Matrices of a shape and tokens for them, all of random bytes, which timed launches multiply.
struct StandIn {
    matrices: Vec<GpuMatrix>,
    rounded: Buffer<u8>,
    tokens: u32,
    out: Buffer<f32>,
    /// The first token and the count that each matrix of a launch of many reads.
    spans: Vec<(usize, usize)>,
}

impl Gpu {
    /// The form that a launch of `tiles` tiles of `shape` takes: the soonest as timed, and until then the one
    /// that the architecture's backend names.
    pub(super) fn tile_form(&self, shape: TileShape, tiles: TileCount) -> TileForm {
        let begun = self.begun_form(&shape, tiles);
        if !self.has_forms(&shape) {
            return begun;
        }
        self.tiles().soonest(shape, tiles).unwrap_or(begun)
    }

    /// The form that a launch of `tiles` tiles of `shape` takes before any is timed.
    fn begun_form(&self, shape: &TileShape, tiles: TileCount) -> TileForm {
        let Some(levels) = self.levels_of(shape.kind) else {
            return TileForm::Words;
        };
        match (shape.launched, &levels.many) {
            (
                Launched::Alone,
                Many::Wider {
                    rounds: Some(rounds),
                    ..
                },
            ) if begins_wider(shape.rows, tiles, *rounds, self.multiprocessors()) => {
                TileForm::Wider
            }
            (Launched::Alone, _) => levels.int8.wide.first_form(),
            (Launched::Together, _) => levels.int8.grouped_wide.first_form(),
        }
    }

    /// The forms of a launch of `tiles` tiles of `shape`, the one it begins with first.
    fn tile_forms(&self, shape: &TileShape, tiles: TileCount) -> Vec<TileForm> {
        let begun = self.begun_form(shape, tiles);
        // For the tokens of one tile of 128, one of 256 does the same work.
        let fits = |form: &TileForm| *form != TileForm::Wider || tiles > TileCount(1);
        let others = self
            .forms_of(shape)
            .filter(|form| *form != begun && fits(form));
        [begun].into_iter().chain(others).collect()
    }

    /// The forms that the GPU has kernels of for launches of `shape`.
    fn forms_of(&self, shape: &TileShape) -> impl Iterator<Item = TileForm> {
        let has = |form: &TileForm| {
            let Some(int8) = self.levels_of(shape.kind).map(|levels| &levels.int8) else {
                return false;
            };
            match shape.launched {
                Launched::Alone if *form == TileForm::Wider => self.wider_of(shape.kind).is_some(),
                Launched::Alone => int8.wide.of(*form).is_some(),
                Launched::Together => int8.grouped_wide.of(*form).is_some(),
            }
        };
        TileForm::ALL.into_iter().filter(has)
    }

    /// Whether launches of `shape` have more forms than one.
    fn has_forms(&self, shape: &TileShape) -> bool {
        self.forms_of(shape).nth(1).is_some()
    }

    /// Has the forms of launches of `matrix`, or of several like it as `launched` says, timed between answers, where such
    /// launches are in tiles of several forms and these were not timed.
    pub(crate) fn expect_tiles(&self, launched: Launched, matrix: &GpuMatrix) {
        let in_int8 = || self.int8_of(matrix).is_some();
        let grouped = |shape: &TileShape| {
            let levels = self.levels_of(shape.kind);
            levels.is_some_and(|levels| matches!(levels.grouped, Grouped::Tiles))
        };
        let shape = TileShape::of(launched, matrix).filter(|shape| {
            in_int8() && self.has_forms(shape) && (launched == Launched::Alone || grouped(shape))
        });
        if let Some(shape) = shape {
            self.tiles().expect(shape);
        }
    }

    /// Takes what was timed on a GPU like this one before; what does not fit its kernels is timed anew.
    pub fn know_tiles(&self, known: impl IntoIterator<Item = (TileShape, Soonest)>) {
        for (shape, soonest) in known {
            let has: Vec<TileForm> = self.forms_of(&shape).collect();
            if (soonest.forms()).is_some_and(|mut forms| forms.all(|form| has.contains(&form))) {
                self.tiles().know(shape, soonest);
            }
        }
    }

    /// The soonest forms of every shape timed so far, here or before.
    #[must_use]
    pub fn known_tiles(&self) -> BTreeMap<TileShape, Soonest> {
        self.tiles().soonest.clone()
    }

    /// Times one form of the tiles that are yet to be timed, and gives whether there was one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn time_tiles(&self) -> Result<bool, GpuError> {
        let begun = {
            let mut tiles = self.tiles();
            let next = |shape| Timing::new(shape, self.tile_counts(&shape));
            (tiles.timing.take()).or_else(|| tiles.lacking.pop_first().map(next))
        };
        let Some(mut timing) = begun else {
            return Ok(false);
        };
        if let Some((tiles, place, form)) = timing.next() {
            match self.time_tile(&timing.shape, tiles, form)? {
                Some(time) => timing.learn(place, time),
                // More tiles take more room still.
                None => timing.left.clear(),
            }
        }
        if timing.left.is_empty() {
            self.tiles().end(timing);
        } else {
            self.tiles().timing = Some(timing);
        }
        Ok(true)
    }

    /// The counts of tiles to time `shape` with, up to [`ROUNDS`] rounds of blocks and as many tokens as
    /// launches in tiles take, each with its forms.
    fn tile_counts(&self, shape: &TileShape) -> Vec<(TileCount, Vec<TileForm>)> {
        let most = ROUNDS * INT8_BLOCKS * self.multiprocessors();
        let decoded = match self.levels_of(shape.kind).map(|levels| &levels.many) {
            Some(Many::Decoded { from, .. }) if shape.launched == Launched::Alone => *from,
            _ => usize::MAX,
        };
        let taken = |tiles: &TileCount| {
            let tokens = (tiles.0 as usize - 1) * INT8_WIDE as usize + 1;
            tiles.0 == 1 || (shape.blocks(*tiles) <= most && tokens < decoded)
        };
        let doubled = (0..u32::BITS - 2).flat_map(|n| [2 << n, 3 << n]);
        ([1].into_iter().chain(doubled).map(TileCount))
            .take_while(taken)
            .map(|tiles| (tiles, self.tile_forms(shape, tiles)))
            .collect()
    }

    /// What a launch of `tiles` tiles of `shape` in `form` takes, `None` where the GPU has no room for it.
    fn time_tile(
        &self,
        shape: &TileShape,
        tiles: TileCount,
        form: TileForm,
    ) -> Result<Option<Duration>, GpuError> {
        let rounds = TIMED_ROUNDS * INT8_BLOCKS * self.multiprocessors();
        let launches = rounds.div_ceil(shape.blocks(tiles));
        let mut stand_in = match self.stand_in(shape, tiles, launches) {
            Ok(Some(stand_in)) => stand_in,
            Ok(None) => return Ok(None),
            Err(error) if error.is_full() => return Ok(None),
            Err(error) => return Err(error),
        };
        // The first keeps the GPU busy while the host queues the others.
        self.multiply(shape, form, &mut stand_in, 0)?;
        let ((), work) = self.time(Lane::Work, || {
            (1..=launches as usize).try_for_each(|n| self.multiply(shape, form, &mut stand_in, n))
        })?;
        self.synchronize()?;
        Ok(work.took()?.map(|took| took / launches))
    }

    /// Queues launch `n` of `stand_in`'s, of `shape` in `form`.
    fn multiply(
        &self,
        shape: &TileShape,
        form: TileForm,
        stand_in: &mut StandIn,
        n: usize,
    ) -> Result<(), GpuError> {
        let StandIn {
            matrices,
            rounded,
            tokens,
            out,
            spans,
        } = stand_in;
        let kernels = (self.levels_of(shape.kind).map(|levels| &levels.int8))
            .expect("a type with forms has int8 kernels");
        match shape.launched {
            Launched::Alone => {
                let (matrix, x) = (
                    &matrices[n % matrices.len()],
                    (&**rounded, *tokens as usize),
                );
                matrix.in_tiles(self, kernels, form, x, out)
            }
            Launched::Together => {
                let on: Vec<&GpuMatrix> = matrices.iter().collect();
                self.grouped_with(&on, spans, &|_| &**rounded, None, out, |_| {
                    GroupedKernels::tiles([kernels.grouped_wide.in_form(form), &kernels.grouped])
                })
            }
        }
    }

    /// What `launches` launches of `tiles` tiles of `shape` and one before them multiply, where the GPU has room
    /// for it.
    fn stand_in(
        &self,
        shape: &TileShape,
        TileCount(tiles): TileCount,
        launches: u32,
    ) -> Result<Option<StandIn>, GpuError> {
        let (bytes, tiles) = (shape.bytes(), tiles as usize);
        let most = match shape.launched {
            Launched::Alone => 1 + launches as usize,
            Launched::Together => tiles,
        };
        let count = (STAND_IN / bytes).clamp(1, most);
        let tokens = tiles * INT8_WIDE as usize;
        let row = int8_row_bytes(shape.columns as usize);
        let floats = tokens * shape.rows as usize;
        let parts = if shape.parts > 1 {
            shape.parts as usize + 1
        } else {
            1
        };
        let takes = count * bytes + tokens * row + floats * parts * size_of::<f32>();
        // Memory in pieces may hold less than is free.
        if self.available()? < Bytes(takes + takes / 4) {
            return Ok(None);
        }
        // SAFETY: the copies write every byte.
        let mut memory = unsafe { self.stream.alloc::<u8>(count * bytes) }?;
        // SAFETY: as above.
        let mut rounded = unsafe { self.unwritten::<u8>(tokens * row) }?;
        self.scatter(&mut memory)?;
        self.scatter(&mut rounded)?;
        let memory = Arc::new(memory);
        let side = |n: u32| i32::try_from(n).expect("a side that a matrix on the GPU has");
        let matrices = (0..count).map(|n| GpuMatrix {
            kind: Kind::Rows(shape.kind),
            rows: side(shape.rows),
            cols: side(shape.columns),
            memory: Arc::clone(&memory),
            at: n * bytes..(n + 1) * bytes,
            column_parts: shape.parts,
        });
        let first = |n: usize| (n * tiles).div_ceil(count) * INT8_WIDE as usize;
        let spans = (0..count).map(|n| (first(n), first(n + 1) - first(n)));
        Ok(Some(StandIn {
            matrices: matrices.collect(),
            rounded,
            tokens: u32::try_from(tokens).expect("tiles of a few rounds"),
            // SAFETY: the launches write the products, which nothing reads but the sum of their parts.
            out: unsafe { self.unwritten(floats) }?,
            spans: spans.collect(),
        }))
    }

    /// Queues copies of [`SCATTERED`] over all of `to`.
    fn scatter(&self, to: &mut Slice<u8>) -> Result<(), GpuError> {
        let (scattered, len) = (self.upload(&SCATTERED)?, to.len());
        for from in (0..len).step_by(scattered.len()) {
            let until = len.min(from + scattered.len());
            self.copy_into(
                &scattered.slice(..until - from),
                &mut to.slice_mut(from..until),
            )?;
        }
        Ok(())
    }

    /// What is known of the forms of its tiles.
    fn tiles(&self) -> MutexGuard<'_, Tiles> {
        self.tiles.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
