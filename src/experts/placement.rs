//! Where a model's routed experts go: the hottest onto the GPUs in their order, the rest in memory, and
//! what is too much for a limit stays on disk.

#[cfg(test)]
mod tests;

use crate::experts::Owner;
use crate::experts::limits::{AHEAD_SHARE, MOST_ARRIVING};
use crate::experts::matrices::Matrices;
use crate::gpu::{Bytes, Gpu, GpuError, GpuMatrix, Launched, Slot};
use crate::host;
use crate::matrix::Matrix;
use crate::model_files::{ModelFiles, NumberFormat};
use crate::pass::length::largest;
use crate::threads::crew;
use crate::weights::plan::{Placed, Plan, Planned, ReadError};
use crate::weights::{Weights, read_in};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;

/// Bytes of host memory locked for the GPUs to a byte of the page tables each GPU keeps of it: an
/// 8-byte entry a page.
pub(crate) fn locked_per_table_byte() -> usize {
    host::page() / 8
}

/// What a GPU may cut a matrix along to spread its products of many tokens over its blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    /// Its rows, so that each sum adds the columns in one order.
    Rows,
    /// Its columns too, as `GpuMatrix::split_columns` says, which is quicker where rows are few
    /// and changes the last bits of the sums.
    Columns,
}

impl Cut {
    /// `matrix` with its products on `gpu` cut so.
    fn of(self, gpu: &Gpu, mut matrix: GpuMatrix) -> GpuMatrix {
        if self == Self::Columns {
            matrix.split_columns(gpu);
        }
        matrix
    }
}

/// A model's weights, each beside its place in a [`Plan`].
pub(crate) struct PlannedWeights<'w, 'a>(Vec<(&'w mut Weights<'a>, Planned)>);

/// Reads those of `routers` that are f32 in `files` and copies them onto `gpu`, their products
/// cut as `cut` says: in BF16 where it has all their values, so that a token reads half the bytes.
///
/// # Errors
///
/// [`ReadError`] when a router cannot be read or the GPU cannot hold it.
pub(crate) fn place_routers<'w, 'a: 'w>(
    files: &'a ModelFiles,
    gpu: &'a Gpu,
    routers: impl IntoIterator<Item = &'w mut Weights<'a>>,
    cut: Cut,
) -> Result<(), ReadError> {
    let f32_in_files = |router: &&mut Weights| {
        (router.mapped()).is_some_and(|matrix| matrix.kind() == NumberFormat::F32)
    };
    let mut routers: Vec<_> = routers.into_iter().filter(f32_in_files).collect();
    read_in(files, routers.iter_mut().map(|router| &mut **router))?;
    let read = routers.iter().map(|router| in_memory(router)).collect();
    let halves = crew().map(read, |router| router.in_bf16());
    for (router, halves) in routers.into_iter().zip(halves) {
        let read = in_memory(router);
        let dims = [read.cols() as u64, read.rows() as u64];
        let narrow = halves.as_ref().map(|halves| {
            Matrix::new(NumberFormat::BF16, &dims, halves).expect("the router's shape")
        });
        let copy = gpu.matrix(narrow.as_ref().unwrap_or(&read));
        *router = Weights::Gpu(gpu, cut.of(gpu, copy.map_err(ReadError::Gpu)?));
    }
    Ok(())
}

/// The matrix of `weights` that were read into memory.
fn in_memory<'w>(weights: &'w Weights) -> Matrix<'w> {
    let Weights::Host(read) = weights else {
        unreachable!("the weights are read into memory");
    };
    read.matrix()
}

/// Places those of `weights` that are still in the model's files, or yet to be made of them, on `gpu`,
/// their products cut as `cut` says, or in memory without one; the changes to any of `weights` go there
/// at once.
///
/// # Errors
///
/// As [`Gpu::reserve`].
pub(crate) fn plan_weights<'w, 'a: 'w>(
    plan: &mut Plan<'a>,
    gpu: Option<&'a Gpu>,
    weights: impl IntoIterator<Item = &'w mut Weights<'a>>,
    cut: Cut,
) -> Result<PlannedWeights<'w, 'a>, GpuError> {
    let mut planned = Vec::new();
    for weights in weights {
        let weights = weights.place_change(gpu)?;
        if let Weights::Made(made) = weights {
            *weights = made.place(gpu)?;
            if let (Weights::Gpu(gpu, matrix), Cut::Columns) = (&mut *weights, cut) {
                matrix.split_columns(gpu);
            }
        } else if let Some(matrix) = weights.mapped() {
            planned.push((weights, plan_matrix(plan, gpu, matrix, cut)?));
        }
    }
    Ok(PlannedWeights(planned))
}

impl<'a> PlannedWeights<'_, 'a> {
    /// Takes each of the weights from its place in `read`.
    pub(crate) fn settle(self, read: &mut Placed<'a>) {
        for (weights, planned) in self.0 {
            *weights = read.take(planned);
        }
    }
}

/// Places `matrix` on `gpu`, its products cut as `cut` says, or in memory without one.
fn plan_matrix<'a>(
    plan: &mut Plan<'a>,
    gpu: Option<&'a Gpu>,
    matrix: Matrix<'a>,
    cut: Cut,
) -> Result<Planned, GpuError> {
    let Some(gpu) = gpu else {
        return Ok(plan.memory(matrix));
    };
    let copy = cut.of(gpu, gpu.reserve(&matrix)?);
    gpu.expect_tiles(Launched::Alone, &copy);
    Ok(plan.gpu_in(gpu, matrix, copy))
}

/// What a GPU gives experts of its memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct Room {
    /// The bytes they take for good.
    pub(super) bytes: Bytes,
    /// The bytes that copies of others take between long passes, which memory holds meanwhile.
    pub(super) lent: Bytes,
}

/// Where an expert lies: on a card, in memory, or in both; on disk alone if in neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Seat {
    pub(super) card: Option<usize>,
    pub(super) memory: bool,
}

/// The passes whose arriving experts find others ready to make way, unless told otherwise, while
/// the next to leave are copied back to memory.
// TODO: have yas find how many second copies pay.
const PASSES: usize = 8;

/// The layers whose experts memory has places for at least, where some stay on disk: the one that runs,
/// those beside it, whose copies may be on their way, and one whose experts make way.
const LAYERS: usize = 4;

/// The bytes of memory for experts on the cards of `rooms` too, so that hotter ones may take their
/// slots at once: `most`, or unless set what those that arrive in [`PASSES`] passes take on each card,
/// for any one of their sizes. It is no more than the cards hold, nor than it leaves of what is `free`
/// beside the experts, of all `sizes`, that no card has room for. Within a `limit` it is no more than
/// that leaves beside them, but what a few passes need: [`seats_within`] takes less where all experts
/// have a place then.
pub(super) fn making_way(
    sizes: impl IntoIterator<Item = Bytes>,
    rooms: &[Room],
    (free, limit): (Option<Bytes>, Option<Bytes>),
    most: Option<Bytes>,
) -> Bytes {
    let (mut all, mut each) = (0, BTreeSet::new());
    for size in sizes {
        all += size.0;
        each.insert(size.0);
    }
    let held = rooms
        .iter()
        .map(|room| room.bytes.0)
        .fold(0, usize::saturating_add);
    let beside = |of: Bytes| Bytes(of.0.saturating_sub(all.saturating_sub(held)));
    let few = Bytes(PASSES * MOST_ARRIVING * each.iter().sum::<usize>() * rooms.len());
    let wanted = most.unwrap_or(few).min(Bytes(held.min(all)));
    let room = host::room(Bytes(0), free.map(beside), Some(wanted));
    limit.map_or(room, |limit| {
        let anyway = wanted.min(few).min(Bytes(limit.0 / 2));
        room.min(beside(limit)).max(anyway)
    })
}

/// The memory of a card that long passes copy experts into.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Buffers {
    /// For those copied ahead of their layer, for each of two layers in turn.
    pub(super) ahead: Bytes,
    /// For those that a layer's routes pick of the rest, in each of two memories, and in one of each other card.
    pub(super) routed: Bytes,
}

impl Buffers {
    /// Those for any one layer's experts among `off`, each the row of its layer and its bytes.
    pub(super) fn of(off: impl IntoIterator<Item = (usize, Bytes)>) -> Self {
        let mut layers: BTreeMap<usize, usize> = BTreeMap::new();
        let mut expert = 0;
        for (row, bytes) in off {
            *layers.entry(row).or_default() += bytes.0;
            expert = expert.max(bytes.0);
        }
        let most = layers.into_values().max().unwrap_or(0);
        Self {
            ahead: Bytes(AHEAD_SHARE.of(most) + expert),
            // What the first has no room for leaves at most an expert's bytes there.
            routed: Bytes((AHEAD_SHARE.rest().of(most) + expert).div_ceil(2)),
        }
    }

    /// The bytes they take on another card with `free` bytes beside what it keeps free anyway: none where they do not
    /// fit.
    pub(super) fn beside(self, free: Bytes) -> Bytes {
        Some(self.routed)
            .filter(|size| *size <= free)
            .unwrap_or(Bytes(0))
    }

    /// The bytes they take on the card that runs the layers.
    pub(super) fn size(self) -> Bytes {
        Bytes(2 * (self.ahead.0 + self.routed.0))
    }

    /// Whether they have room for what `others` are for.
    fn hold(self, others: Self) -> bool {
        others.ahead <= self.ahead && others.routed <= self.routed
    }
}

/// The bytes that experts of up to `largest` find room for in two memories of `sizes`, whichever they are: what the
/// first has left once the next goes into the second is less than that one takes.
pub(super) fn room_in_both([first, second]: [Bytes; 2], largest: Bytes) -> Bytes {
    Bytes((first.0 + second.0).saturating_sub(largest.0))
}

/// How many of the experts of `sizes` go into the `first` of two memories, until one has no room there.
pub(super) fn into_first(sizes: impl IntoIterator<Item = Bytes>, first: Bytes) -> usize {
    let ends = sizes.into_iter().scan(0, |end, size| {
        *end += size.0;
        Some(*end)
    });
    ends.take_while(|&end| end <= first.0).count()
}

/// What `seat` gives beside the memory for copies of the experts it leaves `off` the cards, and that
/// memory: `whole` layers' at first, then less for as long as it has room for those.
pub(super) fn beside_copies<S>(
    whole: Buffers,
    seat: impl Fn(Buffers) -> S,
    off: impl Fn(&S) -> Buffers,
) -> (S, Buffers) {
    let mut last = (seat(whole), whole);
    loop {
        let less = off(&last.0);
        if less == last.1 {
            return last;
        }
        let next = seat(less);
        if !less.hold(off(&next)) {
            return last;
        }
        last = (next, less);
    }
}

/// The longest of `passes`, by their tokens, for which the `experts`' bytes that leave the `cards` take at
/// most half of what memory has `free` beside those off them anyway, and no more than its `limit` leaves
/// them. They come back between long passes, into the memory these leave unused.
pub(super) fn longest_pass(
    passes: RangeInclusive<usize>,
    experts: Bytes,
    cards: impl Fn(usize) -> Bytes,
    (free, limit): (Option<Bytes>, Option<Bytes>),
) -> usize {
    let (least, most) = passes.into_inner();
    let off = |tokens| experts.0.saturating_sub(cards(tokens).0);
    let anyway = off(least);
    let beside = |of: Bytes| Bytes(of.0.saturating_sub(anyway));
    let wanted = beside(Bytes(off(most)));
    let wanted = limit.map_or(wanted, |limit| wanted.min(beside(limit)));
    let leave = host::room(Bytes(0), free.map(beside), Some(wanted));
    least + largest(most - least, |more| off(least + more) <= anyway + leave.0)
}

/// Says so where `seats` got only the bytes `given` of the `most` that were set, and more would have
/// been used.
pub(super) fn tell_less(seats: &[Seat], given: Bytes, most: Option<Bytes>) {
    let moves = seats.iter().any(|seat| seat.card != Some(0));
    let more = moves && seats.iter().any(|seat| !seat.memory);
    if let Some(most) = most.filter(|most| more && given < *most) {
        let [given, most] = [given, most].map(|bytes| bytes.0 >> 20);
        tracing::warn!("--expert-ram is {given} MiB, not {most}, all that memory has room for");
    }
}

/// The [`seats`] with which memory holds at most `most` bytes, `in_memory` among them, and what is left
/// of `ram` for that: as much as leaves a place to every expert that no card holds. Where memory has no
/// room for all of those, the coldest stay on disk, as far as they may, and then the cards' experts in
/// memory make up for what would be too much.
pub(super) fn seats_within(
    order: &[Owner],
    sizes: impl Fn(Owner) -> Matrices<Bytes>,
    rooms: &[Room],
    in_memory: Bytes,
    ram: Bytes,
    most: Option<Bytes>,
) -> (Vec<Seat>, Bytes) {
    let all = |ram: Bytes| {
        let seats = seats(order, &sizes, rooms, in_memory, ram);
        let held = (order.iter().zip(&seats)).filter(|(_, seat)| seat.memory);
        let held: usize = held.map(|(&expert, _)| whole(sizes(expert))).sum();
        most.is_none_or(|most| in_memory.0 + held <= most.0)
            .then_some(seats)
    };
    if let Some(seats) = all(ram) {
        return (seats, ram);
    }
    if all(Bytes(0)).is_some() {
        let ram = Bytes::mib(largest(ram.0 >> 20, |ram| all(Bytes::mib(ram)).is_some()));
        if let Some(seats) = all(ram) {
            return (seats, ram);
        }
    }
    let seated = |ram: Bytes| {
        let mut seats = seats(order, &sizes, rooms, in_memory, ram);
        let over = most.map_or(0, |most| {
            let most = most.0.saturating_sub(in_memory.0);
            leave_on_disk(order, &sizes, &mut seats, Bytes(most)).0
        });
        (seats, over)
    };
    let (seats, over) = seated(ram);
    if over == 0 {
        return (seats, ram);
    }
    let twice = (order.iter().zip(&seats)).filter(|(_, seat)| seat.memory && seat.card.is_some());
    let twice: usize = twice.map(|(&expert, _)| whole(sizes(expert))).sum();
    let ram = Bytes(twice.saturating_sub(over));
    (seated(ram).0, ram)
}

/// The bytes of an expert whose matrices are of `sizes`.
fn whole(sizes: Matrices<Bytes>) -> usize {
    sizes.each().map(|size| size.0).sum()
}

/// Leaves the coldest experts of `order`, of `sizes`, that no card holds on disk until those that
/// `seats` has in memory take at most `most` bytes, but none without places in memory of its size for
/// [`LAYERS`] layers; gives the bytes that are too much still.
fn leave_on_disk(
    order: &[Owner],
    sizes: impl Fn(Owner) -> Matrices<Bytes>,
    seats: &mut [Seat],
    most: Bytes,
) -> Bytes {
    let mut layers: BTreeMap<usize, usize> = BTreeMap::new();
    let mut places: BTreeMap<usize, usize> = BTreeMap::new();
    let mut held = 0;
    for (&expert, seat) in order.iter().zip(&*seats) {
        *layers.entry(expert.0).or_default() += 1;
        if seat.memory {
            *places.entry(whole(sizes(expert))).or_default() += 1;
            held += whole(sizes(expert));
        }
    }
    let least = LAYERS * layers.into_values().max().unwrap_or(0);
    for (&expert, seat) in order.iter().zip(seats).rev() {
        if held <= most.0 {
            break;
        }
        let size = whole(sizes(expert));
        if seat.card.is_none() && places[&size] > least {
            seat.memory = false;
            *places.entry(size).or_default() -= 1;
            held -= size;
        }
    }
    Bytes(held.saturating_sub(most.0))
}

/// The seats of the experts of `order`, the hottest first, whose matrices are of `sizes`: each on the
/// first card whose room has the bytes left for it, beside the page tables of what stays in memory;
/// the rest in memory, which holds `in_memory` bytes besides. The hottest that a card's lent bytes
/// take in stay in memory and go on a later card last. Where experts lie past the first card, memory
/// holds each card's coldest too, up to `ram` bytes in all and of each size in turn, so that hotter
/// ones may take their slots, and others of their size their places in memory.
pub(super) fn seats(
    order: &[Owner],
    sizes: impl Fn(Owner) -> Matrices<Bytes>,
    rooms: &[Room],
    in_memory: Bytes,
    ram: Bytes,
) -> Vec<Seat> {
    let sizes: Vec<Matrices<Bytes>> = order.iter().map(|&expert| sizes(expert)).collect();
    let bytes = |i: usize| whole(sizes[i]);
    let span = |i: usize| Slot::span(sizes[i].each()).0;
    let mut seats = vec![Seat::default(); order.len()];
    let mut locked = in_memory.0 + ram.0 + (0..order.len()).map(bytes).sum::<usize>();
    let mut left: Vec<usize> = (0..order.len()).collect();
    for (card, room) in rooms.iter().enumerate() {
        let mut free = room.bytes.0;
        left.retain(|&i| {
            let stays = locked - if seats[i].memory { 0 } else { bytes(i) };
            let tables = stays.div_ceil(locked_per_table_byte());
            let fits = span(i) + tables <= free;
            if fits {
                seats[i].card = Some(card);
                free -= span(i);
                locked = stays;
            }
            !fits
        });
        let taken = left.iter().scan(0, |taken, &i| {
            *taken += span(i);
            Some(*taken)
        });
        let onward = taken.take_while(|&taken| taken <= room.lent.0).count();
        for &i in &left[..onward] {
            seats[i].memory = true;
        }
        left.rotate_left(onward);
    }
    for i in left {
        seats[i].memory = true;
    }
    if seats.iter().any(|seat| seat.card != Some(0)) {
        for card in 0..rooms.len() {
            let mut ram = ram.0 / rooms.len();
            let mut coldest: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (i, seat) in seats.iter().enumerate() {
                if seat.card == Some(card) && !seat.memory {
                    coldest.entry(bytes(i)).or_default().push(i);
                }
            }
            while !coldest.is_empty() {
                coldest.retain(|&bytes, experts| {
                    let next = experts.pop().zip(ram.checked_sub(bytes));
                    next.is_some_and(|(i, rest)| {
                        (ram, seats[i].memory) = (rest, true);
                        true
                    })
                });
            }
        }
    }
    seats
}
