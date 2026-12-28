//! Products of weights that read the same tokens on a GPU: in which form to write those tokens, and
//! the launches that multiply them, together or beside each other.

#[cfg(test)]
mod tests;

use crate::gpu::{
    Access, Beside, Buffer, DeviceRepr, Forms, Gpu, GpuError, GpuMatrix, HALF_MATRICES, Launched,
    Queue, Roundings, Slice, Tokens, Way, int8_row_bytes, one_row_takes,
};
use crate::quant::{Rounding, WeightType};
use crate::weights::{LowRank, Weights};
use half::f16;

/// [`Written`] as a kernel takes it: the values' address, and whether they are f16.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WrittenAt {
    at: u64,
    half: i32,
}

// SAFETY: an address and a flag, which the kernel takes by value.
unsafe impl DeviceRepr for WrittenAt {}

/// Tokens a kernel wrote for a product: in f32, with their plain int8 rows where it wrote those
/// too, or in f16 for one that reads them so.
pub enum Written {
    Floats(Buffer<f32>),
    Rounded(Buffer<f32>, Buffer<u8>),
    Halves(Buffer<f16>),
}

impl Written {
    /// Room for `len` values, in f16 where `halves`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn unwritten(gpu: &Gpu, len: usize, halves: bool) -> Result<Self, GpuError> {
        // SAFETY: the caller writes the values before reading them.
        Ok(unsafe {
            if halves {
                Self::Halves(gpu.unwritten(len)?)
            } else {
                Self::Floats(gpu.unwritten(len)?)
            }
        })
    }

    /// The tokens as a product takes them.
    pub(crate) fn tokens(&self) -> Tokens<'_> {
        match self {
            Self::Floats(floats) => Tokens::Floats(floats),
            Self::Rounded(floats, rows) => Tokens::Rounded(floats, rows),
            Self::Halves(halves) => Tokens::Halves(halves),
        }
    }

    /// The values in f32.
    ///
    /// # Panics
    ///
    /// When they are in f16.
    pub(crate) fn into_floats(self) -> Buffer<f32> {
        match self {
            Self::Floats(floats) | Self::Rounded(floats, _) => floats,
            Self::Halves(_) => panic!("values in f32"),
        }
    }

    /// The stream that orders the work on the values.
    pub(crate) fn queue(&self) -> Queue {
        match self {
            Self::Floats(floats) | Self::Rounded(floats, _) => floats.queue(),
            Self::Halves(halves) => halves.queue(),
        }
    }

    /// The values as a kernel that writes them takes them, with the guard that records its work on
    /// `stream` once dropped.
    pub(crate) fn argument<'a>(&'a mut self, queue: &'a Queue) -> (WrittenAt, Access<'a>) {
        let half = i32::from(matches!(self, Self::Halves(_)));
        let (at, written) = self.written(queue);
        (WrittenAt { at, half }, written)
    }

    /// The values' address, with the guard that records the work on `stream` that writes them
    /// once dropped.
    pub(crate) fn written<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        match self {
            Self::Floats(floats) | Self::Rounded(floats, _) => floats.device_ptr_mut(queue),
            Self::Halves(halves) => halves.device_ptr_mut(queue),
        }
    }
}

/// The forms in which `matrices`, which all read them on `gpu`, read `tokens` tokens.
pub(crate) fn forms(gpu: &Gpu, matrices: &[&Weights], tokens: usize) -> Forms {
    let each = matrices.iter().map(|matrix| matrix.reads(gpu, tokens));
    each.fold(Forms::NONE, |all, own| all | own)
}

/// The form of the tokens' rows that a matrix multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reads {
    /// In int8, as its type rounds them.
    Int8(WeightType),
    Halves,
    Floats,
}

/// A launch that multiplies tokens with one matrix, or in int8 or f16 with several.
struct Launch {
    /// The matrices' places among those that read the tokens.
    places: Vec<usize>,
    reads: Reads,
}

impl Launch {
    /// The rounding of the int8 rows it reads, if any.
    fn rounding(&self) -> Option<Rounding> {
        match self.reads {
            Reads::Int8(kind) => Some(kind.rounding()),
            Reads::Halves | Reads::Floats => None,
        }
    }
}

/// The launches that multiply `tokens` tokens with matrices, each of which `reads` them in its form.
fn launches(reads: &[Reads], tokens: usize) -> Vec<Launch> {
    // TODO: one launch for the tiles of matrices that read the same 9 or more tokens: DeepSeek's `q_a` and `kv` take 287 us at 64 tokens and 381 at 512, one matrix of their rows 146 and 200 (A40).
    let mut launches: Vec<Launch> = Vec::with_capacity(reads.len());
    for (place, &reads) in reads.iter().enumerate() {
        let takes = |launch: &&mut Launch| {
            let matrices = launch.places.len() + 1;
            launch.reads == reads
                && match reads {
                    Reads::Int8(_) => one_row_takes(matrices, tokens),
                    Reads::Halves => matrices <= HALF_MATRICES,
                    // TODO: time one launch for a few tokens: 43 us a one-token pass less on a 2080 Ti, 18 more on an A40 (Mistral 5 Nano).
                    Reads::Floats => false,
                }
        };
        match launches.iter_mut().find(takes) {
            Some(launch) => launch.places.push(place),
            None => launches.push(Launch {
                places: vec![place],
                reads,
            }),
        }
    }
    launches
}

/// The roundings that more than one of `launches` read; one read once is made by its launch.
fn shared(launches: &[Launch]) -> Roundings {
    let again = |(at, launch): (usize, &Launch)| {
        let own = launch.rounding()?;
        let before = &launches[..at];
        (before.iter().any(|other| other.rounding() == Some(own))).then_some(own)
    };
    Roundings::among(launches.iter().enumerate().filter_map(again))
}

/// Room on `gpu` for the int8 rows of `tokens` tokens of `cols` values, where `wanted`.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold them.
///
/// # Safety
///
/// The rows are written before they are read.
pub(crate) unsafe fn int8_room(
    gpu: &Gpu,
    tokens: usize,
    cols: usize,
    wanted: bool,
) -> Result<Option<Buffer<u8>>, GpuError> {
    // SAFETY: the caller writes the rows before reading them.
    let room = || unsafe { gpu.unwritten(tokens * int8_row_bytes(cols)) };
    wanted.then(room).transpose()
}

/// The products on `gpu` of the tokens of `x` with each of `matrices`, which all read them: the
/// bits each gives alone, from one rounding of each kind, in one launch for those that multiply them
/// in f16 and, for a few tokens, for those of a type that the GPU multiplies in int8. The launches
/// run beside each other where [`Gpu::fork`] runs work so.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
///
/// # Panics
///
/// As [`Weights::apply_on_gpu`].
pub(crate) fn of_each<const N: usize>(
    gpu: &Gpu,
    matrices: [&Weights; N],
    x: Tokens,
) -> Result<[Buffer<f32>; N], GpuError> {
    let outs = of_all(gpu, &matrices, x)?.try_into();
    Ok(outs.unwrap_or_else(|_| unreachable!("an output for each matrix")))
}

/// [`of_each`] of as many matrices as `matrices` holds.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
///
/// # Panics
///
/// As [`Weights::apply_on_gpu`].
pub(crate) fn of_all(
    gpu: &Gpu,
    matrices: &[&Weights],
    x: Tokens,
) -> Result<Vec<Buffer<f32>>, GpuError> {
    let cols = matrices.first().map_or(1, |matrix| matrix.cols());
    let tokens = x.len() / cols;
    let (matrices, changes): (Vec<&Weights>, Vec<Option<&LowRank>>) =
        matrices.iter().map(|w| w.change_on(gpu)).unzip();
    let in_full = matches!(x, Tokens::Full(_));
    // Several matrices that may leave the tiles do so in one launch, which is quicker than each's own.
    let on = matrices.iter().filter_map(|matrix| matrix.matrix_on(gpu));
    let leaving: Vec<&GpuMatrix> = on.filter(|on| on.may_leave_tiles(gpu, tokens)).collect();
    let leaves = if leaving.len() > 1 && !in_full && x.floats().is_some() {
        let begun = if leaving.iter().all(|on| on.multiplies_in_half(gpu, tokens)) {
            Way::DecodedToF16
        } else {
            Way::Tiles
        };
        let choice = GpuMatrix::long_products(Launched::Together, &leaving);
        let runs = |way| way != Way::DecodedToFp8;
        Some(gpu.begin(choice, tokens, begun, runs)?)
    } else {
        None
    };
    let in_tiles = leaves
        .as_ref()
        .is_some_and(|leaves| leaves.way == Way::Tiles);
    let reads = |matrix: &&Weights| {
        let Some(on) = matrix.matrix_on(gpu) else {
            return Reads::Floats;
        };
        let int8 = |kind| gpu.rounding_of(kind, on.cols(), tokens).map(|_| kind);
        let halves = match &leaves {
            Some(_) if on.may_leave_tiles(gpu, tokens) => !in_tiles,
            _ => on.multiplies_in_half(gpu, tokens),
        };
        if halves && !(in_full && on.holds_floats(gpu)) {
            Reads::Halves
        } else {
            on.kind().and_then(int8).map_or(Reads::Floats, Reads::Int8)
        }
    };
    let launches = launches(&matrices.iter().map(reads).collect::<Vec<_>>(), tokens);
    let rounded = shared(&launches).each(|rounding| x.int8_rows(gpu, cols, rounding))?;
    let in_halves = launches.iter().any(|launch| launch.reads == Reads::Halves);
    let converted = (x.floats().filter(|_| in_halves && x.halves().is_none()))
        .map(|floats| gpu.halved(&floats.slice(..), floats.len()))
        .transpose()?;
    let read = |launch: &Launch| {
        if let (Reads::Halves, Some(halves)) = (launch.reads, &converted) {
            return Tokens::Halves(halves);
        }
        let rows = (launch.rounding()).and_then(|by| Some((by, rounded.find(by)?)));
        match (rows, x.floats()) {
            (Some((by, rows)), Some(floats)) => Tokens::with_rows(floats, rows, by),
            (None, Some(floats)) if in_tiles => Tokens::Full(floats),
            _ => x,
        }
    };
    // What the changes add needs only the tokens, so it runs beside the larger products.
    let mut added = Vec::with_capacity(changes.len());
    for change in &changes {
        let beside = |change: &LowRank| gpu.fork(|| change.products_on_gpu(gpu, x));
        added.push(change.map(beside).transpose()?);
    }
    let products = gpu.each_beside(launches.len(), |at| {
        let launch = &launches[at];
        let of = launch.places.iter().map(|&place| matrices[place]);
        together(gpu, &of.collect::<Vec<_>>(), read(launch), tokens)
    })?;
    let mut outs: Vec<_> = launches
        .into_iter()
        .flat_map(|launch| launch.places)
        .zip(products.into_iter().flatten())
        .collect();
    outs.sort_unstable_by_key(|&(place, _)| place);
    let mut outs: Vec<_> = outs.into_iter().map(|(_, out)| out).collect();
    let mut products = Vec::with_capacity(changes.len());
    for change in added {
        products.push(change.map(Beside::join).transpose()?);
    }
    let mut adds = Vec::with_capacity(changes.len());
    for ((change, products), out) in changes.iter().zip(&products).zip(&mut outs) {
        if let Some((change, products)) = change.zip(products.as_ref()) {
            adds.push(gpu.fork(|| change.add_on_gpu(gpu, products, out))?);
        }
    }
    for add in adds {
        add.join()?;
    }
    leaves.map_or(Ok(()), |leaves| gpu.end(leaves))?;
    Ok(outs)
}

/// The products of `tokens` tokens of `x` with each of `matrices`: one, or several that `gpu`
/// multiplies in one launch.
fn together(
    gpu: &Gpu,
    matrices: &[&Weights],
    x: Tokens,
    tokens: usize,
) -> Result<Vec<Buffer<f32>>, GpuError> {
    let first = matrices[0];
    if matrices.len() == 1 {
        return Ok(vec![first.apply_on_gpu(gpu, x)?]);
    }
    let on = matrices.iter().map(|matrix| matrix.matrix_on(gpu));
    let on: Vec<&GpuMatrix> = on.collect::<Option<_>>().expect("matrices of one launch");
    let mut outs = Vec::with_capacity(on.len());
    for matrix in &on {
        // SAFETY: the launch below writes every product.
        outs.push(unsafe { gpu.unwritten(tokens * matrix.rows()) }?);
    }
    let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
    match (first.rounding_on(gpu, tokens), x.halves()) {
        (Some(rounding), _) => {
            let rounded = x.int8_rows(gpu, first.cols(), rounding)?;
            gpu.one_row_int8_products(&on, &rounded, tokens, &mut each)?;
        }
        (None, Some(halves)) => GpuMatrix::products_from_half(gpu, &on, halves, &mut each)?,
        (None, None) => unreachable!("a launch of several matrices reads int8 or f16 rows"),
    }
    Ok(outs)
}
