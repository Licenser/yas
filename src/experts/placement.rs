//! Where a model's routed experts go: the hottest onto the GPUs in their order, the rest in memory.

#[cfg(test)]
mod tests;

use crate::experts::ExpertId;
use crate::experts::profile::Profile;
use crate::gpu::{Arena, Bytes, Gpu, GpuError};
use crate::host;
use crate::matrix::Matrix;
use crate::weights::plan::{Plan, Planned};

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

/// Places `matrix` on `gpu`, its products cut as `cut` says, or in memory without one.
pub(crate) fn plan_dense<'a>(
    plan: &mut Plan<'a>,
    gpu: Option<&'a Gpu>,
    matrix: Matrix<'a>,
    cut: Cut,
) -> Result<Planned, GpuError> {
    let Some(gpu) = gpu else {
        return Ok(plan.memory(matrix));
    };
    let mut copy = gpu.reserve(&matrix)?;
    if cut == Cut::Columns {
        copy.split_columns();
    }
    Ok(plan.gpu_in(gpu, matrix, copy))
}

/// The order routed experts, each of `owners`' layer and id, take GPU memory in: from the last on,
/// but with a `profile` those of the largest shares of their layers' picks first.
pub(crate) fn placement(profile: Option<&Profile>, owners: &[(usize, ExpertId)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..owners.len()).rev().collect();
    if let Some(profile) = profile {
        let shares: Vec<f64> = (owners.iter())
            .map(|&(layer, expert)| profile.share(layer, expert))
            .collect();
        order.sort_by(|&a, &b| shares[b].total_cmp(&shares[a]));
    }
    order
}

/// Where an expert's matrices go, and the copy a later GPU, by its index, keeps of one that
/// stays in memory.
#[derive(Debug)]
pub(crate) struct ExpertPlace {
    pub(crate) matrices: [Planned; 3],
    pub(crate) cached: Option<(usize, [Planned; 3])>,
}

/// Where routed experts go, the arena the first GPU's lie in, and the memory it keeps to run
/// others from copies of.
pub(crate) struct Spots {
    pub(crate) places: Vec<ExpertPlace>,
    pub(crate) arena: Option<Arena>,
    pub(crate) standing: Bytes,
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

/// Places `experts` on each GPU of `rooms` in turn, in `order`, each that fits in what is left of
/// its room beside the page tables of what stays in memory;
/// the rest, and those on a later GPU as well, in memory; and the first GPU's last too, as many as
/// `ram` holds. The later GPUs take the experts last that the first GPU keeps copies of in
/// `borrowed` bytes between long passes.
pub(crate) fn plan_experts<'a>(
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
    for (g, (_, room)) in rooms.iter_mut().enumerate() {
        if g == 1 {
            let left = order.iter().copied().filter(|&i| gpu_of[i].is_none());
            later = after_lent(left, |i| Bytes(span(&experts[i])), borrowed);
        }
        for &i in if g == 0 { order } else { &later } {
            let expert = &experts[i];
            // A later GPU's experts stay in memory too, for the first GPU to stream them.
            let stays = if g == 0 { held - bytes(expert) } else { held };
            let fits = || {
                let tables = stays.div_ceil(locked_per_table_byte());
                span(expert) + tables <= room.0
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
                let copies = arena.place(expert)?;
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
