//! What an image encoder makes of the place of each patch: how its heads turn, which learned rows it takes, and where
//! it stands in its token.

#[cfg(test)]
mod tests;

use super::config::{Columns, Config, SLOWEST, Spread};
use super::patches::{Patches, places};

/// How the queries and the keys of each patch turn by its place, a half of their pairs by its row and the other by its
/// column.
pub(super) struct Turns {
    /// For each patch the number of its row's turns and of its column's among those of `by_place`.
    pub(super) places: Vec<[usize; 2]>,
    /// How many pairs turn by a row or a column.
    pub(super) pairs: usize,
    /// The cosine and the sine of each pair's turn, for each row and then for each column.
    pub(super) by_place: Vec<(f32, f32)>,
}

impl Turns {
    pub(super) fn new(patches: &Patches, config: &Config) -> Self {
        let pairs = config.dim / config.heads / 4;
        #[expect(
            clippy::cast_precision_loss,
            reason = "patches a side are far below 2^23"
        )]
        let turn = |place: usize, pair: f32| {
            let (sin, cos) = (place as f32 * SLOWEST.powf(-pair / pairs as f32)).sin_cos();
            (cos, sin)
        };
        #[expect(clippy::cast_precision_loss, reason = "a head has few pairs")]
        let of_side = |side: usize, after: f32| {
            let of = move |place| (0..pairs).map(move |pair| turn(place, pair as f32 + after));
            (0..side).flat_map(of)
        };
        let (rows, columns) = (patches.rows, patches.columns);
        let by_place = match config.parts.columns {
            None => vec![(1.0, 0.0); pairs * (rows + columns)],
            Some(by) => {
                let after = match by {
                    Columns::Alike => 0.0,
                    Columns::Between => 0.5,
                };
                of_side(rows, 0.0).chain(of_side(columns, after)).collect()
            }
        };
        Self {
            places: places(rows, columns, config.merge)
                .map(|(row, column)| [row, rows + column])
                .collect(),
            pairs,
            by_place,
        }
    }
}

/// For each token in turn the number of the patch at each of its places, line by line, and none where the picture ends
/// within it; nothing at all where the picture is of whole tokens, whose patches stand so already.
pub(super) fn in_tokens(patches: &Patches, merge: usize) -> Option<Vec<Option<usize>>> {
    let (rows, columns) = (patches.rows, patches.columns);
    if rows.is_multiple_of(merge) && columns.is_multiple_of(merge) {
        return None;
    }
    let [down, across] = [rows, columns].map(|side| side.div_ceil(merge));
    let mut held = vec![None; down * across * merge * merge];
    for (patch, (row, column)) in places(rows, columns, merge).enumerate() {
        let token = row / merge * across + column / merge;
        held[(token * merge + row % merge) * merge + column % merge] = Some(patch);
    }
    Some(held)
}

/// For each patch the four nearest to its place of the learned rows of a square of `grid` patches a side, by their
/// numbers, and what is taken of each.
pub(super) fn nearest(patches: &Patches, config: &Config, grid: usize) -> Vec<[(u32, f32); 4]> {
    let number = |place: usize| u32::try_from(place).expect("learned places fit in u32");
    let of = |(line, column)| {
        let spread = config.parts.spread;
        let lines = between(line, patches.rows, grid, spread);
        let columns = between(column, patches.columns, grid, spread);
        std::array::from_fn(|at| {
            let ((line, by_line), (column, by_column)) = (lines[at / 2], columns[at % 2]);
            (number(line * grid + column), by_line * by_column)
        })
    };
    let places = places(patches.rows, patches.columns, config.merge);
    places.map(of).collect()
}

/// The two places of a side of `grid` that the one at `at` of `count` lies between, with the weight of each, where the
/// grid is `spread` over them.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "patches a side are far below 2^23, and their places at least 0"
)]
fn between(at: usize, count: usize, grid: usize, spread: Spread) -> [(usize, f32); 2] {
    let (place, rest) = match spread {
        Spread::ToPlaces => {
            let (steps, along) = ((count - 1).max(1), at * (grid - 1));
            (along / steps, (along % steps) as f32 / steps as f32)
        }
        Spread::ToEdges => {
            let each = grid as f64 / (count as f64 + 0.1);
            let along = (at as f64 + 0.5).mul_add(each, -0.5);
            let along = along.clamp(0.0, (grid - 1) as f64);
            (along as usize, along.fract() as f32)
        }
    };
    [(place, 1.0 - rest), ((place + 1).min(grid - 1), rest)]
}
