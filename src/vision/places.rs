//! What an image encoder makes of the place of each patch: how its heads turn, and which learned rows it takes.

use super::config::Config;
use super::patches::{Patches, places};

/// The first pair of a head's values turns almost this many times as fast as its last.
const SLOWEST: f32 = 10_000.0;

/// How the queries and the keys of each patch turn by its place, a half of their pairs by its row and the other by its
/// column.
pub(super) struct Turns {
    /// The row and the column of each patch.
    pub(super) places: Vec<(usize, usize)>,
    /// How many pairs turn by a row or a column.
    pub(super) pairs: usize,
    /// The cosine and the sine of each pair's turn, for each row or column.
    pub(super) by_place: Vec<(f32, f32)>,
}

impl Turns {
    pub(super) fn new(patches: &Patches, config: &Config) -> Self {
        let pairs = config.dim / config.heads / 4;
        #[expect(
            clippy::cast_precision_loss,
            reason = "patches a side are far below 2^23"
        )]
        let turn = |place: usize, pair: usize| {
            let (sin, cos) = (place as f32 * SLOWEST.powf(-(pair as f32) / pairs as f32)).sin_cos();
            (cos, sin)
        };
        let side = patches.rows.max(patches.columns);
        Self {
            places: places(patches.rows, patches.columns, config.merge).collect(),
            pairs,
            by_place: (0..side)
                .flat_map(|place| (0..pairs).map(move |pair| turn(place, pair)))
                .collect(),
        }
    }
}

/// For each patch the four learned rows nearest to its place, by their numbers, and what is taken of each.
pub(super) fn nearest(patches: &Patches, config: &Config) -> Vec<[(u32, f32); 4]> {
    let number = |place: usize| u32::try_from(place).expect("learned places fit in u32");
    let of = |(line, column)| {
        let lines = between(line, patches.rows, config.grid);
        let columns = between(column, patches.columns, config.grid);
        std::array::from_fn(|at| {
            let ((line, by_line), (column, by_column)) = (lines[at / 2], columns[at % 2]);
            (number(line * config.grid + column), by_line * by_column)
        })
    };
    let places = places(patches.rows, patches.columns, config.merge);
    places.map(of).collect()
}

/// The two places of a side of `grid` that the one at `at` of `count` lies between, with the weight of each: the first
/// and the last lie on those of the grid.
#[expect(
    clippy::cast_precision_loss,
    reason = "patches a side are far below 2^23"
)]
fn between(at: usize, count: usize, grid: usize) -> [(usize, f32); 2] {
    let (steps, along) = ((count - 1).max(1), at * (grid - 1));
    let (place, rest) = (along / steps, (along % steps) as f32 / steps as f32);
    [(place, 1.0 - rest), ((place + 1).min(grid - 1), rest)]
}
