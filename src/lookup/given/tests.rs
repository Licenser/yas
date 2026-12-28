use super::{Given, Grid, Places};
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::prelude::*;

/// The pictures of `grids`, each after as many tokens of text as stand beside it.
fn given(grids: &[(usize, Grid)]) -> (Given, usize) {
    let (mut given, mut end) = (Given::default(), 0);
    for &(text, grid) in grids {
        let (start, count) = (end + text, grid.rows * grid.columns);
        end = start + count;
        let rows = vec![0.0; count].into();
        given.give_in(grid, Position::after(start)..Position::after(end), rows);
    }
    (given, end)
}

/// The place of every token of `grids` and of `more` after them, counted one after another as Qwen's own code does.
fn counted(grids: &[(usize, Grid)], more: usize) -> Vec<[u32; 3]> {
    let (mut places, mut next) = (vec![], 0);
    let text = |places: &mut Vec<_>, next: &mut u32, count| {
        for _ in 0..count {
            places.push([*next; 3]);
            *next += 1;
        }
    };
    for &(before, grid) in grids {
        text(&mut places, &mut next, before);
        let [rows, columns] = [grid.rows, grid.columns].map(|side| u32::try_from(side).unwrap());
        for row in 0..rows {
            places.extend((0..columns).map(|column| [next, next + row, next + column]));
        }
        next += rows.max(columns);
    }
    text(&mut places, &mut next, more);
    places
}

/// A picture of two rows of three tokens after three tokens of text: its tokens stand at one time, and the text goes
/// on three places after it began.
#[test]
fn a_pictures_tokens_stand_in_rows_and_columns() {
    let (given, _) = given(&[(
        3,
        Grid {
            rows: 2,
            columns: 3,
        },
    )]);
    let picture = [
        [3, 3, 3],
        [3, 3, 4],
        [3, 3, 5],
        [3, 4, 3],
        [3, 4, 4],
        [3, 4, 5],
    ];
    assert_eq!(given.places(3, 6, 1), Places::Each(picture.to_vec()));
    assert_eq!(given.places(0, 3, 1), Places::Line(0));
    assert_eq!(given.places(9, 5, 1), Places::Line(6));
}

/// Rows given without a grid leave the tokens standing one after another.
#[test]
fn rows_without_a_grid_stand_as_text() {
    let mut given = Given::default();
    given.give(Position(2)..Position(8), vec![0.0; 6].into());
    assert_eq!(given.places(0, 20, 1), Places::Line(0));
}

proptest! {
    /// Wherever a pass starts and ends and however far apart the tokens it asks for are, they stand where counting
    /// from the first token puts them, and in a line wherever none of them is a picture's.
    #[test]
    fn tokens_stand_where_counting_puts_them(
        grids in vec((0_usize..5, (1_usize..5, 1_usize..5)), 0..4),
        start in 0_usize..40,
        count in 0_usize..40,
        apart in 1_usize..6,
    ) {
        let grids: Vec<_> = (grids.into_iter())
            .map(|(text, (rows, columns))| (text, Grid { rows, columns }))
            .collect();
        let (given, end) = given(&grids);
        let all = counted(&grids, start + count * apart);
        let want: Vec<_> = (0..count).map(|n| all[start + n * apart]).collect();
        let got = match given.places(start, count, apart) {
            Places::Line(first) => (0..count)
                .map(|n| [u32::try_from(first + n * apart).unwrap(); 3])
                .collect(),
            Places::Each(places) => {
                prop_assert!(start < end, "text after every picture stands in a line");
                places
            }
        };
        prop_assert_eq!(got, want);
    }
}
