use super::{Rows, room_for};
use crate::deepseek41::attention::Window;
use crate::deepseek41::kernels::{Kernels, Picked};
use crate::gpu::Gpu;
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use std::sync::LazyLock;

static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

static KERNELS: LazyLock<Kernels<'static>> = LazyLock::new(|| Kernels::new(&GPU).unwrap());

/// The lists [`Kernels::key_lists`] makes on the GPU, with `picks` there, and their stride.
fn key_lists(
    start: Position,
    tokens: usize,
    window: usize,
    picks: Option<&[Vec<usize>]>,
) -> (Vec<u32>, Vec<i32>, usize) {
    let per_token = 6;
    let picked = picks.map(|picks| {
        let mut rows = vec![0_u32; tokens * per_token];
        for (t, picks) in picks.iter().enumerate() {
            for (slot, &row) in picks.iter().enumerate() {
                rows[t * per_token + slot] = u32::try_from(row).unwrap();
            }
        }
        let counts: Vec<i32> = picks
            .iter()
            .map(|p| i32::try_from(p.len()).unwrap())
            .collect();
        (GPU.upload(&rows).unwrap(), GPU.upload(&counts).unwrap())
    });
    let picked = picked.as_ref().map(|(rows, counts)| Picked {
        rows,
        counts,
        per_token,
    });
    let (lists, counts, stride) = KERNELS.key_lists(picked, start, tokens, window).unwrap();
    (
        GPU.download(&lists).unwrap(),
        GPU.download(&counts).unwrap(),
        stride,
    )
}

/// A key row as a list names it: a token's key, its position as a float, or a compressed row.
#[derive(Debug, PartialEq)]
enum Key {
    Position(f32),
    Group(usize),
}

fn float(n: usize) -> f32 {
    f32::from(u16::try_from(n).unwrap())
}

proptest! {
    /// Each token's list names, through the ring the chunks before it left and the chunk's own
    /// keys, the keys the host's window holds for it, oldest first, then its picks.
    #[test]
    fn lists_name_the_keys_the_window_holds(
        start in 0_usize..300,
        tokens in 1_usize..20,
        window in 1_usize..10,
        picks in option::of(vec(vec(0_usize..50, 0..6), 20)),
    ) {
        let picks = picks.map(|p| p[..tokens].to_vec());
        let (lists, counts, stride) =
            key_lists(Position(u32::try_from(start).unwrap()), tokens, window, picks.as_deref());
        let mut host = Window { keys: vec![f32::NAN; window], head_dim: 1 };
        let mut ring = vec![usize::MAX; window];
        for p in 0..start {
            ring[p % window] = p;
            host.slot(p)[0] = float(p);
        }
        for t in 0..tokens {
            let position = start + t;
            host.slot(position)[0] = float(position);
            let held = host.keys(position).map(|k| Key::Position(k[0]));
            let picked = picks.iter().flat_map(|p| &p[t]).map(|g| Key::Group(*g));
            let want: Vec<Key> = held.chain(picked).collect();
            let count = usize::try_from(counts[t]).unwrap();
            let got: Vec<Key> = lists[t * stride..t * stride + count]
                .iter()
                .map(|row| {
                    let row = *row as usize;
                    if row < window {
                        Key::Position(float(ring[row]))
                    } else if row < window + tokens {
                        Key::Position(float(start + row - window))
                    } else {
                        Key::Group(row - window - tokens)
                    }
                })
                .collect();
            prop_assert_eq!(got, want, "token {}", t);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Rows hold what was appended, in order, in no more floats than their length and the room
    /// for it, the floats they grow from counted too.
    #[test]
    fn rows_grow_within_their_bound(chunks in vec(1_usize..3000, 1..12)) {
        let mut rows = Rows::new(&GPU).unwrap();
        let mut all = Vec::new();
        for len in chunks {
            let new: Vec<f32> = (all.len()..all.len() + len).map(|n| float(n % 60_000)).collect();
            let before = rows.rows.len();
            rows.append(&GPU, &GPU.upload(&new).unwrap()).unwrap();
            all.extend(new);
            let after = rows.rows.len();
            let held = if after == before { after } else { before + after };
            prop_assert!(held <= all.len() + room_for(all.len()), "{held} for {}", all.len());
        }
        prop_assert_eq!(rows.len, all.len());
        prop_assert_eq!(&GPU.download(&rows.rows).unwrap()[..all.len()], &all[..]);
    }
}
