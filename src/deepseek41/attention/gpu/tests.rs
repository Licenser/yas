use super::key_lists;
use crate::deepseek41::attention::Window;
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;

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
