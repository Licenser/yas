use super::{Keys, Rows, room_for, row_bytes};
use crate::deepseek41::attention::{Attention, Window};
use crate::deepseek41::config::{AttentionSizes, Config};
use crate::deepseek41::fixture::{Reference, onto};
use crate::deepseek41::kernels::{CompressedRows, Heads, Kernels, KeyRows, Picked};
use crate::deepseek41::load::Loader;
use crate::deepseek41::rope::Rope;
use crate::gguf::GgmlType;
use crate::gpu::{Buffer, Gpu};
use crate::matrix::Matrix;
use crate::products::Written;
use crate::tokens::Position;
use crate::weights::{Weights, read_in};
use cudarc::driver::CudaSlice;
use half::f16;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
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

/// `values` as `Q8_0` blocks, each scaled to its largest magnitude.
fn q8_0(values: &[f32]) -> Vec<u8> {
    let block = |values: &[f32; 32]| {
        let max = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let d = f16::from_f32(if max > 0.0 { max / 127.0 } else { 1.0 });
        let levels = values.iter().map(move |v| {
            #[expect(clippy::cast_possible_truncation, reason = "clamped to i8")]
            let q = (v / d.to_f32()).round().clamp(-127.0, 127.0) as i8;
            q.cast_unsigned()
        });
        d.to_le_bytes()
            .into_iter()
            .chain(levels)
            .collect::<Vec<u8>>()
    };
    values.as_chunks::<32>().0.iter().flat_map(block).collect()
}

/// Layer `layer` of the tiny model with its output's matrices on the GPU, each group's in `Q8_0`,
/// which the GPU multiplies in int8.
fn int8_groups<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Attention<'a> {
    let loader = Loader::new(tiny.gguf(), config.clone());
    let mut attention = loader.attention(layer).unwrap();
    read_in(tiny.gguf(), attention.weights_mut()).unwrap();
    for weights in &mut attention.weights.out_a {
        let matrix = weights.in_memory().unwrap();
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let mut values = vec![0.0; rows * cols];
        for (r, row) in values.chunks_exact_mut(cols).enumerate() {
            matrix.row(r, row);
        }
        let bytes = q8_0(&values);
        let dims = [cols as u64, rows as u64];
        let copy = GPU.matrix(&Matrix::new(GgmlType::Q8_0, &dims, &bytes).unwrap());
        *weights = Weights::Gpu(&GPU, copy.unwrap());
    }
    onto(&mut attention.weights.out_b, &GPU);
    attention
}

/// A few tokens' heads in one part, rounded once and their groups multiplied in one launch,
/// project to the floats of the host's projection of each token alone, which multiplies each group
/// apart on the GPU and places its products itself.
#[test]
fn a_few_tokens_groups_project_together_as_apart() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let mut rng = StdRng::seed_from_u64(3);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for layer in 0..config.layers.len() {
        let attention = int8_groups(&tiny, &config, layer);
        let AttentionSizes {
            heads, head_dim, ..
        } = attention.sizes;
        for tokens in [1, 3, 8] {
            let together = attention.groups_together(&GPU, tokens);
            assert!(together.is_some(), "the groups in one launch");
            let heads_out: Vec<f32> = (0..tokens * heads * head_dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let whole = [Written::Floats(GPU.upload(&heads_out).unwrap())];
            let together = attention.project_out_on_gpu(&KERNELS, &whole).unwrap();
            let mut apart = vec![0.0; tokens * config.dim];
            let each = heads_out.chunks_exact(heads * head_dim);
            for (heads, out) in each.zip(apart.chunks_exact_mut(config.dim)) {
                attention.project_out(heads, out);
            }
            let got = GPU.download(&together).unwrap();
            assert_eq!(bits(&got), bits(&apart), "{tokens} tokens, layer {layer}");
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

/// The head width and heads of a block of attention on the tensor cores, and the rotated dims.
const DIM: usize = 512;
const HEADS: usize = 32;
const ROPE: usize = 64;

/// Heads `attend_tiles` takes, and heads it does not.
const TILED: Heads = Heads {
    count: HEADS,
    dim: DIM,
    rope: ROPE,
    scale: 0.05,
};
const UNTILED: Heads = Heads {
    count: 4,
    dim: 64,
    rope: 16,
    scale: 0.125,
};

/// A value of `n` within -1 and 1, for keys and queries that differ from one another.
fn value(n: usize) -> f32 {
    float(n * 7919 % 2001) / 1000.0 - 1.0
}

/// All of `values` converted to f16 at once, as a pass converts the f32 rows.
fn converted(values: &[f32]) -> Buffer<u16> {
    let floats = GPU.upload(values).unwrap();
    let mut halves = GPU.zeroed::<u16>(values.len()).unwrap();
    KERNELS
        .halves(&floats.slice(..), &mut halves.slice_mut(..))
        .unwrap();
    halves
}

/// The bits of what attention on the tensor cores gives a token whose list names a ring row, its
/// own key and the first `count` of the compressed rows `halves`.
fn attended(halves: &CudaSlice<u16>, count: usize) -> Vec<u32> {
    let pattern = |n: usize| (0..n).map(value).collect::<Vec<f32>>();
    let queries = GPU.upload(&pattern(HEADS * DIM)).unwrap();
    let (ring, chunk) = (
        GPU.upload(&pattern(DIM)).unwrap(),
        GPU.upload(&pattern(DIM)).unwrap(),
    );
    let list: Vec<u32> = (0..u32::try_from(count + 2).unwrap()).collect();
    let listed = [i32::try_from(list.len()).unwrap()];
    let (lists, counts) = (GPU.upload(&list).unwrap(), GPU.upload(&listed).unwrap());
    let rotations = Rope::new(ROPE, 10_000.0, None).table(Position(0), 1);
    let (rotations, sinks) = (
        GPU.upload(&rotations).unwrap(),
        GPU.upload(&[0.0; HEADS]).unwrap(),
    );
    let own = KERNELS.own_halves(&ring, 1, &chunk, TILED);
    let keys = KeyRows {
        ring: &ring,
        window: 1,
        chunk: &chunk,
        halves: own.as_deref(),
        compressed: Some(CompressedRows::Halves(halves)),
        lists: &lists,
        counts: &counts,
        stride: list.len(),
    };
    let out = KERNELS
        .attend_grouped(&queries, &keys, &sinks, &rotations, TILED, false, 1, false)
        .unwrap();
    GPU.download(&out.into_iter().next().unwrap().into_floats())
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Asserts `keys` hold `host` in their form: in f32 its values, in f16 rows that equal and attend
/// as all of it converted at once does, to the bit.
fn assert_kept(keys: &Keys, host: &[f32]) -> Result<(), TestCaseError> {
    let len = host.len();
    prop_assert_eq!(keys.len(), len);
    match keys {
        Keys::Floats(rows) => prop_assert_eq!(&GPU.download(&rows.rows).unwrap()[..len], host),
        Keys::Halves(rows) => {
            let at_once = converted(host);
            let kept = GPU.download(&rows.rows).unwrap();
            prop_assert_eq!(&kept[..len], &GPU.download(&at_once).unwrap()[..]);
            prop_assert_eq!(
                attended(&rows.rows, len / DIM),
                attended(&at_once, len / DIM)
            );
        }
    }
    Ok(())
}

/// Adds `new` to `keys` and `host`, asserting the keys hold them in no more bytes than
/// `row_bytes` counts, the values they grow from included.
fn add(keys: &mut Keys, host: &mut Vec<f32>, new: Vec<f32>) -> Result<(), TestCaseError> {
    let (_, before, _) = keys.held();
    keys.append(&KERNELS, &GPU.upload(&new).unwrap()).unwrap();
    host.extend(new);
    let (len, after, size) = keys.held();
    let held = if after == before {
        after
    } else {
        before + after
    };
    prop_assert!(held * size <= row_bytes(len), "{held} values for {len}");
    assert_kept(keys, host)
}

/// Adds rows of `heads` to keys a pass of `passes` rows at a time, asserting after each that they
/// are kept; then, from a copy taken after pass `copied`, does the same with other rows on the
/// copy, and asserts the first keys are still kept.
fn keep_passes(heads: Heads, passes: &[usize], copied: usize) -> Result<(), TestCaseError> {
    let mut keys = Keys::new(&KERNELS, heads).unwrap();
    let mut host = Vec::new();
    let mut copy = None;
    for (pass, &rows) in passes.iter().enumerate() {
        let new = (host.len()..host.len() + rows * heads.dim).map(value);
        add(&mut keys, &mut host, new.collect())?;
        if pass == copied {
            copy = Some((keys.clone(), host.clone()));
        }
    }
    if let Some((mut copy, mut copied)) = copy {
        for &rows in passes {
            let new = (copied.len()..copied.len() + rows * heads.dim).map(|n| -value(n + 1));
            add(&mut copy, &mut copied, new.collect())?;
        }
        assert_kept(&keys, &host)?;
    }
    Ok(())
}

/// Keys take the form their kernels read: f16 for heads the tensor cores take, f32 for others.
#[test]
fn keys_take_the_form_their_kernels_read() {
    for heads in [
        TILED,
        UNTILED,
        Heads { count: 64, ..TILED },
        Heads { count: 16, ..TILED },
    ] {
        let halves = matches!(Keys::new(&KERNELS, heads).unwrap(), Keys::Halves(_));
        assert_eq!(halves, KERNELS.in_tiles(heads), "{heads:?}");
    }
}

/// Kept f16 keys attend as converted at once after passes that grow the rows, and on a copy.
#[test]
fn kept_halves_attend_after_growth_and_on_a_copy() {
    assert!(
        KERNELS.in_tiles(TILED),
        "a GPU with the tensor cores' kernels"
    );
    keep_passes(TILED, &[2, 9, 1, 17], 1).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Keys hold what was added in either form, however the rows fall into passes, also on a
    /// copy: f32 rows the values, f16 rows what converting all of them at once gives, which
    /// attends to the same floats, as a key's f16 depends on that key alone.
    #[test]
    fn kept_keys_hold_their_rows_however_added(
        heads in proptest::sample::select(vec![TILED, UNTILED]),
        passes in vec(1_usize..20, 1..6),
        copied in 0_usize..6,
    ) {
        keep_passes(heads, &passes, copied)?;
    }
}
