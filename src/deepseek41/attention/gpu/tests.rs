use super::Keys;
use crate::deepseek41::attention::{Attention, window_keys};
use crate::deepseek41::config::{AttentionSizes, Config};
use crate::deepseek41::fixture::{Reference, onto};
use crate::deepseek41::kernels::{CompressedRows, Heads, Kernels, KeyRows, Picked};
use crate::deepseek41::load::Loader;
use crate::deepseek41::rope::Rope;
use crate::gguf::GgmlType;
use crate::gpu::{Buffer, Gpu, GpuError};
use crate::matrix::Matrix;
use crate::products::Written;
use crate::sequence::fixture::{Only, only};
use crate::sequence::{Part, Sequence, Walk};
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
        let mut host = Part::<f32>::window(1, window);
        *host.on_host_mut() = vec![f32::NAN; window];
        let mut ring = vec![usize::MAX; window];
        for p in 0..start {
            ring[p % window] = p;
            host.on_host_mut()[p % window] = float(p);
        }
        for t in 0..tokens {
            let position = start + t;
            host.on_host_mut()[position % window] = float(position);
            let held = window_keys(&host, position).map(|k| Key::Position(k[0]));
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

/// Keys of `heads` in the form their kernels read, alone in a sequence.
fn keys_alone(heads: Heads) -> Sequence<Only<Keys>> {
    let keys = if KERNELS.in_tiles(heads) {
        Keys::Halves(Part::rows(heads.dim, 1))
    } else {
        Keys::Floats(Part::rows(heads.dim, 1))
    };
    let show = |keys: &mut Keys, next: usize, walk: &mut Walk| -> Result<(), GpuError> {
        match keys {
            Keys::Floats(keys) => walk.part(keys, next),
            Keys::Halves(keys) => walk.part(keys, next),
        }
    };
    only(keys, show)
}

/// Asserts `keys` hold `host` in their form: in f32 its values, in f16 rows that equal and attend
/// as all of it converted at once does, to the bit.
fn assert_kept(keys: &Keys, host: &[f32]) -> Result<(), TestCaseError> {
    let len = host.len();
    match keys {
        Keys::Floats(rows) => {
            prop_assert_eq!(&GPU.download(rows.on_gpu()).unwrap()[..len], host);
        }
        Keys::Halves(rows) => {
            let at_once = converted(host);
            let kept = GPU.download(rows.on_gpu()).unwrap();
            prop_assert_eq!(&kept[..len], &GPU.download(&at_once).unwrap()[..]);
            prop_assert_eq!(
                attended(rows.on_gpu(), len / DIM),
                attended(&at_once, len / DIM)
            );
        }
    }
    Ok(())
}

/// Adds the rows `new`, `dim` values each, to the keys of `sequence` and to `host`, asserting the
/// keys hold them.
fn add(
    sequence: &mut Sequence<Only<Keys>>,
    host: &mut Vec<f32>,
    dim: usize,
    new: Vec<f32>,
) -> Result<(), TestCaseError> {
    let first = host.len() / dim;
    let end = Position(u32::try_from(first + new.len() / dim).unwrap());
    sequence.make_room(Some(&GPU), end).unwrap();
    let keys = &mut sequence.parts_mut().held;
    (keys.put(&KERNELS, first, &GPU.upload(&new).unwrap())).unwrap();
    host.extend(new);
    assert_kept(keys, host)?;
    sequence.read_to(end);
    Ok(())
}

/// Adds rows of `heads` to keys a pass of `passes` rows at a time, asserting after each that they
/// are kept; then, in a copy saved after pass `copied` and put back, does the same with other rows,
/// and asserts the first keys are still kept.
fn keep_passes(heads: Heads, passes: &[usize], copied: usize) -> Result<(), TestCaseError> {
    let (mut keys, mut host) = (keys_alone(heads), Vec::new());
    let mut copy = None;
    for (pass, &rows) in passes.iter().enumerate() {
        let new = (host.len()..host.len() + rows * heads.dim).map(value);
        add(&mut keys, &mut host, heads.dim, new.collect())?;
        if pass == copied {
            copy = Some((keys.save(Some(&GPU)).unwrap(), host.clone()));
        }
    }
    if let Some((saved, mut copied)) = copy {
        let mut copy = keys_alone(heads);
        copy.load(Some(&GPU), saved).unwrap();
        for &rows in passes {
            let new = (copied.len()..copied.len() + rows * heads.dim).map(|n| -value(n + 1));
            add(&mut copy, &mut copied, heads.dim, new.collect())?;
        }
        assert_kept(&keys.parts().held, &host)?;
    }
    Ok(())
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
