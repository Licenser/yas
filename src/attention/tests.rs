use super::at::{At, InTurn, Standing};
use super::{
    AttentionKernels, GROUP_KEYS, Gates, Heads, HeadsIn, HeadsOut, MASK_BLOCK, Mask, Pairs, Pass,
    Picks, Prepare, Split, Stored, bytes,
};
use crate::deepseek41::rope::Rope;
use crate::fixture::{assert_close, halves, norm, rounded, sigmoid, values};
use crate::gpu::{Buffer, Each, Forms, Gpu, own_blackwell};
use crate::lookup::given::Places;
use crate::products::Written;
use crate::quant::Rounding;
use crate::tokens::Position;
use half::f16;
use std::sync::LazyLock;

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<AttentionKernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| AttentionKernels::new(gpu).unwrap()));

/// The same with the queries of every whole pass in registers, on architectures with such kernels.
static HELD: LazyLock<Each<AttentionKernels<'static>>> = LazyLock::new(|| {
    Each::new(|gpu| {
        let mut kernels = AttentionKernels::new(gpu).unwrap();
        if let Some(held) = &mut kernels.attend_held {
            held.past = [[0; 2]; 2];
        }
        kernels
    })
});

/// The host's query or key head: normed, then `pairs` of `rope_dim` of its values turned with the angles of `base`,
/// the first `in_turn` pairs by each of `place` in turn and the others by the first.
fn prepared(
    head: &[f32],
    weight: &[f32],
    (rope_dim, pairs): (usize, Pairs),
    base: f32,
    (place, InTurn(in_turn)): ([u32; 3], InTurn),
) -> Vec<f32> {
    let mut out = norm(head, weight, 1e-6);
    let half = rope_dim / 2;
    for i in 0..half {
        let [one, other] = match pairs {
            Pairs::Halves => [i, i + half],
            Pairs::Adjacent => [2 * i, 2 * i + 1],
            Pairs::LastAdjacent => [2 * i, 2 * i + 1].map(|d| head.len() - rope_dim + d),
        };
        #[allow(clippy::cast_precision_loss)]
        let theta = f64::from(place[if i < in_turn { i % 3 } else { 0 }])
            * f64::from(base).powf(-2.0 * i as f64 / rope_dim as f64);
        let (sin, cos) = theta.sin_cos();
        let (a, b) = (f64::from(out[one]), f64::from(out[other]));
        #[allow(clippy::cast_possible_truncation)]
        let turned = [(a * cos - b * sin) as f32, (a * sin + b * cos) as f32];
        [out[one], out[other]] = turned;
    }
    out
}

/// Heads of `dim` in 8 bits, one after the other, written by the host.
fn in_bytes(heads: &[f32], dim: usize) -> Vec<u8> {
    let width = bytes::head_bytes(dim);
    let mut out = vec![0; heads.len() / dim * width];
    for (head, out) in heads.chunks(dim).zip(out.chunks_mut(width)) {
        bytes::write(head, out);
    }
    out
}

/// The values of heads of `dim` in 8 bits, read by the host.
fn of_bytes(stored: &[u8], dim: usize) -> Vec<f32> {
    let width = bytes::head_bytes(dim);
    let mut out = vec![0.0; stored.len() / width * dim];
    for (head, out) in stored.chunks(width).zip(out.chunks_mut(dim)) {
        bytes::read(head, out);
    }
    out
}

/// Heads taken from a strided layout are normed and turned by their positions into their rows: pairs
/// whose values two lanes write or one, neighbours, all or a part of them by a picture's rows and columns, more heads
/// than a block takes, and heads kept as they are.
#[test]
fn heads_are_normed_and_turned_into_their_rows() {
    for kernels in KERNELS.each() {
        let line = (Places::Line(7), InTurn(0));
        for stands in [line, (pictured(), InTurn(32)), (pictured(), InTurn(30))] {
            for pairs in [Pairs::Halves, Pairs::Adjacent, Pairs::LastAdjacent] {
                heads_are_prepared(kernels, 4, 64, (16, pairs), &stands);
                heads_are_prepared(kernels, 5, 128, (64, pairs), &stands);
                heads_are_prepared(kernels, 3, 64, (64, pairs), &stands);
            }
            heads_are_prepared(kernels, 16, 256, (0, Pairs::Halves), &stands);
        }
    }
}

/// The sections of Qwen4's heads name all their pairs in turn, those of Hy4.1 Flash's leave the last two to the time; others
/// than the first ones in turn are none.
#[test]
fn sections_say_which_pairs_turn_in_turn() {
    let of = |sections: &[usize]| InTurn::of(sections, 32);
    assert_eq!(of(&[11, 11, 10, 0]), Some(InTurn(32)));
    assert_eq!(of(&[12, 10, 10]), Some(InTurn(30)));
    assert_eq!(of(&[32, 0, 0, 0]), Some(InTurn(0)));
    for other in [&[8, 16, 8, 0][..], &[12, 10, 9], &[10, 10, 10, 2], &[32, 0]] {
        assert_eq!(of(other), None, "{other:?}");
    }
}

/// Seven tokens that each stand at a time, a row and a column of their own.
fn pictured() -> Places {
    let place = |n: u32| [40, 41 + n % 3, 50 + 9 * n];
    Places::Each((0..7).map(place).collect())
}

/// Where the `n`th token of `places` stands, those of a line being `apart`.
fn place(places: &Places, n: usize, apart: usize) -> [u32; 3] {
    match places {
        Places::Line(first) => [u32::try_from(first + n * apart).unwrap(); 3],
        Places::Each(places) => places[n],
    }
}

/// `heads` heads a token of `dim` values, normed and `pairs` of `rope_dim` of them turned by where they stand, or neither
/// where that is none, against the host's.
fn heads_are_prepared(
    kernels: &'static AttentionKernels<'static>,
    heads: usize,
    dim: usize,
    (rope_dim, pairs): (usize, Pairs),
    (places, in_turn): &(Places, InTurn),
) {
    let gpu = kernels.gpu;
    let (tokens, first_row) = (3, 5);
    let standing = Standing::new(gpu, places.clone(), *in_turn).unwrap();
    let from = values(6, tokens * heads * 2 * dim, 2.0);
    let weight = values(7, dim, 1.5);
    let mut want = vec![0.0; (first_row + tokens) * heads * dim];
    for t in 0..tokens {
        for h in 0..heads {
            let head = &from[(t * heads + h) * 2 * dim..][..dim];
            let row = match rope_dim {
                0 => head.to_vec(),
                _ => prepared(
                    head,
                    &weight,
                    (rope_dim, pairs),
                    1e4,
                    (place(places, t, 1), *in_turn),
                ),
            };
            want[((first_row + t) * heads + h) * dim..][..dim].copy_from_slice(&row);
        }
    }
    let mut got = gpu.upload(&vec![f16::ZERO; want.len()]).unwrap();
    let weight_on = gpu.upload(&weight).unwrap();
    let prepare = Prepare {
        norm: (rope_dim > 0).then_some(&weight_on),
        rope_dim,
        rope_base: 1e4,
        pairs,
        at: standing.at(),
        eps: 1e-6,
    };
    let layout = HeadsIn {
        stride: 2 * dim,
        offset: 0,
        heads,
    };
    kernels
        .prepare_heads(
            &gpu.upload(&from).unwrap(),
            layout,
            prepare,
            &mut got,
            HeadsOut::packed(dim),
            first_row,
            tokens,
        )
        .unwrap();
    let got: Vec<f32> = (gpu.download(&got).unwrap().iter())
        .map(|v| v.to_f32())
        .collect();
    assert_close(&got, &rounded(&want), 2e-3, "prepared heads");
    let mut got = gpu.zeros(want.len()).unwrap();
    kernels
        .prepare_heads_f32(
            &gpu.upload(&from).unwrap(),
            layout,
            prepare,
            &mut got,
            HeadsOut::packed(dim),
            first_row,
            tokens,
        )
        .unwrap();
    assert_close(
        &gpu.download(&got).unwrap(),
        &want,
        1e-4,
        "prepared heads in f32",
    );
    let mut got = gpu.upload(&in_bytes(&vec![0.0; want.len()], dim)).unwrap();
    kernels
        .prepare_heads_bytes(
            &gpu.upload(&from).unwrap(),
            layout,
            prepare,
            &mut got,
            dim,
            first_row,
            tokens,
        )
        .unwrap();
    // A level apart at most, where a value lies between two.
    let got = of_bytes(&gpu.download(&got).unwrap(), dim);
    let kept = of_bytes(&in_bytes(&want, dim), dim);
    let largest = want.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
    for (got, want) in got.iter().zip(&kept) {
        assert!(
            (got - want).abs() <= 1.01 * largest / 127.0,
            "{got} for {want} in 8 bits"
        );
    }
}

/// A key of two parts, one normed and one turned, lies in one row: each part goes to its place and leaves the
/// other's as it is.
#[test]
fn parts_of_a_head_go_into_one_row() {
    let (plain, turned, tokens) = (512, 64, 3);
    let whole = plain + turned;
    let from = values(8, tokens * whole, 2.0);
    let weight = values(9, plain, 1.5);
    let rows = from.chunks(whole).zip(7..);
    let want = rows.flat_map(|(row, position)| {
        let mut out = norm(&row[..plain], &weight, 1e-6);
        let mut last = row[plain..].to_vec();
        let rope = Rope::new(turned, 8e6, None);
        rope.at(Position(position)).apply(&mut last);
        out.extend(last);
        out
    });
    let want: Vec<f32> = want.collect();
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (from, weight) = (gpu.upload(&from).unwrap(), gpu.upload(&weight).unwrap());
        let mut got = gpu.upload(&vec![f16::ZERO; want.len()]).unwrap();
        let parts = [(0, plain, Some(&*weight), 0), (plain, turned, None, turned)];
        for (offset, dim, norm, rope_dim) in parts {
            let prepare = Prepare {
                norm,
                rope_dim,
                rope_base: 8e6,
                pairs: Pairs::Adjacent,
                at: At::Line(7),
                eps: 1e-6,
            };
            let layout = HeadsIn {
                stride: whole,
                offset,
                heads: 1,
            };
            let out = HeadsOut {
                dim,
                stride: whole,
                offset,
            };
            let prepared = kernels.prepare_heads(&from, layout, prepare, &mut got, out, 0, tokens);
            prepared.unwrap();
        }
        let got = gpu.download(&got).unwrap();
        let got: Vec<f32> = got.iter().map(|v| v.to_f32()).collect();
        assert_close(&got, &rounded(&want), 2e-3, "a key of two parts");
    }
}

/// Heads that stand several positions apart turn by those.
#[test]
fn heads_turn_by_positions_apart() {
    let (dim, turned, tokens, first, apart) = (128, 64, 3, 8, 4);
    let from = values(10, tokens * dim, 2.0);
    let weight = values(11, dim, 1.5);
    let pairs = Pairs::LastAdjacent;
    let rows = from.chunks(dim).enumerate().flat_map(|(n, row)| {
        let stands = (place(&Places::Line(first), n, apart), InTurn(0));
        prepared(row, &weight, (turned, pairs), 1e7, stands)
    });
    let want: Vec<f32> = rows.collect();
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (from, weight) = (gpu.upload(&from).unwrap(), gpu.upload(&weight).unwrap());
        let mut got = gpu.zeros(want.len()).unwrap();
        let prepare = Prepare {
            norm: Some(&weight),
            rope_dim: turned,
            rope_base: 1e7,
            pairs,
            at: At::Spaced { first, apart },
            eps: 1e-6,
        };
        let (one, packed) = (HeadsIn::packed(1, dim), HeadsOut::packed(dim));
        let done = kernels.prepare_heads_f32(&from, one, prepare, &mut got, packed, 0, tokens);
        done.unwrap();
        assert_close(&gpu.download(&got).unwrap(), &want, 1e-4, "heads apart");
    }
}

/// The pooled key of each block a pass completes: the mean of its rows' index keys, normed and
/// turned by where the block's first token stands.
#[test]
fn blocks_pool_their_rows_normed_and_turned() {
    let each = [
        (Places::Line(7), InTurn(0), Pairs::Halves),
        (pictured(), InTurn(32), Pairs::Halves),
        (pictured(), InTurn(30), Pairs::Halves),
        (Places::Line(7), InTurn(0), Pairs::Adjacent),
    ];
    for (kernels, (places, in_turn, pairs)) in KERNELS
        .each()
        .flat_map(|k| each.iter().map(move |p| (k, p)))
    {
        let gpu = kernels.gpu;
        let standing = Standing::new(gpu, places.clone(), *in_turn).unwrap();
        let (dim, rope_dim, ratio, rows) = (128, 64, 4, 43);
        let raw = rounded(&values(12, rows * dim, 2.0));
        let weight = values(13, dim, 1.5);
        let (first, count) = (3, 7);
        let mut want = vec![0.0; (first + count) * dim];
        for b in first..first + count {
            let mut mean = vec![0.0_f32; dim];
            for r in b * ratio..(b + 1) * ratio {
                for (m, v) in mean.iter_mut().zip(&raw[r * dim..][..dim]) {
                    *m += v;
                }
            }
            for m in &mut mean {
                #[allow(clippy::cast_precision_loss)]
                let share = *m / ratio as f32;
                *m = share;
            }
            let stands = (place(places, b - first, ratio), *in_turn);
            let key = prepared(&mean, &weight, (rope_dim, *pairs), 1e4, stands);
            want[b * dim..][..dim].copy_from_slice(&key);
        }
        let weight_on = gpu.upload(&weight).unwrap();
        let prepare = Prepare {
            norm: Some(&weight_on),
            rope_dim,
            rope_base: 1e4,
            pairs: *pairs,
            at: standing.at(),
            eps: 1e-6,
        };
        let mut got = gpu.zeros(want.len()).unwrap();
        let raw_on = gpu.upload(&halves(&raw)).unwrap();
        let raw_on = raw_on.slice(first * ratio * dim..);
        (kernels.pool_blocks(&raw_on, prepare, &mut got, dim, ratio, first, count)).unwrap();
        let got = gpu.download(&got).unwrap();
        assert_close(
            &got[first * dim..],
            &want[first * dim..],
            1e-4,
            "pooled keys",
        );
    }
}

/// The host's mask bytes, a byte a tile of rows and token: a token's bits are the rows of its
/// picked blocks of `ratio` rows and of every block from the first it does not see whole on.
fn mask_on_host(
    picks: &[Vec<u32>],
    rows: usize,
    start: usize,
    stride: usize,
    ratio: usize,
) -> Vec<u8> {
    let tiles = rows.div_ceil(GROUP_KEYS);
    let per = GROUP_KEYS / MASK_BLOCK;
    let mut bytes = vec![0_u8; tiles * stride];
    for slot in 0..stride {
        let t = slot.min(picks.len() - 1);
        let open = (start + t + 1) / ratio;
        for bit in 0..tiles * per {
            let block = bit * MASK_BLOCK / ratio;
            if block >= open || picks[t].contains(&u32::try_from(block).unwrap()) {
                bytes[bit / per * stride + slot] |= 1 << (bit % per);
            }
        }
    }
    bytes
}

/// Each token's picks, in key order, set its bits of the mask, and so do the blocks from its own
/// unfinished one on; the slots past the tokens take the last token's bits. A block takes one bit,
/// several, or those of more than a tile.
#[test]
fn picks_set_their_tokens_bits() {
    for kernels in KERNELS.each() {
        for ratio in [MASK_BLOCK, 2 * MASK_BLOCK, 3 * MASK_BLOCK, 10 * MASK_BLOCK] {
            picks_of_blocks_set_their_bits(kernels, ratio);
        }
    }
}

/// [`picks_set_their_tokens_bits`] for blocks of `ratio` rows.
fn picks_of_blocks_set_their_bits(kernels: &'static AttentionKernels<'static>, ratio: usize) {
    let gpu = kernels.gpu;
    let (tokens, start, k) = (11, 300, 20);
    let rows = start + tokens;
    let picks: Vec<Vec<u32>> = (0..tokens)
        .map(|t| {
            let open = u32::try_from((start + t + 1) / ratio).unwrap();
            let step = u32::try_from(3 + t % 4).unwrap();
            (0..open).step_by(step as usize).take(k).collect()
        })
        .collect();
    let mut flat = vec![0_u32; tokens * k];
    for (t, row) in picks.iter().enumerate() {
        flat[t * k..][..row.len()].copy_from_slice(row);
    }
    let counts: Vec<i32> = picks
        .iter()
        .map(|row| i32::try_from(row.len()).unwrap())
        .collect();
    let (flat, counts) = (gpu.upload(&flat).unwrap(), gpu.upload(&counts).unwrap());
    let mask = kernels
        .pick_mask(&flat, &counts, k, tokens, rows, start, ratio)
        .unwrap();
    let got = gpu.download(&mask.bytes).unwrap();
    let want = mask_on_host(&picks, rows, start, mask.stride, ratio);
    assert_eq!(got, want, "blocks of {ratio} rows");
}

/// Whether token `t` of a masked test attends over the rows of `block`, of `ratio` rows: its own
/// block, and a fifth of the blocks in the first of every three runs of eight, so that whole tiles
/// go unpicked.
fn picked(t: usize, block: usize, start: usize, ratio: usize) -> bool {
    let per = GROUP_KEYS / MASK_BLOCK;
    block == (start + t) / ratio
        || (block % (3 * per) < per && (block * 7 + t * 3).is_multiple_of(5))
}

/// The rows the tokens of a test attend over: every row, or the blocks [`picked`] gives them in a
/// mask, or the same blocks in lists, of as many rows as it says, gathered.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Over {
    All,
    Masked,
    /// Those of the mask that each unit of tokens shares.
    Shared,
    Gathered(usize),
}

/// The attention of `tokens` tokens after `start` rows, its rows split in parts of `part`, against
/// the host's: each query attends over the rows up to its own position, of the blocks [`picked`]
/// gives it but for [`Over::All`], its group's key head, and its output is gated by the sigmoid of
/// its gate, or not at all without.
fn attends_as_the_host(
    kernels: &'static AttentionKernels<'static>,
    tokens: usize,
    start: usize,
    part: Option<usize>,
    over: Over,
) {
    attends_in_groups(kernels, 8, tokens, start, part, over);
}

/// The host's outputs of the heads of `queries` over the rows of `keys` and `cache` that `seen` tells of
/// their token, each gated by the sigmoid of its gate in the second half of its stride of `gates`, and ungated.
fn attended_on_host(
    [queries, keys, cache, gates]: [&[f32]; 4],
    [heads, kv_heads, dim]: [usize; 3],
    seen: impl Fn(usize, usize) -> bool,
) -> [Vec<f32>; 2] {
    let (tokens, rows) = (queries.len() / (heads * dim), keys.len() / (kv_heads * dim));
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (dim as f32).sqrt();
    let mut want = vec![0.0; tokens * heads * dim];
    let mut ungated = want.clone();
    for t in 0..tokens {
        for h in 0..heads {
            let kv = h / (heads / kv_heads);
            let query = &queries[(t * heads + h) * dim..][..dim];
            let scores: Vec<f32> = (0..rows)
                .map(|r| {
                    let key = &keys[(r * kv_heads + kv) * dim..][..dim];
                    let score = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale;
                    if seen(t, r) { score } else { f32::NEG_INFINITY }
                })
                .collect();
            let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..dim {
                let sum: f32 = (weights.iter().enumerate())
                    .map(|(r, w)| w * cache[(r * kv_heads + kv) * dim + d])
                    .sum();
                let gate = gates[(t * heads + h) * 2 * dim + dim + d];
                ungated[(t * heads + h) * dim + d] = sum / total;
                want[(t * heads + h) * dim + d] = sum / total * sigmoid(gate);
            }
        }
    }
    [want, ungated]
}

/// Rows split in parts of `part`, or whole.
fn split_in(part: Option<usize>) -> Split {
    part.map_or(Split::Whole, Split::Parts)
}

/// [`attends_as_the_host`] with `group` query heads to each key head.
fn attends_in_groups(
    kernels: &'static AttentionKernels<'static>,
    group: usize,
    tokens: usize,
    start: usize,
    part: Option<usize>,
    over: Over,
) {
    let gpu = kernels.gpu;
    let ratio = match over {
        Over::All | Over::Masked | Over::Shared => MASK_BLOCK,
        Over::Gathered(ratio) => ratio,
    };
    let masked = over != Over::All;
    let (heads, kv_heads, dim) = (2 * group, 2, 256);
    let rows = start + tokens;
    let queries = rounded(&values(8, tokens * heads * dim, 3.0));
    let keys = rounded(&values(9, rows * kv_heads * dim, 1.0));
    let cache = rounded(&values(10, rows * kv_heads * dim, 1.0));
    let gates = values(11, tokens * heads * 2 * dim, 3.0);
    let seen =
        |t: usize, r: usize| r <= start + t && (!masked || picked(t, r / ratio, start, ratio));
    let [want, ungated] = attended_on_host(
        [&queries, &keys, &cache, &gates],
        [heads, kv_heads, dim],
        seen,
    );
    let layout = HeadsIn {
        stride: 2 * dim,
        offset: dim,
        heads,
    };
    let packed = [&keys, &cache].map(|x| gpu.upload(&in_bytes(x, dim)).unwrap());
    let unpacked =
        [&keys, &cache].map(|x| (gpu.upload(&halves(&of_bytes(&in_bytes(x, dim), dim)))).unwrap());
    let queries = gpu.upload(&halves(&queries)).unwrap();
    // Rows still to be written may hold anything.
    let unwritten = vec![f16::NAN; MASK_BLOCK * kv_heads * dim];
    let [keys, cache] = [keys, cache].map(|x| {
        gpu.upload(&[halves(&x), unwritten.clone()].concat())
            .unwrap()
    });
    let mask = mask_of(gpu, tokens, start);
    let (list, counts) = lists_of(gpu, tokens, start, ratio);
    let picks = match over {
        Over::All => None,
        Over::Gathered(ratio) => Some(Picks::Blocks {
            list: list.slice(..),
            counts: (tokens > 1).then_some(&*counts),
            ratio,
        }),
        Over::Masked | Over::Shared => Some(Picks::Mask(&mask)),
    };
    let gates = gpu.upload(&gates).unwrap();
    let gates = gates.slice(..);
    let gates = Gates {
        rows: &gates,
        layout,
    };
    let grouped = Heads {
        queries: heads,
        keys: kv_heads,
        dim,
    };
    let shared = (over == Over::Shared).then(|| {
        let per = AttentionKernels::unit(group).unwrap();
        kernels.share_blocks(&mask, tokens, start, per).unwrap()
    });
    let attended = |stored, gates, reads| {
        if let Some(shared) = &shared {
            let both = (&queries.slice(..), stored);
            return kernels
                .attend_shared(both, grouped, start, gates, shared, reads == Forms::HALVES)
                .unwrap();
        }
        kernels
            .attend_split(
                (&queries.slice(..), stored),
                grouped,
                start,
                gates,
                split_in(part),
                picks.as_ref(),
                reads,
            )
            .unwrap()
    };
    let what = format!(
        "{group} heads a key head, {tokens} tokens after {start} rows in parts of {part:?}, over {over:?}"
    );
    let floats = |x: &Buffer<f32>| gpu.download(x).unwrap();
    let stored = Stored::Halves([&keys, &cache]);
    let got = floats(&attended(stored, None, Forms::FLOATS).into_floats());
    assert_close(&got, &ungated, 2e-3, &format!("{what}, ungated"));
    let got = floats(&attended(stored, Some(gates), Forms::FLOATS).into_floats());
    assert_close(&got, &want, 2e-3, &what);
    let rounded = attended(stored, Some(gates), Forms::HALVES);
    let rounded = rounded.tokens().halves().unwrap();
    let own = gpu.download(rounded).unwrap();
    assert!(own == halves(&got), "{what}, in f16");
    // Rows in 8 bits give the bits of the same values in f16.
    let [from_bytes, from_halves] = [
        Stored::Bytes([&packed[0], &packed[1]]),
        Stored::Halves([&unpacked[0], &unpacked[1]]),
    ]
    .map(|stored| floats(&attended(stored, Some(gates), Forms::FLOATS).into_floats()));
    assert!(from_bytes == from_halves, "{what}, over rows in 8 bits");
}

/// The blocks of `ratio` rows before its unfinished one that [`picked`] gives each of `tokens` tokens
/// after `start` rows, in key order in as many slots a token, and how many it fills.
fn lists_of(gpu: &Gpu, tokens: usize, start: usize, ratio: usize) -> (Buffer<u32>, Buffer<i32>) {
    let of = |t: usize| -> Vec<u32> {
        let done = (0..(start + t + 1) / ratio).filter(|&block| picked(t, block, start, ratio));
        done.map(|block| u32::try_from(block).unwrap()).collect()
    };
    let lists: Vec<Vec<u32>> = (0..tokens).map(of).collect();
    let slots = lists.iter().map(Vec::len).max().unwrap();
    let counts: Vec<i32> = (lists.iter())
        .map(|list| i32::try_from(list.len()).unwrap())
        .collect();
    let unfilled = |mut list: Vec<u32>| {
        list.resize(slots, u32::MAX);
        list
    };
    let list: Vec<u32> = lists.into_iter().flat_map(unfilled).collect();
    (gpu.upload(&list).unwrap(), gpu.upload(&counts).unwrap())
}

/// The mask of the blocks [`picked`] gives `tokens` tokens after `start` rows.
fn mask_of(gpu: &Gpu, tokens: usize, start: usize) -> Mask {
    let rows = start + tokens;
    let stride = tokens.next_multiple_of(8);
    let per = GROUP_KEYS / MASK_BLOCK;
    let mut bytes = vec![0_u8; rows.div_ceil(GROUP_KEYS) * stride];
    for (i, byte) in bytes.iter_mut().enumerate() {
        let (tile, t) = (i / stride, (i % stride).min(tokens - 1));
        for bit in 0..per {
            if picked(t, tile * per + bit, start, MASK_BLOCK) {
                *byte |= 1 << bit;
            }
        }
    }
    Mask {
        bytes: gpu.upload(&bytes).unwrap(),
        stride,
        most: rows.div_ceil(MASK_BLOCK),
    }
}

/// One token over one row, and over rows that end mid-tile, whole and split at tile edges and
/// between them.
#[test]
fn a_token_attends_over_its_rows_whole_or_split() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 1, 0, None, Over::All);
        attends_as_the_host(kernels, 1, 300, None, Over::All);
        attends_as_the_host(kernels, 1, 300, Some(32), Over::All);
        attends_as_the_host(kernels, 1, 300, Some(96), Over::All);
    }
}

/// Tokens that fill no whole block, starting mid-tile, see only the rows up to their own, whole
/// and split; a split can hold no row a token sees.
#[test]
fn tokens_attend_over_the_rows_up_to_their_own() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 13, 21, None, Over::All);
        attends_as_the_host(kernels, 13, 21, Some(32), Over::All);
        attends_as_the_host(kernels, 19, 45, Some(64), Over::All);
    }
}

/// Tokens attend over the rows of the blocks their masks pick alone, whole and split, past tiles
/// that no token of a block picks; a split can hold no row a token picks.
#[test]
fn tokens_attend_over_the_blocks_they_pick() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 1, 600, None, Over::Masked);
        attends_as_the_host(kernels, 1, 600, Some(96), Over::Masked);
        attends_as_the_host(kernels, 9, 600, None, Over::Masked);
        attends_as_the_host(kernels, 9, 600, Some(128), Over::Masked);
    }
}

/// Units of tokens attend over the blocks any of them picks, each over its own alone: units that the
/// tokens do not fill, that take all of a block's queries or part of them, of one token too, and lists
/// that end inside a tile.
#[test]
fn units_of_tokens_attend_over_the_blocks_they_share() {
    for kernels in KERNELS.each() {
        for (group, tokens, start) in [(8, 19, 600), (12, 13, 603), (12, 5, 0), (64, 3, 130)] {
            attends_in_groups(kernels, group, tokens, start, None, Over::Shared);
        }
    }
}

/// A unit's list holds each block that one of its tokens picks, up to the token's own, in order and
/// with a bit for each token that does; entries of no token fill its last tile.
#[test]
fn units_list_the_blocks_their_tokens_pick() {
    for kernels in KERNELS.each() {
        for (per, tokens, start) in [(5, 23, 9000), (8, 16, 130), (1, 3, 1)] {
            let mask = mask_of(kernels.gpu, tokens, start);
            let shared = kernels.share_blocks(&mask, tokens, start, per).unwrap();
            let [lists, counts] = [
                kernels.gpu.download(&shared.lists).unwrap(),
                (kernels.gpu.download(&shared.counts).unwrap().iter())
                    .map(|count| count.unsigned_abs())
                    .collect(),
            ];
            for (unit, first) in (0..tokens).step_by(per).enumerate() {
                let of = |block: usize| {
                    (first..tokens.min(first + per))
                        .filter(|&t| block <= (start + t) / MASK_BLOCK)
                        .filter(|&t| picked(t, block, start, MASK_BLOCK))
                        .fold(0_u32, |bits, t| bits | 1 << (t - first))
                };
                let want: Vec<u32> = (0..(start + tokens).div_ceil(MASK_BLOCK))
                    .filter(|&block| of(block) != 0)
                    .map(|block| u32::try_from(block).unwrap() | of(block) << 24)
                    .collect();
                let what = format!("unit {unit} of {per} tokens after {start} rows");
                let count = counts[unit] as usize;
                let list = &lists[unit * shared.most..][..shared.most];
                assert_eq!(list[..count], want, "{what}");
                let filled = count.next_multiple_of(4);
                assert!(
                    list[count..filled].iter().all(|&entry| entry == 0),
                    "{what}"
                );
            }
        }
    }
}

/// A single token attends over its picked blocks gathered and its unfinished block's rows, whole
/// and split, its own block one to three rows in or just done.
#[test]
fn a_token_attends_over_the_blocks_it_picks_gathered() {
    for kernels in KERNELS.each() {
        for start in 600..604 {
            attends_as_the_host(kernels, 1, start, None, Over::Gathered(4));
            attends_as_the_host(kernels, 1, start, Some(32), Over::Gathered(4));
        }
    }
}

/// On each architecture, a single token's gathered blocks hold as many rows as the model's file
/// pools into one, within a tile of keys, across two, or more than a tile.
#[test]
fn a_gathered_block_holds_the_models_rows() {
    for kernels in KERNELS.each() {
        for ratio in [1, 3, 8, 40] {
            attends_as_the_host(kernels, 1, 603, None, Over::Gathered(ratio));
            attends_as_the_host(kernels, 1, 603, Some(32), Over::Gathered(ratio));
        }
    }
}

/// Several tokens attend each over a list of its own, of single rows or of blocks, longer and shorter
/// ones, whole and split, where a token's queries take a part of a block or more than one.
#[test]
fn tokens_attend_over_lists_of_their_own() {
    for kernels in KERNELS.each() {
        for (group, ratio, part) in [(16, 1, None), (16, 1, Some(32)), (70, 4, Some(96))] {
            attends_in_groups(kernels, group, 5, 601, part, Over::Gathered(ratio));
        }
    }
}

/// Tokens whose lists hold every row up to their own give the bits they give over every row, whole
/// and split: a model's tokens attend over every row until they see more than they pick.
#[test]
fn lists_of_every_row_give_the_bits_of_every_row() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (tokens, start, heads, dim) = (5, 90, 16, 256);
        let rows = start + tokens;
        let queries = gpu
            .upload(&halves(&values(8, tokens * heads * dim, 3.0)))
            .unwrap();
        let [keys, cache] =
            [9, 10].map(|seed| gpu.upload(&halves(&values(seed, rows * dim, 1.0))).unwrap());
        let all = (0..u32::try_from(rows).unwrap()).collect::<Vec<_>>();
        let list = gpu.upload(&all.repeat(tokens)).unwrap();
        let counts: Vec<i32> = (start + 1..=rows)
            .map(|n| i32::try_from(n).unwrap())
            .collect();
        let counts = gpu.upload(&counts).unwrap();
        let lists = Picks::Blocks {
            list: list.slice(..),
            counts: Some(&counts),
            ratio: 1,
        };
        let grouped = Heads {
            queries: heads,
            keys: 1,
            dim,
        };
        for part in [None, Some(32), Some(64)] {
            let attended = |picks| {
                let both = (&queries.slice(..), Stored::Halves([&keys, &cache]));
                let out = kernels.attend_split(
                    both,
                    grouped,
                    start,
                    None,
                    split_in(part),
                    picks,
                    Forms::FLOATS,
                );
                gpu.download(&out.unwrap().into_floats()).unwrap()
            };
            assert!(
                attended(Some(&lists)) == attended(None),
                "parts of {part:?}"
            );
            // The last token alone, which attends as if its list held every row.
            let own = queries.slice((tokens - 1) * heads * dim..);
            let both = (&own, Stored::Halves([&keys, &cache]));
            let alone = kernels.attend_split(
                both,
                grouped,
                rows - 1,
                None,
                split_in(part),
                None,
                Forms::FLOATS,
            );
            let alone = gpu.download(&alone.unwrap().into_floats()).unwrap();
            assert!(
                alone == attended(None)[(tokens - 1) * heads * dim..],
                "a token alone in parts of {part:?}"
            );
        }
    }
}

/// A few tokens attended in one launch have the bits each has in a pass of its own: over every row, and where a pass
/// goes past the budget, so that its first tokens attend over all they see and its last over their picks; from rows few
/// enough for one part to many parts, with gates and without, over rows in f16 and in 8 bits. Their int8 rows are the
/// roundings of the outputs.
#[test]
fn a_few_tokens_have_the_bits_of_each_alone() {
    // Query heads a key head, rows of a block, rows before the pass and the blocks a token picks at most.
    let cases = [
        (8, 4, 5, None),
        (8, 4, 603, Some(152)),
        (12, 4, 2050, Some(512)),
        (16, 1, 260, Some(263)),
        (20, 3, 130, Some(40)),
    ];
    for kernels in KERNELS.each() {
        for (group, ratio, start, budget) in cases {
            for tokens in [2, 5, 8] {
                gives_each_its_own_bits(kernels, (group, ratio), (start, tokens), budget);
            }
        }
    }
}

/// See [`a_few_tokens_have_the_bits_of_each_alone`], for `tokens` tokens after `start` rows.
fn gives_each_its_own_bits(
    kernels: &AttentionKernels,
    (group, ratio): (usize, usize),
    (start, tokens): (usize, usize),
    budget: Option<usize>,
) {
    let gpu = kernels.gpu;
    let grouped = Heads {
        queries: 2 * group,
        keys: 2,
        dim: 256,
    };
    let (width, rows) = (grouped.queries * grouped.dim, start + tokens);
    let queries = gpu
        .upload(&halves(&values(8, tokens * width, 3.0)))
        .unwrap();
    let kept = [9, 10].map(|seed| values(seed, rows * grouped.keys * grouped.dim, 1.0));
    let packed = (kept.each_ref()).map(|x| gpu.upload(&in_bytes(x, grouped.dim)).unwrap());
    let [keys, cache] = kept.map(|x| gpu.upload(&halves(&x)).unwrap());
    let gates = gpu.upload(&values(11, tokens * 2 * width, 3.0)).unwrap();
    let layout = HeadsIn {
        stride: 2 * grouped.dim,
        offset: grouped.dim,
        heads: grouped.queries,
    };
    // Every block a token sees while they fit, else the last of them, a slot past its picks left unwritten.
    let picks_of = |token: usize, budget: usize| -> Vec<u32> {
        let seen = (start + token + 1) / ratio;
        let picks = seen.saturating_sub(budget)..seen;
        let mut picks: Vec<u32> = picks.map(|block| u32::try_from(block).unwrap()).collect();
        picks.resize(budget, u32::MAX);
        picks
    };
    let lists = budget.map(|budget| {
        let lists: Vec<u32> = (0..tokens).flat_map(|t| picks_of(t, budget)).collect();
        (gpu.upload(&lists).unwrap(), budget)
    });
    let blocks = |tokens: std::ops::Range<usize>| {
        (lists.as_ref()).map(|(list, budget)| Picks::Blocks {
            list: list.slice(tokens.start * budget..tokens.end * budget),
            counts: None,
            ratio,
        })
    };
    for stored in [
        Stored::Halves([&keys, &cache]),
        Stored::Bytes([&packed[0], &packed[1]]),
    ] {
        for gated in [false, true] {
            let what = format!("{group} heads, {tokens} tokens after {start} rows, gated: {gated}");
            let own_gates = |tokens: std::ops::Range<usize>| {
                gates.slice(tokens.start * 2 * width..tokens.end * 2 * width)
            };
            let all = own_gates(0..tokens);
            let every_gate = gated.then_some(Gates { rows: &all, layout });
            let (every, picks) = (queries.slice(..), blocks(0..tokens));
            let plain = Forms::int8(Rounding::Plain);
            let together = kernels
                .attend_each(
                    &every,
                    stored,
                    grouped,
                    start,
                    every_gate,
                    picks.as_ref(),
                    plain,
                )
                .unwrap();
            let got = gpu.download(together.tokens().floats().unwrap()).unwrap();
            for token in 0..tokens {
                let (at, own) = (start + token, token * width..(token + 1) * width);
                // A token that sees no more blocks than it may pick attends over every row.
                let picks = blocks(token..token + 1)
                    .filter(|_| budget.is_some_and(|budget| (at + 1) / ratio > budget));
                let (mine, rows) = (queries.slice(own.clone()), own_gates(token..token + 1));
                let gates = gated.then_some(Gates {
                    rows: &rows,
                    layout,
                });
                let alone = kernels
                    .attend(
                        &mine,
                        stored,
                        grouped,
                        at,
                        gates,
                        picks.as_ref(),
                        Forms::FLOATS,
                    )
                    .unwrap();
                let alone = gpu.download(&alone.into_floats()).unwrap();
                assert!(got[own] == alone, "token {token} of {what}");
            }
            if let Written::Rounded(floats, rows) = &together {
                let want = gpu.rounded_to_int8(floats, width).unwrap();
                assert!(
                    gpu.download(rows).unwrap() == gpu.download(&want).unwrap(),
                    "int8 rows of {what}"
                );
            }
        }
    }
}

/// A cluster of blocks gives a few tokens the bits, and the int8 rows, of blocks that leave their parts to a merge:
/// tokens of one part and of several, over every row and over blocks they pick, gated and not, over rows in f16 and in
/// 8 bits.
#[test]
fn a_cluster_merges_the_parts_that_its_blocks_hold() {
    let Some(gpu) = own_blackwell() else { return };
    let kernels = AttentionKernels::new(gpu).unwrap();
    let alone = |run| Split::Alone { splits: 4, run };
    // Query heads a key head, rows before the pass, its tokens and the rows of a block they pick.
    for (group, start, tokens, split, ratio) in [
        (8, 5, 3, alone(1), None),
        (12, 30, 5, alone(2), None),
        (20, 1500, 2, alone(1), Some(4)),
        (16, 287, 1, Split::Parts(96), None),
        (3, 1500, 4, Split::Parts(64), Some(4)),
    ] {
        let grouped = Heads {
            queries: 2 * group,
            keys: 2,
            dim: 256,
        };
        let (width, rows) = (grouped.queries * grouped.dim, start + tokens);
        let queries = gpu.upload(&halves(&values(8, tokens * width, 3.0)));
        let queries = queries.unwrap();
        let queries = queries.slice(..);
        let kept = [9, 10].map(|seed| values(seed, rows * grouped.keys * grouped.dim, 1.0));
        let packed = kept
            .each_ref()
            .map(|x| gpu.upload(&in_bytes(x, 256)).unwrap());
        let [keys, cache] = kept.map(|x| gpu.upload(&halves(&x)).unwrap());
        let gates = gpu.upload(&values(11, tokens * width, 3.0)).unwrap();
        let gates = gates.slice(..);
        let layout = HeadsIn::packed(grouped.queries, grouped.dim);
        let gates = Gates {
            rows: &gates,
            layout,
        };
        let lists = ratio.map(|ratio| (lists_of(gpu, tokens, start, ratio), ratio));
        let picks = lists.as_ref().map(|((list, counts), ratio)| Picks::Blocks {
            list: list.slice(..),
            counts: Some(counts),
            ratio: *ratio,
        });
        for stored in [
            Stored::Halves([&keys, &cache]),
            Stored::Bytes([&packed[0], &packed[1]]),
        ] {
            for (gates, reads) in [
                (None, Forms::HALVES),
                (Some(gates), Forms::FLOATS),
                (Some(gates), Forms::int8(Rounding::Plain)),
            ] {
                let both = (&queries, stored);
                let pass = Pass::new(both, grouped, start, gates, split, picks.as_ref(), reads);
                let by = kernels.together(&pass).expect("parts that a cluster holds");
                let read = |out: Written| match out {
                    Written::Halves(halves) => {
                        let halves = gpu.download(&halves).unwrap();
                        (halves.into_iter().map(f16::to_f32).collect(), Vec::new())
                    }
                    Written::Floats(floats) => (gpu.download(&floats).unwrap(), Vec::new()),
                    Written::Rounded(floats, rows) => {
                        (gpu.download(&floats).unwrap(), gpu.download(&rows).unwrap())
                    }
                };
                let apart = read(kernels.attend_apart(&pass).unwrap());
                let together = read(kernels.attend_together(&pass, by).unwrap());
                assert!(
                    together == apart,
                    "{group} heads a key head, {tokens} tokens after {start} rows, {reads:?}"
                );
            }
        }
    }
}

/// A head split in more parts than a block of the merge has threads.
#[test]
fn more_parts_than_threads_merge_as_the_host() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 1, 8300, Some(32), Over::All);
    }
}

/// Queries in registers give the host's outputs where blocks are part full and a token's queries lie
/// in two blocks or more, over every row and over a mask.
#[test]
fn queries_in_registers_attend_as_the_host() {
    for kernels in HELD.each().filter(|kernels| kernels.attend_held.is_some()) {
        for (group, tokens) in [(1, 70), (8, 9), (12, 13), (70, 2)] {
            attends_in_groups(kernels, group, tokens, 45, None, Over::All);
            attends_in_groups(kernels, group, tokens, 45, None, Over::Masked);
        }
    }
}

/// Whether `tokens` tokens attend over every row of `stored` with their queries in registers.
fn in_registers(kernels: &AttentionKernels, stored: Stored, heads: Heads, tokens: usize) -> bool {
    let every = Picks::found(None, tokens, tokens);
    let blocks = [heads.blocks(tokens, None), 1];
    let (_, chosen, _) = kernels.attention(stored, heads, &every, false, blocks);
    let held = kernels.attend_held.as_ref();
    held.is_some_and(|held| held.kernels.iter().any(|held| std::ptr::eq(held, chosen)))
}

/// A pass of blocks enough for the queries in registers gives the bits of the same tokens eight at a
/// time, whose queries lie in shared memory: the kernel is chosen by its speed alone.
#[test]
fn long_passes_give_the_bits_of_short_ones() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let grouped = Heads {
            queries: 16,
            keys: 2,
            dim: 256,
        };
        let past = (kernels.attend_held.as_ref()).map_or(1, |held| held.past[1][1]);
        let width = grouped.queries * grouped.dim;
        // Eight tokens' queries fill a block of each key head.
        let tokens = 8 * (past * gpu.multiprocessors() as usize / grouped.keys + 1);
        let queries = gpu
            .upload(&halves(&values(8, tokens * width, 3.0)))
            .unwrap();
        let rows = [9, 10].map(|seed| values(seed, tokens * grouped.keys * grouped.dim, 1.0));
        let packed = rows
            .each_ref()
            .map(|x| gpu.upload(&in_bytes(x, grouped.dim)).unwrap());
        let [keys, cache] = rows.map(|x| gpu.upload(&halves(&x)).unwrap());
        for stored in [
            Stored::Halves([&keys, &cache]),
            Stored::Bytes([&packed[0], &packed[1]]),
        ] {
            let has = kernels.attend_held.is_some();
            assert_eq!(in_registers(kernels, stored, grouped, tokens), has);
            assert!(!in_registers(kernels, stored, grouped, 8));
            let attended = |first: usize, count: usize| {
                let own = queries.slice(first * width..(first + count) * width);
                let out = kernels.attend_split(
                    (&own, stored),
                    grouped,
                    first,
                    None,
                    Split::Whole,
                    None,
                    Forms::FLOATS,
                );
                gpu.download(&out.unwrap().into_floats()).unwrap()
            };
            let short = (0..tokens).step_by(8).flat_map(|first| attended(first, 8));
            assert!(
                attended(0, tokens) == short.collect::<Vec<_>>(),
                "{tokens} tokens at once"
            );
        }
    }
}

/// Any number of query heads share a key head: one, so that a block's queries are of more tokens than
/// a mask's word holds, numbers that leave a token's queries in two blocks, and more than a block
/// holds.
#[test]
fn any_number_of_query_heads_share_a_key_head() {
    for kernels in KERNELS.each() {
        for (group, tokens) in [(1, 70), (3, 23), (12, 13), (70, 2)] {
            attends_in_groups(kernels, group, tokens, 45, Some(64), Over::All);
            attends_in_groups(kernels, group, tokens, 130, None, Over::Masked);
        }
        attends_in_groups(kernels, 12, 1, 603, Some(96), Over::Gathered(4));
    }
}
