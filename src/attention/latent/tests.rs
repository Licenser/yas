use super::{
    LATENT, LATENT_KEY, LatentKernels, LatentKeys, LatentQueries, OwnKeys, TURNED, attend,
};
use crate::attention::Picks;
use crate::attention::per_head::{HeadOrder, HeadProducts};
use crate::fixture::{assert_close, values};
use crate::gpu::{Each, Forms, Gpu};
use crate::ops::sigmoid;
use crate::products::Written;
use crate::quant::Rounding;
use crate::tokens::{Position, TokenCount};
use half::f16;
use std::sync::LazyLock;

static KERNELS: LazyLock<Each<LatentKernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| LatentKernels::new(gpu).unwrap()));

const HEADS: usize = 64;
const SCALE: f32 = 1.0 / 16.0;

/// Tokens from a position on, and the keys they attend over.
#[derive(Clone, Copy, Debug)]
struct Case {
    tokens: usize,
    start: usize,
    /// Whether they attend over those of the first run.
    first: bool,
    /// The blocks a token picks at most, of `ratio` rows each.
    picks: Option<usize>,
    ratio: usize,
    /// The ring and the reach of the keys of their own run, and whether the tokens' own lie behind the ring.
    own: Option<[usize; 2]>,
    behind: bool,
    sinks: bool,
    /// The row from which on each token sees all up to its own, beside what the list they share names before it.
    together: Option<usize>,
}

/// A token over the first run's key of itself.
const ONE: Case = Case {
    tokens: 1,
    start: 0,
    first: true,
    picks: None,
    ratio: 1,
    own: None,
    behind: true,
    sinks: false,
    together: None,
};

impl Case {
    /// The blocks that token `t` picks: of single rows among those up to its own, of several rows before its own block.
    fn blocks(&self, t: usize) -> Vec<usize> {
        let seen = match self.together {
            Some(first) => first / self.ratio,
            None => (self.start + t + usize::from(self.ratio == 1)) / self.ratio,
        };
        let count = self.picks.map_or(seen, |picks| picks.min(seen));
        (0..count).map(|i| i * seen / count).collect()
    }

    /// The rows of the first run that token `t` attends over.
    fn listed(&self, t: usize) -> Vec<usize> {
        let last = self.start + t;
        if !self.first {
            return Vec::new();
        }
        let blocks = self.blocks(t).into_iter();
        let rows = blocks.flat_map(|block| block * self.ratio..(block + 1) * self.ratio);
        let own = match self.together {
            Some(first) => first,
            None if self.ratio > 1 => last / self.ratio * self.ratio,
            None => last + 1,
        };
        rows.chain(own..=last).collect()
    }

    /// The score of each head's sink, one that takes no weight where they have none.
    fn sinks(&self, seed: u64) -> Vec<f32> {
        if self.sinks {
            values(seed, HEADS, 3.0)
        } else {
            vec![f32::NEG_INFINITY; HEADS]
        }
    }

    /// The positions of the keys of its own run that token `t` attends over.
    fn reached(&self, t: usize) -> std::ops::Range<usize> {
        let end = self.start + t + 1;
        let [_, reach] = self.own.unwrap_or_default();
        end - reach.min(end)..end
    }

    /// The values the host gives for its tokens, whose heads have these `latents` and `turned` parts, over the keys
    /// `first` of the first run and those `later` of its own.
    fn wanted(
        &self,
        [latents, turned]: [&[f32]; 2],
        first: &[f32],
        later: &[f32],
        sinks: &[f32],
    ) -> Vec<f32> {
        let row = |rows: &[f32], i: usize| rows[i * LATENT_KEY..][..LATENT_KEY].to_vec();
        let mut want = Vec::new();
        for t in 0..self.tokens {
            let head = |h: usize| {
                let at = t * HEADS + h;
                let latent = &latents[at * LATENT..][..LATENT];
                [latent, &turned[at * TURNED..][..TURNED]].concat()
            };
            let query: Vec<f32> = (0..HEADS).flat_map(head).collect();
            let listed = self.listed(t).into_iter().map(|i| row(first, i));
            let reached = self.own.map_or(0..0, |_| self.reached(t));
            let seen: Vec<Vec<f32>> = listed.chain(reached.map(|i| row(later, i))).collect();
            let seen: Vec<&[f32]> = seen.iter().map(Vec::as_slice).collect();
            let mut out = vec![0.0; HEADS * LATENT];
            attend(&query, &seen, sinks, SCALE, &mut out);
            want.extend(out);
        }
        want
    }

    /// The ring of the keys before its tokens, and theirs in it or behind it, of those that `later` has for each position,
    /// with the ring's length and the reach.
    fn own_keys(&self, later: &[f16]) -> Option<(Vec<f16>, TokenCount, TokenCount)> {
        let [ring, reach] = self.own?;
        let mut rows = vec![f16::ZERO; (ring + self.tokens) * LATENT_KEY];
        for p in self.start.saturating_sub(ring)..self.start + self.tokens {
            let slot = if p < self.start || !self.behind {
                p % ring
            } else {
                ring + p - self.start
            };
            let from = &later[p * LATENT_KEY..][..LATENT_KEY];
            rows[slot * LATENT_KEY..][..LATENT_KEY].copy_from_slice(from);
        }
        Some((rows, TokenCount::of(ring), TokenCount::of(reach)))
    }
}

/// `x` through f16, as the kernels hold keys.
fn halves(x: &[f32]) -> (Vec<f16>, Vec<f32>) {
    let halves: Vec<f16> = x.iter().copied().map(f16::from_f32).collect();
    let floats = halves.iter().map(|v| v.to_f32()).collect();
    (halves, floats)
}

/// The rows of a head's values in `packed`, a token's heads one after another, put in `order`.
fn ordered(packed: &[f32], tokens: usize, order: HeadOrder) -> Vec<f32> {
    let [head_stride, token_stride] = order.strides(HEADS, tokens);
    let mut rows = vec![0.0; packed.len()];
    for (i, row) in packed.chunks(LATENT).enumerate() {
        let at = i % HEADS * head_stride + i / HEADS * token_stride;
        rows[at * LATENT..][..LATENT].copy_from_slice(row);
    }
    rows
}

fn floats(gpu: &Gpu, written: &Written) -> Vec<f32> {
    match written {
        Written::Floats(floats) | Written::Rounded(floats, _) => gpu.download(floats).unwrap(),
        Written::Halves(halves) => {
            let halves = gpu.download(halves).unwrap();
            halves.iter().map(|v| v.to_f32()).collect()
        }
    }
}

/// Tokens over all keys, over picked rows and blocks, over a window, and with the keys of a later run beside the first's.
fn cases() -> [Case; 13] {
    let case = |tokens, start, picks, own| Case {
        tokens,
        start,
        picks,
        own,
        ..ONE
    };
    let blocks = |tokens, start, picks| Case {
        ratio: 4,
        sinks: true,
        ..case(tokens, start, Some(picks), None)
    };
    let window = |tokens, start, own, behind| Case {
        first: false,
        sinks: true,
        behind,
        ..case(tokens, start, None, Some(own))
    };
    let drafts = |tokens, start, picks, first| Case {
        together: Some(first),
        ..blocks(tokens, start, picks)
    };
    [
        ONE,
        case(3, 100, None, None),
        case(2, 150, Some(70), None),
        case(5, 60, Some(64), None),
        case(1, 200, Some(130), Some([40, 32])),
        case(40, 7, None, Some([15, 16])),
        blocks(5, 157, 17),
        blocks(9, 2, 8),
        window(3, 100, [80, 70], false),
        window(40, 7, [15, 16], true),
        window(2, 0, [80, 70], false),
        drafts(7, 158, 17, 156),
        drafts(7, 160, 17, 156),
    ]
}

/// Every kernel's heads are the host's: over all keys, over picked rows and blocks, over a window, and with the keys of a
/// later run beside the first's, with sinks and without, whole and in parts, whose merge writes the int8 rows that rounding
/// the heads gives.
#[test]
fn heads_attend_over_shared_latents_as_on_the_host() {
    for kernels in KERNELS.each() {
        assert!(kernels.takes(HEADS).is_ok() && kernels.takes(HEADS + 1).is_err());
    }
    for (seed, case) in (0..).zip(cases()) {
        let Case { tokens, start, .. } = case;
        let end = start + tokens;
        let latents = values(3 * seed, tokens * HEADS * LATENT, 1.5);
        let turned = values(3 * seed + 1, tokens * HEADS * TURNED, 1.5);
        let keys = values(3 * seed + 2, 2 * end * LATENT_KEY, 1.5);
        let (halved, keys) = halves(&keys);
        let (first, later) = keys.split_at(end * LATENT_KEY);
        let sinks = case.sinks(seed);
        let want = case.wanted([&latents, &turned], first, later, &sinks);
        let lists = case.picks.map(|slots| {
            let listed = case.together.map_or(tokens, |_| 1);
            let lists = (0..listed).flat_map(|t| {
                let mut list = case.blocks(t);
                list.resize(slots, 0);
                list
            });
            lists
                .map(|row| u32::try_from(row).unwrap())
                .collect::<Vec<u32>>()
        });
        let own = case.own_keys(&halved[end * LATENT_KEY..]);
        for kernels in KERNELS.each() {
            let gpu = kernels.gpu;
            let turned = gpu.upload(&turned).unwrap();
            let sinks = case.sinks.then(|| gpu.upload(&sinks).unwrap());
            let rows = gpu.upload(&halved[..end * LATENT_KEY]).unwrap();
            let rows = rows.slice(..);
            let lists = lists.as_ref().map(|lists| gpu.upload(lists).unwrap());
            let picked = lists.as_ref().map(|lists| Picks::Blocks {
                list: lists.slice(..),
                counts: None,
                ratio: case.ratio,
            });
            let own = (own.as_ref())
                .map(|(rows, ring, reach)| (gpu.upload(rows).unwrap(), *ring, *reach));
            let own_rows = own.as_ref().map(|(rows, ..)| rows.slice(..));
            let own = own.as_ref().zip(own_rows.as_ref());
            let keys = LatentKeys {
                rows: case.first.then_some(&rows),
                picked: picked.as_ref(),
                together: case.together.map(Position::after),
                own: own.map(|(&(_, ring, reach), rows)| OwnKeys {
                    rows,
                    ring,
                    reach,
                    behind: case.behind,
                }),
            };
            let forms = [&kernels.kernels.many, &kernels.kernels.few];
            let ways = [
                (0, None, Forms::FLOATS),
                (1, None, Forms::HALVES),
                (0, Some(64), Forms::int8(Rounding::Plain)),
                (1, Some(64), Forms::HALVES),
            ];
            for (form, part, reads) in ways {
                let order = [HeadOrder::ByToken, HeadOrder::ByHead][form];
                let latents = gpu.upload(&ordered(&latents, tokens, order)).unwrap();
                let queries = LatentQueries {
                    latents: &latents,
                    order,
                    turned: &turned,
                    sinks: sinks.as_deref(),
                };
                let at = Position(u32::try_from(start).unwrap());
                let got =
                    kernels.attend_in(forms[form], part, queries, &keys, HEADS, at, SCALE, reads);
                let got = got.unwrap();
                assert_eq!(matches!(got, Written::Rounded(..)), reads.plain());
                if let Written::Rounded(floats, rows) = &got {
                    let want = gpu.rounded_to_int8(floats, LATENT).unwrap();
                    let [rows, want] = [rows, &want].map(|rows| gpu.download(rows).unwrap());
                    assert!(rows == want, "int8 rows of {case:?}");
                }
                let got = floats(gpu, &got);
                assert_close(
                    &got,
                    &want,
                    4e-3,
                    &format!("{case:?} in {part:?}, form {form}"),
                );
            }
        }
    }
}

/// The gates find each head's values in either order of the rows.
#[test]
fn gates_open_each_heads_values_in_either_order() {
    const TOKENS: usize = 3;
    let packed = values(90, TOKENS * HEADS * LATENT, 1.5);
    let gates = values(91, packed.len(), 6.0);
    let open = |(value, gate): (&f32, &f32)| value * sigmoid(*gate);
    let want: Vec<f32> = packed.iter().zip(&gates).map(open).collect();
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let gates = gpu.upload(&gates).unwrap();
        for order in [HeadOrder::ByToken, HeadOrder::ByHead] {
            let rows = gpu.upload(&ordered(&packed, TOKENS, order)).unwrap();
            let products = HeadProducts { rows, order };
            let got = kernels.gate(&products, &gates, HEADS, TOKENS).unwrap();
            let got = gpu.download(&got).unwrap();
            assert_close(&got, &want, 1e-6, &format!("{order:?}"));
        }
    }
}
