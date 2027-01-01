//! The operations that [`Alone`](super::Alone) times, and what they read and write.

use crate::attention::{AttentionKernels, Heads, Stored};
use crate::delta::{
    Delta, DeltaRules, DeltaSizes, DeltaState, DeltaWeights, OutputGate, Projected,
};
use crate::gpu::{
    Buffer, Bytes, FEW_TOKENS, Forms, Gpu, GpuError, GpuMatrix, Launched, Roundings, Slice,
    TokenPicks, int8_row_bytes,
};
use crate::index::{Exact, IndexHeads, IndexKernels, Seen};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::nemochonk::streams::{Read, TokenStreams, Write};
use crate::quant::WeightType;
use crate::quant::exl3::Bits;
use crate::quant::fixture::{drawn, drawn_stq};
use crate::quant::stq::Rate;
use crate::rows::RowKernels;
use crate::sequence::{Parts, STEP, Sequence, Walk};
use crate::tokens::{Position, TokenCount};
use half::f16;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;
use std::iter::repeat_with;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Something that a layer has a card do.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum Operation {
    /// The products of a matrix with tokens, its columns split as a model's are.
    Product {
        #[serde(rename = "type")]
        kind: NumberFormat,
        rows: usize,
        columns: usize,
        tokens: usize,
    },
    /// The products of as many experts' matrices with the tokens of a prompt, each of which picks `picks` of them.
    Experts {
        #[serde(rename = "type")]
        kind: NumberFormat,
        rows: usize,
        columns: usize,
        experts: usize,
        picks: usize,
        tokens: usize,
    },
    /// The products of the matrices that a few tokens pick on the card, `picks` each: the first ones of their experts, two
    /// matrices to a pick, or the last ones.
    Picks {
        #[serde(rename = "type")]
        kind: NumberFormat,
        rows: usize,
        columns: usize,
        picks: usize,
        first: bool,
        tokens: usize,
    },
    /// The likeliest of so many tokens after each token.
    LikeliestToken { vocabulary: usize, tokens: usize },
    /// The scores of an index's keys by tokens' heads, on the tensor cores where f16 holds them and there is a kernel.
    IndexScores {
        heads: usize,
        columns: usize,
        keys: usize,
        in_f16: bool,
        tokens: usize,
    },
    /// The best `picks` of those that each token sees.
    // TODO: time them from scores in f16 too, as `IndexKernels::best` takes them for keys that f16 does not hold.
    IndexPicks {
        keys: usize,
        picks: usize,
        tokens: usize,
    },
    /// A delta net's walk over tokens.
    DeltaNet { net: Net, tokens: usize },
    /// Attention of tokens over the rows before them.
    Attention {
        queries: usize,
        key_heads: usize,
        rows: usize,
        tokens: usize,
    },
    /// A write to tokens' residual streams and `reads` reads after it, of a layer whose weights are the same for each.
    StreamWrite {
        streams: usize,
        columns: usize,
        reads: usize,
        tokens: usize,
    },
}

/// The delta nets that yas has kernels for in models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Net {
    /// A token updates its matrices once.
    #[serde(rename = "Qwen4")]
    Qwen4,
    /// Three times.
    #[serde(rename = "Mistral 5")]
    Mistral5,
}

impl Net {
    fn sizes(self) -> (DeltaSizes, DeltaRules) {
        let sizes = DeltaSizes {
            key_dim: 128,
            value_dim: 128,
            key_heads: 16,
            value_heads: 32,
            updates: 1,
            taps: 4,
        };
        let rules = DeltaRules {
            gate: OutputGate::Last,
            key_eps: 1e-6,
            eps: 1e-6,
            least_decay: f32::NEG_INFINITY,
        };
        match self {
            Self::Qwen4 => (sizes, rules),
            Self::Mistral5 => (
                DeltaSizes {
                    value_dim: 64,
                    key_heads: 32,
                    updates: 3,
                    ..sizes
                },
                DeltaRules {
                    gate: OutputGate::First,
                    least_decay: -0.5,
                    ..rules
                },
            ),
        }
    }
}

/// The types that most files hold their matrices in, whose times are of use first.
const FIRST: [NumberFormat; 12] = [
    NumberFormat::Q4_K,
    NumberFormat::Q8_0,
    NumberFormat::MXFP8,
    NumberFormat::MXFP4,
    NumberFormat::BF16,
    NumberFormat::Q6_K,
    NumberFormat::Q5_K,
    NumberFormat::IQ4_XS,
    NumberFormat::S3_K,
    NumberFormat::S8_K,
    NumberFormat::IQ2_XXS,
    NumberFormat::T4_K,
];

/// The types whose matrices are multiplied as floats, among which no token picks on the card.
const AS_FLOATS: [NumberFormat; 5] = [
    NumberFormat::F32,
    NumberFormat::F16,
    NumberFormat::BF16,
    NumberFormat::MXFP8,
    NumberFormat::HC8,
];

/// The rates of STQ timed, by their words a tile.
const RATES: [u8; 6] = [32, 48, 24, 40, 56, 64];

/// The bits of two weights in EXL3 timed.
const BITS: [u8; 6] = [12, 8, 6, 4, 10, 16];

/// Every type of weights, those of most files first.
fn kinds() -> Vec<NumberFormat> {
    let mut kinds = FIRST.to_vec();
    kinds.extend(
        RATES
            .into_iter()
            .filter_map(Rate::new)
            .map(NumberFormat::STQ),
    );
    kinds.extend(
        BITS.into_iter()
            .filter_map(Bits::new)
            .map(NumberFormat::EXL3),
    );
    let all = WeightType::ALL.iter().map(|kind| kind.format());
    kinds.extend(all.filter(|kind| !FIRST.contains(kind)));
    kinds
}

/// Experts of a layer in the operations, and those that a token picks.
const EXPERTS: usize = 64;
const PICKS: usize = 8;

impl Operation {
    /// All that are timed, those of most use first.
    #[must_use]
    pub fn all() -> Vec<Self> {
        let mut all = Self::without_weights();
        for kind in kinds() {
            all.extend(Self::products_in(kind));
            all.extend(Self::experts_in(kind));
        }
        all
    }

    /// A few small ones, one of each kind of operation and of each way to hold weights.
    ///
    /// # Panics
    ///
    /// When no tile in STQ takes 32 words, or no two weights in EXL3 take 12 bits.
    #[cfg(test)]
    pub fn small() -> Vec<Self> {
        let stq = NumberFormat::STQ(Rate::new(32).expect("a rate"));
        let exl3 = NumberFormat::EXL3(Bits::new(12).expect("bits of two weights"));
        let kinds = [
            NumberFormat::Q4_K,
            NumberFormat::Q5_K,
            NumberFormat::MXFP8,
            NumberFormat::MXFP4,
            NumberFormat::BF16,
            stq,
            exl3,
        ];
        let mut all = Vec::new();
        for kind in kinds {
            let (rows, columns) = (256, 512);
            all.extend([1, 4, 200].map(|tokens| Self::Product {
                kind,
                rows,
                columns,
                tokens,
            }));
            all.push(Self::Experts {
                kind,
                rows,
                columns,
                experts: 8,
                picks: 4,
                tokens: 100,
            });
            if !AS_FLOATS.contains(&kind) {
                all.extend([false, true].map(|first| Self::Picks {
                    kind,
                    rows,
                    columns,
                    picks: 4,
                    first,
                    tokens: 2,
                }));
            }
        }
        all.extend([true, false].map(|in_f16| Self::IndexScores {
            heads: 4,
            columns: 128,
            keys: 300,
            in_f16,
            tokens: 40,
        }));
        all.extend([
            // Few rows, so that its columns are split.
            Self::Product {
                kind: NumberFormat::Q4_K,
                rows: 64,
                columns: 8192,
                tokens: 40,
            },
            Self::LikeliestToken {
                vocabulary: 50_000,
                tokens: 2,
            },
            Self::IndexPicks {
                keys: 3000,
                picks: 100,
                tokens: 2,
            },
            Self::DeltaNet {
                net: Net::Qwen4,
                tokens: 70,
            },
            Self::DeltaNet {
                net: Net::Mistral5,
                tokens: 2,
            },
            Self::Attention {
                queries: 8,
                key_heads: 2,
                rows: 300,
                tokens: 2,
            },
            Self::StreamWrite {
                streams: 4,
                columns: 2048,
                reads: 1,
                tokens: 2,
            },
        ]);
        all
    }

    /// Those that read no matrices of a type.
    fn without_weights() -> Vec<Self> {
        let mut all = Vec::new();
        all.extend([1, 2, 4].map(|tokens| Self::LikeliestToken {
            vocabulary: 151_936,
            tokens,
        }));
        for net in [Net::Qwen4, Net::Mistral5] {
            all.extend(
                [1, 2, 4, 8, 32, 128, 512, 2048].map(|tokens| Self::DeltaNet { net, tokens }),
            );
        }
        for (streams, reads) in [(4, 1), (4, 2)] {
            all.extend([1, 2, 4, 8, 512].map(|tokens| Self::StreamWrite {
                streams,
                columns: 4096,
                reads,
                tokens,
            }));
        }
        for rows in [1024, 16_384] {
            all.extend([1, 4, 32, 512].map(|tokens| Self::Attention {
                queries: 32,
                key_heads: 4,
                rows,
                tokens,
            }));
        }
        for keys in [4096, 32_768] {
            for in_f16 in [true, false] {
                all.extend([1, 4, 32, 256].map(|tokens| Self::IndexScores {
                    heads: 64,
                    columns: 128,
                    keys,
                    in_f16,
                    tokens,
                }));
            }
            all.extend([1, 4, 32, 256].map(|tokens| Self::IndexPicks {
                keys,
                picks: 2048,
                tokens,
            }));
        }
        all
    }

    /// The products of matrices of `kind`, as square as those of an attention, as wide as those that read several
    /// streams, and of as many rows as a vocabulary has.
    fn products_in(kind: NumberFormat) -> impl Iterator<Item = Self> {
        let shapes: [(usize, usize, &[usize]); 3] = [
            (2048, 2048, &[1, 2, 4, 8, 12, 16, 24, 32, 128, 512, 2048]),
            (256, 8192, &[1, 2, 4, 8, 12, 16, 24, 32, 128, 512, 2048]),
            (16_384, 2048, &[1, 2, 4, 8]),
        ];
        shapes.into_iter().flat_map(move |(rows, columns, tokens)| {
            tokens.iter().map(move |&tokens| Self::Product {
                kind,
                rows,
                columns,
                tokens,
            })
        })
    }

    /// The products of experts of `kind`: their first matrices, then their last.
    fn experts_in(kind: NumberFormat) -> impl Iterator<Item = Self> {
        [(512, 2048, true), (2048, 512, false)]
            .into_iter()
            .flat_map(move |(rows, columns, first)| {
                let few = if AS_FLOATS.contains(&kind) {
                    &[][..]
                } else {
                    &[1, 2, 4, 8]
                };
                let picks = few.iter().map(move |&tokens| Self::Picks {
                    kind,
                    rows,
                    columns,
                    picks: PICKS,
                    first,
                    tokens,
                });
                let experts = [16, 64, 256, 1024].map(|tokens| Self::Experts {
                    kind,
                    rows,
                    columns,
                    experts: EXPERTS,
                    picks: PICKS,
                    tokens,
                });
                picks.chain(experts)
            })
    }

    /// The bytes of weights that its tokens go over, once for each token.
    pub(super) fn weights(self) -> Bytes {
        let (kind, [rows, columns], matrices) = match self {
            Self::Product {
                kind,
                rows,
                columns,
                tokens,
            } => (kind, [rows, columns], tokens),
            Self::Experts {
                kind,
                rows,
                columns,
                picks,
                tokens,
                ..
            } => (kind, [rows, columns], picks * tokens),
            Self::Picks {
                kind,
                rows,
                columns,
                picks,
                first,
                tokens,
            } => {
                let runs = if first { 2 } else { 1 };
                (kind, [rows, columns], runs * picks * tokens)
            }
            _ => return Bytes(0),
        };
        let layout = kind.layout();
        Bytes(rows * columns / layout.block * layout.bytes * matrices)
    }

    /// What it reads, drawn at random: the same each time.
    pub(super) fn drawn(self) -> Drawn {
        let rng = &mut StdRng::seed_from_u64(0);
        let mut matrix = None;
        let floats = match self {
            Self::Product {
                kind,
                rows,
                columns,
                tokens,
            }
            | Self::Experts {
                kind,
                rows,
                columns,
                tokens,
                ..
            }
            | Self::Picks {
                kind,
                rows,
                columns,
                tokens,
                ..
            } => {
                matrix = Some(DrawnMatrix::new(kind, [rows, columns], rng));
                vec![within(tokens * columns, 1.0, rng)]
            }
            Self::LikeliestToken { vocabulary, tokens } => {
                vec![within(tokens * vocabulary, 10.0, rng)]
            }
            Self::IndexScores {
                heads,
                columns,
                keys,
                tokens,
                ..
            } => {
                let halves = |len, rng: &mut StdRng| -> Vec<f32> {
                    let of_64 = repeat_with(|| f32::from(rng.random_range(-128_i16..128)) / 64.0);
                    of_64.take(len).collect()
                };
                let (queries, rows) = (
                    halves(tokens * heads * columns, rng),
                    halves(keys * columns, rng),
                );
                vec![queries, within(tokens * heads, 1.0, rng), rows]
            }
            Self::IndexPicks { keys, tokens, .. } => vec![within(tokens * keys, 1.0, rng)],
            Self::DeltaNet { net, tokens } => {
                let (sizes, rules) = net.sizes();
                let heads = sizes.value_heads;
                let norms = match rules.gate {
                    OutputGate::Last => sizes.value_dim,
                    OutputGate::First => sizes.output(),
                };
                let below = |v: &mut f32| *v = -v.abs() - 0.1;
                let mut rates = within(heads, 2.0, rng);
                rates.iter_mut().for_each(below);
                vec![
                    within(sizes.channels() * sizes.taps, 0.5, rng),
                    within(heads, 1.0, rng),
                    rates,
                    vec![1.0; norms],
                    within(tokens * sizes.projected(), 2.0, rng),
                    within(tokens * sizes.gates(), 4.0, rng),
                ]
            }
            Self::Attention {
                queries,
                key_heads,
                rows,
                tokens,
            } => {
                let stored = (rows + tokens) * key_heads * HEAD;
                vec![
                    within(tokens * queries * HEAD, 3.0, rng),
                    within(stored, 1.0, rng),
                    within(stored, 1.0, rng),
                ]
            }
            Self::StreamWrite {
                streams,
                columns,
                tokens,
                ..
            } => {
                // As much of each stream and of the update, so that no run makes the streams larger.
                let even = 1.0 / f32::from(u8::try_from(streams + 1).expect("few streams"));
                vec![
                    within(tokens * streams * columns, 1.0, rng),
                    within(tokens * columns, 1.0, rng),
                    vec![even; streams * (streams + 1)],
                    vec![even; streams],
                    vec![1.0; columns],
                ]
            }
        };
        Drawn {
            operation: self,
            matrix,
            floats,
        }
    }
}

/// The width of an attention's heads.
const HEAD: usize = 256;

/// `len` floats drawn evenly from `-bound..bound`.
fn within(len: usize, bound: f32, rng: &mut StdRng) -> Vec<f32> {
    let drawn = repeat_with(|| rng.random_range(-bound..bound));
    drawn.take(len).collect()
}

/// The most rows of a matrix that are drawn; those after them repeat them, as a product takes as long for any values.
const DRAWN_ROWS: usize = 1024;

/// A matrix as a file holds it.
struct DrawnMatrix {
    kind: NumberFormat,
    shape: [usize; 2],
    /// Its blocks, or the tiles and scales of one in STQ or EXL3.
    bytes: [Vec<u8>; 2],
}

impl DrawnMatrix {
    fn new(kind: NumberFormat, shape @ [rows, columns]: [usize; 2], rng: &mut StdRng) -> Self {
        if let Some(code) = kind.code() {
            let bytes = drawn_stq(1.0, code, [columns, rows], rng);
            return Self { kind, shape, bytes };
        }
        let first = drawn(kind, rows.min(DRAWN_ROWS), columns, rng);
        let len = first.len() / rows.min(DRAWN_ROWS) * rows;
        let mut all = Vec::with_capacity(len);
        while all.len() < len {
            all.extend_from_slice(&first[..first.len().min(len - all.len())]);
        }
        let bytes = [all, Vec::new()];
        Self { kind, shape, bytes }
    }

    /// It in host memory.
    fn matrix(&self) -> Matrix<'_> {
        let ([rows, columns], [bytes, scales]) = (self.shape, &self.bytes);
        let matrix = match self.kind.code() {
            Some(code) => Matrix::stq(code, [columns, rows], bytes, scales),
            None => Matrix::new(self.kind, &[columns as u64, rows as u64], bytes),
        };
        matrix.expect("a matrix of whole blocks")
    }

    /// `count` of it on `gpu`, each in memory of its own.
    fn on(&self, gpu: &Gpu, count: usize) -> Result<Vec<GpuMatrix>, GpuError> {
        let matrix = self.matrix();
        repeat_with(|| gpu.matrix(&matrix)).take(count).collect()
    }
}

/// What an operation reads, in host memory.
pub(super) struct Drawn {
    operation: Operation,
    matrix: Option<DrawnMatrix>,
    floats: Vec<Vec<f32>>,
}

/// Queues an operation, and adds its results to the floats given.
pub(super) type RunOn<'g> = Box<dyn FnMut(Option<&mut Vec<f32>>) -> Result<(), GpuError> + 'g>;

/// An operation with what it reads and writes on a card.
pub(super) struct Placed<'g> {
    pub run: RunOn<'g>,
    /// A matrix whose launches take tiles of several forms, launched so.
    tiled: Option<(Launched, Rc<GpuMatrix>)>,
}

impl<'g> Placed<'g> {
    fn of(run: impl FnMut(Option<&mut Vec<f32>>) -> Result<(), GpuError> + 'g) -> Self {
        Self {
            run: Box::new(run),
            tiled: None,
        }
    }

    /// Has the forms of its tiles timed next, if it takes some.
    pub fn expect_tiles(&self, gpu: &Gpu) {
        if let Some((launched, matrix)) = &self.tiled {
            gpu.expect_tiles(*launched, matrix);
        }
    }
}

/// Adds what `on_gpu` holds to `results` where they are asked for.
fn tell(gpu: &Gpu, on_gpu: &Slice<f32>, results: Option<&mut Vec<f32>>) -> Result<(), GpuError> {
    if let Some(results) = results {
        results.extend(gpu.download(on_gpu)?);
    }
    Ok(())
}

/// How many of `rows` tokens' rows each of `experts` experts takes: the first ones the most.
pub(super) fn spans(experts: usize, rows: usize) -> Vec<(usize, usize)> {
    let weights: Vec<usize> = (0..experts).map(|expert| 10_000 / (expert + 4)).collect();
    let all: usize = weights.iter().sum();
    let mut before = 0;
    let ends = weights.iter().map(|weight| {
        before += weight;
        before * rows / all
    });
    let mut first = 0;
    ends.map(|end| {
        let span = (first, end - first);
        first = end;
        span
    })
    .collect()
}

/// As a kernel takes it.
fn small(n: usize) -> u32 {
    u32::try_from(n).expect("sizes fit in u32")
}

impl Drawn {
    /// What the products of its matrix with its tokens take on the CPU, each of `times` times.
    pub fn on_host(&self, times: usize) -> Vec<Duration> {
        let drawn = self.matrix.as_ref().expect("an operation with a matrix");
        let (matrix, x) = (drawn.matrix(), &self.floats[0]);
        let mut out = vec![0.0; x.len() / matrix.cols() * matrix.rows()];
        let run = || {
            let began = Instant::now();
            matrix.apply(x, &mut out);
            began.elapsed()
        };
        repeat_with(run).take(times).collect()
    }

    /// It on `gpu`, ready to run.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the GPU has no kernel for it, [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn placed<'g>(&self, gpu: &'g Gpu) -> Result<Placed<'g>, GpuError> {
        let mut on = Vec::new();
        for floats in &self.floats {
            on.push(gpu.upload(floats)?);
        }
        match self.operation {
            Operation::Product { tokens, .. } => self.product(gpu, on.remove(0), tokens),
            Operation::Experts {
                experts,
                picks,
                tokens,
                ..
            } => self.experts(gpu, &on[0], experts, [picks, tokens]),
            Operation::Picks {
                picks,
                first,
                tokens,
                ..
            } => self.picks(gpu, &on[0], first, [picks, tokens]),
            Operation::LikeliestToken { tokens, .. } => {
                let (kernels, mut logits) = (RowKernels::new(gpu)?, on.remove(0));
                Ok(Placed::of(move |results| {
                    let logits = &mut logits.slice_mut(..);
                    let (keys, _) = kernels.keys_and_shares(logits, tokens, None, None)?;
                    if let Some(results) = results {
                        // A key's low half names the token.
                        let tokens = gpu.download(&keys)?;
                        results.extend(tokens.iter().map(|key| f32_of(small_half(*key))));
                    }
                    Ok(())
                }))
            }
            Operation::IndexScores {
                heads,
                columns,
                keys,
                in_f16,
                tokens,
            } => {
                let kernels = IndexKernels::new(gpu)?;
                let heads = IndexHeads {
                    count: heads,
                    dim: columns,
                    scale: 0.5,
                    exact: if in_f16 { Exact::InF16 } else { Exact::InF32 },
                };
                Ok(Placed::of(move |results| {
                    let [queries, weights, rows] = &on[..] else {
                        unreachable!("drawn above")
                    };
                    let (queries, weights) = (queries.slice(..), weights.slice(..));
                    let seen = all_seen(keys, tokens);
                    let scores = kernels.scores(&queries, &weights, rows, heads, seen)?;
                    tell(gpu, &scores, results)
                }))
            }
            Operation::IndexPicks {
                keys,
                picks: most,
                tokens,
            } => {
                let kernels = IndexKernels::new(gpu)?;
                let mut picks = gpu.zeroed::<u32>(tokens * most)?;
                let mut counts = gpu.zeroed::<i32>(tokens)?;
                Ok(Placed::of(move |results| {
                    let (to, counted) = (&mut picks.slice_mut(..), &mut counts.slice_mut(..));
                    kernels.pick(&on[0], all_seen(keys, tokens), most, to, counted)?;
                    if let Some(results) = results {
                        results.extend(gpu.download(&picks)?.into_iter().map(f32_of));
                    }
                    Ok(())
                }))
            }
            Operation::DeltaNet { net, tokens } => delta_net(gpu, net, on, tokens),
            Operation::Attention {
                queries,
                key_heads,
                rows,
                ..
            } => {
                let kernels = AttentionKernels::new(gpu)?;
                let halves = on.iter().map(|x| gpu.halved(&x.slice(..), x.len()));
                let halves: Vec<Buffer<f16>> = halves.collect::<Result<_, _>>()?;
                let heads = Heads {
                    queries,
                    keys: key_heads,
                    dim: HEAD,
                };
                Ok(Placed::of(move |results| {
                    let [queries, keys, values] = &halves[..] else {
                        unreachable!("drawn above")
                    };
                    let stored = Stored::Halves([keys, values]);
                    let queries = &queries.slice(..);
                    let made =
                        kernels.attend(queries, stored, heads, rows, None, None, Forms::FLOATS)?;
                    tell(gpu, &made.into_floats(), results)
                }))
            }
            Operation::StreamWrite { reads, .. } => stream_write(gpu, on, reads),
        }
    }

    /// `count` of its matrix on `gpu`.
    fn matrices(&self, gpu: &Gpu, count: usize) -> Result<Vec<GpuMatrix>, GpuError> {
        let matrix = self.matrix.as_ref().expect("an operation with a matrix");
        matrix.on(gpu, count)
    }

    fn product<'g>(
        &self,
        gpu: &'g Gpu,
        x: Buffer<f32>,
        tokens: usize,
    ) -> Result<Placed<'g>, GpuError> {
        let mut matrix = self.matrices(gpu, 1)?.remove(0);
        matrix.split_columns(gpu);
        let matrix = Rc::new(matrix);
        let tiled = (tokens > FEW_TOKENS).then(|| (Launched::Alone, Rc::clone(&matrix)));
        let mut out = gpu.zeros(tokens * matrix.rows())?;
        let run = move |results: Option<&mut Vec<f32>>| {
            matrix.apply(gpu, &*x, &mut out)?;
            tell(gpu, &out, results)
        };
        Ok(Placed {
            tiled,
            ..Placed::of(run)
        })
    }

    fn experts<'g>(
        &self,
        gpu: &'g Gpu,
        x: &Buffer<f32>,
        experts: usize,
        [picks, tokens]: [usize; 2],
    ) -> Result<Placed<'g>, GpuError> {
        let matrices = self.matrices(gpu, experts)?;
        let matrices: Vec<Rc<GpuMatrix>> = matrices.into_iter().map(Rc::new).collect();
        let (rows, columns) = (matrices[0].rows(), matrices[0].cols());
        let form = gpu.form(&matrices.iter().map(Rc::as_ref).collect::<Vec<_>>(), tokens);
        let x = gpu.token_rows(&x.slice(..), columns, tokens, form)?;
        let picked = tokens * picks;
        let spans = spans(experts, picked);
        // 37 has no divisor in common with the counts of tokens, so an expert reads each token once a round.
        let listed: Vec<u32> = (0..picked).map(|row| small(row * 37 % tokens)).collect();
        let mut out = gpu.zeros(picked * rows)?;
        let tiled = Some((Launched::Together, Rc::clone(&matrices[0])));
        let run = move |results: Option<&mut Vec<f32>>| {
            let on: Vec<&GpuMatrix> = matrices.iter().map(Rc::as_ref).collect();
            gpu.grouped(&on, &spans, &x, Some(&listed), &mut out)?;
            tell(gpu, &out, results)
        };
        Ok(Placed {
            tiled,
            ..Placed::of(run)
        })
    }

    fn picks<'g>(
        &self,
        gpu: &'g Gpu,
        x: &Buffer<f32>,
        first: bool,
        [picks, tokens]: [usize; 2],
    ) -> Result<Placed<'g>, GpuError> {
        /// Matrices of a run that the tokens pick among.
        const AMONG: usize = 4 * PICKS;
        let runs = if first { 2 } else { 1 };
        let matrices = self.matrices(gpu, runs * AMONG)?;
        let (rows, columns) = (matrices[0].rows(), matrices[0].cols());
        let on: Vec<&GpuMatrix> = matrices.iter().collect();
        if !gpu.picks_among(&on) {
            let kind = matrices[0].format();
            return Err(GpuError::Shape(format!("picks among matrices of {kind}")));
        }
        let table = gpu.matrix_table(&on.iter().copied().map(Some).collect::<Vec<_>>())?;
        let count = tokens * picks;
        let ids = (0..count).map(|pick| small((pick / picks * 3 + pick % picks) % AMONG));
        let ids = gpu.upload(&ids.collect::<Vec<_>>())?;
        // An expert's first matrices read its token, and its last ones a row of its own.
        let per_row = if first { picks } else { 1 };
        let mut inputs = gpu.zeros(count / per_row * columns)?;
        for row in 0..count / per_row {
            let from = row % tokens * columns;
            let mut to = inputs.slice_mut(row * columns..(row + 1) * columns);
            gpu.copy_into(&x.slice(from..from + columns), &mut to)?;
        }
        let roundings = Roundings::taken_by(on.iter().copied());
        let in_stq = matrices[0].is_in_stq();
        let rounded = roundings.each(|rounding| gpu.rounded(rounding, &inputs, columns))?;
        let mut out = gpu.zeros(runs * count * rows)?;
        Ok(Placed::of(move |results| {
            let picks = TokenPicks {
                ids: &ids,
                tokens,
                per_row,
                awaited: first,
                in_order: false,
            };
            let _held = &matrices;
            if in_stq {
                gpu.picked_stq_products(&table, picks, &inputs, runs, &mut out)?;
            } else {
                let rows = (&rounded, int8_row_bytes(columns));
                gpu.picked_int8_products(&table, picks, rows, runs, &mut out)?;
            }
            tell(gpu, &out, results)
        }))
    }
}

/// The token that a key of `keys_and_shares` names, counted from the last of all.
fn small_half(key: u64) -> u32 {
    u32::try_from(key & u64::from(u32::MAX)).expect("half of its bits")
}

/// `n` as a result to compare: each number below 2^24 as itself.
#[allow(clippy::cast_precision_loss)]
fn f32_of(n: u32) -> f32 {
    (n & 0xff_ffff) as f32
}

/// `tokens` tokens that all see `keys` keys.
fn all_seen(keys: usize, tokens: usize) -> Seen {
    Seen {
        start: Position(small(keys)),
        tokens,
        ratio: 1,
        keys,
    }
}

/// The state of one delta net.
struct Layer {
    state: DeltaState,
    notes: (),
}

impl Parts for Layer {
    type Notes = ();

    const BACK: usize = STEP;

    fn notes(&self) -> &() {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut () {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        self.state.walk(next, walk)
    }
}

fn delta_net(
    gpu: &Gpu,
    net: Net,
    mut on: Vec<Buffer<f32>>,
    tokens: usize,
) -> Result<Placed<'_>, GpuError> {
    let (sizes, rules) = net.sizes();
    let delta = Delta::new(gpu, sizes, rules)?;
    let gates = on.pop().expect("drawn above");
    let projected = on.pop().expect("drawn above");
    let mut rest = on.into_iter();
    let mut take = || rest.next().expect("drawn above");
    let weights = DeltaWeights {
        conv: take(),
        dt: take(),
        a: take(),
        norm: take(),
    };
    let fresh = move |delta: &Delta| {
        let layer = Layer {
            state: delta.state(),
            notes: (),
        };
        let mut state = Sequence::new(layer, TokenCount(1 << 16)).on(Some(gpu));
        state.make_room(Some(gpu), Position(1))?;
        Ok::<_, GpuError>(state)
    };
    let mut state = fresh(&delta)?;
    Ok(Placed::of(move |results| {
        if results.is_some() {
            state = fresh(&delta)?;
        }
        let (projected, state) = (
            Projected::Together(&projected),
            &mut state.parts_mut().state,
        );
        let made = delta.forward(
            &weights,
            projected,
            &gates,
            tokens,
            (state, None),
            Forms::FLOATS,
        )?;
        tell(gpu, &made.into_floats(), results)
    }))
}

fn stream_write(gpu: &Gpu, mut on: Vec<Buffer<f32>>, reads: usize) -> Result<Placed<'_>, GpuError> {
    let kernels = RowKernels::new(gpu)?;
    let norm = on.pop().expect("drawn above");
    let read = Read {
        weights: on.pop().expect("drawn above"),
        norm,
        eps: 1e-5,
    };
    let write = Write(on.pop().expect("drawn above"));
    let update = on.pop().expect("drawn above");
    let first = on.pop().expect("drawn above");
    let copied = move |from: &Buffer<f32>| {
        // SAFETY: the copy writes every float.
        let mut to = unsafe { gpu.unwritten::<f32>(from.len()) }?;
        gpu.copy_into(&from.slice(..), &mut to.slice_mut(..))?;
        Ok::<_, GpuError>(to)
    };
    let mut values = Some(copied(&first)?);
    Ok(Placed::of(move |results| {
        let taken = values.take().filter(|_| results.is_none());
        let taken = taken.map_or_else(|| copied(&first), Ok)?;
        let mut streams = TokenStreams::new(taken, read.width());
        streams.write(&kernels, copied(&update)?, None, &write)?;
        let of = (&read, Forms::FLOATS);
        let rows = if reads == 1 {
            Vec::from(streams.each_read(&kernels, [of])?)
        } else {
            Vec::from(streams.each_read(&kernels, [of, of])?)
        };
        let made = streams.settled(&kernels)?;
        if let Some(results) = results {
            for rows in rows {
                results.extend(gpu.download(&rows.into_floats())?);
            }
            results.extend(gpu.download(&made)?);
        }
        values = Some(made);
        Ok(())
    }))
}
