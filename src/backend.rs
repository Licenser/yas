//! What each GPU architecture runs for every operation: a form of its own, or one of an earlier
//! architecture by name.

mod ada;
mod ampere;
mod blackwell;
mod turing;

pub(crate) use ada::Ada;
pub(crate) use ampere::Ampere;
pub(crate) use blackwell::Blackwell;
pub(crate) use turing::Turing;

use crate::gguf::GgmlType;
use crate::kernels::Entry;

/// How the CPU or an architecture of GPUs multiplies matrices of each type that holds int8 levels.
pub(crate) trait Products {
    /// What it runs for one type.
    type Levels;

    fn iq2_xxs(&self) -> Self::Levels;
    fn iq2_xs(&self) -> Self::Levels;
    fn iq1_m(&self) -> Self::Levels;
    fn q4_k(&self) -> Self::Levels;
    fn q5_k(&self) -> Self::Levels;
    fn q6_k(&self) -> Self::Levels;
    fn q8_0(&self) -> Self::Levels;
    fn mxfp4(&self) -> Self::Levels;
    fn iq3_xxs(&self) -> Self::Levels;
    fn iq1_s(&self) -> Self::Levels;
    fn iq3_s(&self) -> Self::Levels;
    fn iq2_s(&self) -> Self::Levels;
    fn iq4_nl(&self) -> Self::Levels;

    /// What it runs for each type.
    fn levels(&self) -> [(GgmlType, Self::Levels); 13] {
        [
            (GgmlType::IQ2_XXS, self.iq2_xxs()),
            (GgmlType::IQ2_XS, self.iq2_xs()),
            (GgmlType::IQ1_M, self.iq1_m()),
            (GgmlType::Q4_K, self.q4_k()),
            (GgmlType::Q5_K, self.q5_k()),
            (GgmlType::Q6_K, self.q6_k()),
            (GgmlType::Q8_0, self.q8_0()),
            (GgmlType::MXFP4, self.mxfp4()),
            (GgmlType::IQ3_XXS, self.iq3_xxs()),
            (GgmlType::IQ1_S, self.iq1_s()),
            (GgmlType::IQ3_S, self.iq3_s()),
            (GgmlType::IQ2_S, self.iq2_s()),
            (GgmlType::IQ4_NL, self.iq4_nl()),
        ]
    }
}

/// An architecture of GPUs, with the kernels it runs for each operation.
pub(crate) trait Backend: Products<Levels = Levels> + Sync {
    /// Products of `F32` matrices.
    fn f32(&self) -> Floats;

    /// Products of `F16` matrices.
    fn f16(&self) -> Floats;

    /// Products of `BF16` matrices.
    fn bf16(&self) -> Floats;

    /// The kernels beside the products, for matrices of any type.
    fn common(&self) -> Common;

    /// The tokens a multiprocessor's caches keep beside a matrix: more of them multiply it sooner
    /// with the kernels of [`Few`] than with a warp to each row.
    fn kept_tokens(&self) -> usize;

    /// The kernels over rows that any model runs.
    fn rows(&self) -> Rows;

    /// The lightning indexer's kernels that any model runs.
    fn index(&self) -> Index;

    /// The delta net a token at a time.
    fn delta(&self) -> Delta;

    /// Many tokens of the delta net with heads 128 wide.
    fn delta_many(&self) -> DeltaMany;

    /// The kernels only `DeepSeek` runs.
    fn deepseek(&self) -> DeepSeek;

    /// Attention with heads 512 wide, in whole blocks of 32.
    fn attend_wide(&self) -> AttendWide;

    /// The scores of index keys 128 wide.
    fn index_wide(&self) -> IndexWide;

    /// The kernels only `Qwen4` runs.
    fn qwen4(&self) -> Qwen4;
}

/// Declares a group of kernels named as in their source, [`Entry`]s or loaded onto a GPU, and the
/// group of each architecture whose module holds them all.
macro_rules! group {
    ($(#[$about:meta])* $group:ident in $source:ident { $($kernel:ident,)+ }) => { pastey::paste! {
        $(#[$about])*
        #[derive(Clone, Copy, Debug)]
        #[allow(clippy::struct_field_names, reason = "fields are named as the kernels")]
        pub(crate) struct $group<K = Entry> {
            $(pub(crate) $kernel: K,)+
        }

        impl $group {
            const AMPERE: Self = Self {
                $($kernel: crate::kernels::ampere::$source::[<$kernel:upper>],)+
            };
            const TURING: Self = Self {
                $($kernel: crate::kernels::turing::$source::[<$kernel:upper>],)+
            };

            /// The group with what `load` makes of each kernel.
            pub(crate) fn load<L, E>(
                self,
                load: impl Fn(Entry) -> Result<L, E>,
            ) -> Result<$group<L>, E> {
                Ok($group {
                    $($kernel: load(self.$kernel)?,)+
                })
            }
        }
    }};
}

group! {
    /// The kernels of `kernels/matrix.cuh` that round and convert tokens, and gather rows.
    Common in matrix {
        round_to_int8,
        sum_parts,
        to_half,
        gather_row_bytes,
    }
}

group! {
    /// The kernels of `kernels/rows.cuh`.
    Rows in rows {
        norm_rows,
        gather_rows,
        scatter_add_rows,
        add_picks,
        route,
        activate,
        add,
    }
}

group! {
    /// The kernels of `kernels/index.cuh`.
    Index in index {
        index_scores,
        index_scores_few,
        index_pick,
    }
}

group! {
    /// The kernels of `kernels/delta.cuh` that run a call's tokens in order, a block a value head,
    /// by the width of the heads.
    Delta in delta {
        delta_scan_16,
        delta_scan_128,
    }
}

group! {
    /// The kernels of `kernels/deepseek.cuh` that every architecture runs.
    DeepSeek in deepseek {
        hyper_post_parts,
        hyper_finish,
        hyper_mix,
        engram_gate,
        rope_rows,
        fp8_rows,
        finish_keys,
        copy_columns,
        attend_part,
        attend_merge,
        store_window,
        add_likeliest,
        fp4_rows,
        pool_groups,
        candidate_pick,
        block_best,
        candidate_blocks,
        key_lists,
        halves,
    }
}

group! {
    /// The kernels of `kernels/qwen4.cuh`.
    Qwen4 in qwen4 {
        group_norm,
        hyper_low,
        hyper_mix,
        hyper_write,
        hyper_write_parts,
        hyper_read_up_q4_k,
        hyper_read_up_q5_k,
        hyper_read_up_q6_k,
        hyper_read_up_q8_0,
        hyper_write_out_q4_k,
        hyper_write_out_q5_k,
        hyper_write_out_q6_k,
        hyper_write_out_q8_0,
        hyper_read_persistent_4_2048_256,
        hyper_read_persistent_4_2048_256_few,
        hyper_read_routed_4_2048_256_256_8,
        prepare_heads,
        prepare_heads_f32,
        pool_blocks,
        pick_mask,
        attend_groups,
        merge_groups,
        add_gated,
        ple_gate,
        ple_conv,
        ple_history,
        next_rows,
        likeliest,
        likeliest_shares,
    }
}

/// How a GPU runs many tokens of the delta net with heads 128 wide.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DeltaMany<K = Entry> {
    /// From `from` tokens on in chunks on the tensor cores: `prep` works out each chunk's
    /// normalized keys and queries, and its matrices and scalars by value head, then `walk` takes
    /// each value head through its chunks in order.
    Chunks { prep: K, walk: K, from: usize },
    /// A token at a time, as a few of them.
    Steps,
}

/// How a GPU attends with heads 512 wide, in whole blocks of 32.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AttendWide<K = Entry> {
    /// In f16 on the tensor cores, a block 32 heads, or 16 in `few` while each block has a
    /// multiprocessor of its own.
    Tiles { all: K, few: K },
    /// In f32 as heads of any other width, in parts merged after.
    Parts,
}

/// How a GPU scores index keys 128 wide.
#[derive(Clone, Copy, Debug)]
pub(crate) enum IndexWide<K = Entry> {
    /// On the tensor cores, the passes of a few tokens with `few`.
    Tiles { all: K, few: K },
    /// As keys of any other width.
    Scores,
}

/// The kernels that multiply matrices of one type of floats.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Floats<K = Entry> {
    /// Any tokens, a warp a row.
    pub(crate) rows: K,
    /// Many tokens in tiles, each block reusing its tokens and rows from shared memory.
    pub(crate) tiled: K,
}

impl Floats {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<Floats<L>, E> {
        Ok(Floats {
            rows: load(self.rows)?,
            tiled: load(self.tiled)?,
        })
    }
}

/// How a GPU multiplies matrices of one type of int8 levels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Levels<K = Entry> {
    pub(crate) int8: Int8<K>,
    pub(crate) many: Many<K>,
    pub(crate) grouped: Grouped<K>,
    pub(crate) few: Few<K>,
}

/// The kernels every architecture has for a type of int8 levels: those on the tensor cores in
/// tiles of 128 tokens and of 32, and those of a single token and a few, a warp a row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Int8<K = Entry> {
    /// Any tokens in f32, for columns the int8 kernels do not take.
    pub(crate) floats: K,
    /// Tiles of 128 tokens, and of 32.
    pub(crate) wide: K,
    pub(crate) narrow: K,
    /// The same over several matrices that read a span of tokens each.
    pub(crate) grouped_wide: K,
    pub(crate) grouped: K,
    /// A single token.
    pub(crate) single: K,
    /// Up to 8 tokens.
    pub(crate) few: K,
    /// Several matrices that read a token each, or a row of each of up to 8 tokens.
    pub(crate) grouped_single: K,
    pub(crate) grouped_few: K,
    /// Several matrices that read a span of up to 8 tokens each.
    pub(crate) spans_few: K,
    /// Matrices picked from a table on the GPU, a token each.
    pub(crate) picked: K,
    /// Matrices of any rows that read one token, or up to 8.
    pub(crate) one_row: K,
    pub(crate) one_row_few: K,
}

impl Int8 {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<Int8<L>, E> {
        Ok(Int8 {
            floats: load(self.floats)?,
            wide: load(self.wide)?,
            narrow: load(self.narrow)?,
            grouped_wide: load(self.grouped_wide)?,
            grouped: load(self.grouped)?,
            single: load(self.single)?,
            few: load(self.few)?,
            grouped_single: load(self.grouped_single)?,
            grouped_few: load(self.grouped_few)?,
            spans_few: load(self.spans_few)?,
            picked: load(self.picked)?,
            one_row: load(self.one_row)?,
            one_row_few: load(self.one_row_few)?,
        })
    }
}

/// How a GPU multiplies many tokens with one matrix.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Many<K = Entry> {
    /// From `from` tokens on, `decode` writes the matrix in f16 once and `multiply` takes that on
    /// the tensor cores.
    Decoded { decode: K, multiply: K, from: usize },
    /// In the tiles of [`Int8`], which decode the matrix for each tile of tokens.
    Tiles,
}

/// How a GPU multiplies spans of several tokens with many matrices at once.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Grouped<K = Entry> {
    /// In int8, a whole block of the matrix at a time.
    Whole(K),
    /// In f16, in tiles of 32 tokens and of 128.
    Halves { narrow: K, wide: K },
    /// In the tiles of [`Int8`].
    Tiles,
}

/// How a GPU multiplies a few tokens with many matrices at once.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Few<K = Entry> {
    /// The rows of all matrices spread over the multiprocessors, a warp to one, with up to 8 tokens.
    Row(K),
    /// The rows of all matrices spread over the multiprocessors, a warp to several, with up to 4
    /// tokens.
    Rows {
        /// Two, for the floats of the single-token kernels.
        two: K,
        /// Eight that each read one token, for the same floats where a row ends in a few chunks.
        eight: K,
        /// Eight, for the floats of [`Grouped::Whole`].
        whole: K,
        /// Bytes of shared memory a block's tables take, the `TABLES` of the kernels' decoder.
        tables: usize,
    },
    /// A block to each matrix's rows, with the kernels of [`Int8`].
    Apart,
}

/// [`Few::Rows`] of `$kind` in the module `$matrix`, its tables of `$tables` bytes.
macro_rules! rows_spread {
    ($matrix:ident, $kind:ident, $tables:expr) => {
        pastey::paste! {
            crate::backend::Few::Rows {
                two: $matrix::[<INT8_SPREAD_ $kind _2>],
                eight: $matrix::[<INT8_SPREAD_ $kind _8>],
                whole: $matrix::[<INT8_SPREAD_WHOLE_ $kind>],
                tables: $tables,
            }
        }
    };
}
use rows_spread;

/// Bytes of the spread kernels' tables of grids and signs, by type.
const IQ2_XXS_TABLES: usize = (256 + 128) * 4;
const IQ2_XS_TABLES: usize = (512 + 128) * 4;
const IQ1_M_TABLES: usize = 2 * 2048 * 4;

/// The [`Floats`] of `$kind` in the module `$matrix`.
macro_rules! floats {
    ($matrix:ident, $kind:ident) => {
        pastey::paste! {
            crate::backend::Floats {
                rows: $matrix::[<MATRIX_ $kind>],
                tiled: $matrix::[<TILED_ $kind>],
            }
        }
    };
}
use floats;

/// The [`Int8`] kernels of `$kind` in the module `$matrix`.
macro_rules! int8 {
    ($matrix:ident, $kind:ident) => {
        pastey::paste! {
            crate::backend::Int8 {
                floats: $matrix::[<MATRIX_ $kind>],
                wide: $matrix::[<INT8_ $kind>],
                narrow: $matrix::[<INT8_ $kind _32>],
                grouped_wide: $matrix::[<INT8_GROUPED_ $kind _128>],
                grouped: $matrix::[<INT8_GROUPED_ $kind>],
                single: $matrix::[<INT8_ $kind _1>],
                few: $matrix::[<INT8_ $kind _8>],
                grouped_single: $matrix::[<INT8_GROUPED_ $kind _1>],
                grouped_few: $matrix::[<INT8_GROUPED_ $kind _8>],
                spans_few: $matrix::[<INT8_SPANS_ $kind _8>],
                picked: $matrix::[<INT8_PICKED_ $kind _1>],
                one_row: $matrix::[<INT8_ONE_ROW_ $kind _1>],
                one_row_few: $matrix::[<INT8_ONE_ROW_ $kind _8>],
            }
        }
    };
}
use int8;
