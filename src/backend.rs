//! What each GPU architecture runs for every operation: a form of its own, or one of an earlier
//! architecture by name.

mod ampere;
mod turing;

pub(crate) use ampere::Ampere;
pub(crate) use turing::Turing;

use crate::kernels::Entry;

/// An architecture of GPUs, with the kernels it runs for each operation.
pub(crate) trait Backend: Sync {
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
