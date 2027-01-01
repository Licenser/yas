#[cfg(feature = "cuda")]
use super::{Ada, Ampere, Blackwell, ExpertsFew, FewBlocks, Turing, Warps, kib};
use super::{AttendHeld, Backend, Many};
#[cfg(feature = "warps")]
use super::{AttendWide, DeepSeek};
#[cfg(feature = "amd")]
use super::{AttentionShared, DeltaMany, DeltaNet, Rdna3, Rdna4};
#[cfg(feature = "arc")]
use super::{OpenCl, Xe2};
#[cfg(feature = "cuda")]
use crate::kernels::ampere::matrix::INT8_EXPERTS_FEW_128;
use crate::quant::WeightType;
#[cfg(feature = "cuda")]
use crate::tokens::TokenCount;

/// Every architecture, with the tokens from which a launch multiplies decoded matrices in f16, where it can.
const ARCHITECTURES: &[(&dyn Backend, Option<usize>)] = &[
    #[cfg(feature = "cuda")]
    (&Turing, Some(512)),
    #[cfg(feature = "cuda")]
    (&Ampere, Some(1024)),
    #[cfg(feature = "cuda")]
    (&Ada { own: false }, Some(1024)),
    #[cfg(feature = "cuda")]
    (&Ada { own: true }, Some(1024)),
    #[cfg(feature = "cuda")]
    (&Blackwell { own: false }, Some(1024)),
    #[cfg(feature = "cuda")]
    (&Blackwell { own: true }, Some(1024)),
    #[cfg(feature = "amd")]
    (&Rdna3, Some(512)),
    #[cfg(feature = "amd")]
    (&Rdna4 { own: false }, Some(512)),
    #[cfg(feature = "amd")]
    (&Rdna4 { own: true }, Some(512)),
    #[cfg(feature = "arc")]
    (&OpenCl, None),
    #[cfg(feature = "arc")]
    (&Xe2, None),
];

/// The types of floats.
const FLOATS: [WeightType; 5] = [
    WeightType::F32,
    WeightType::F16,
    WeightType::BF16,
    WeightType::MXFP8,
    WeightType::HC8,
];

/// A launch of decoded matrices multiplies in f16 from its architecture's count of tokens on, in rows of whole tiles.
#[test]
fn launches_multiply_in_f16_from_their_architectures_count() {
    for (at, &(backend, from)) in ARCHITECTURES.iter().enumerate() {
        for &kind in WeightType::ALL {
            let product = backend.product(kind);
            let decoded = matches!(product.many(), Many::Decoded { .. });
            if FLOATS.contains(&kind) {
                assert_eq!(decoded, from.is_some(), "{kind:?} on {at}");
            }
            for tokens in 1..1100 {
                for (cols, whole) in [(512, true), (3072, true), (100, false)] {
                    let many = from.is_some_and(|from| tokens >= from);
                    let takes = product.many().in_half(kind, tokens, cols).is_some();
                    let want = decoded && many && whole;
                    assert_eq!(takes, want, "{tokens} tokens of {cols}, {kind:?} on {at}");
                }
            }
        }
    }
}

/// A pass runs with its queries in registers past the whole blocks a multiprocessor that its backend
/// states for the precision of the rows and for one key head or more.
#[test]
fn queries_go_to_registers_past_the_stated_blocks() {
    let held = AttendHeld {
        kernels: [(), ()],
        shared: 0,
        past: [[4, 1], [5, 2]],
    };
    for (key_heads, halves, bytes) in [(1, 40, 50), (2, 10, 20), (4, 10, 20)] {
        assert_eq!(held.outrun(halves, key_heads, 10), [false, false]);
        assert_eq!(held.outrun(halves + 1, key_heads, 10), [true, false]);
        assert_eq!(held.outrun(bytes, key_heads, 10), [true, false]);
        assert_eq!(held.outrun(bytes + 1, key_heads, 10), [true, true]);
    }
}

/// Launches of f16, BF16, MXFP8 and HC8 matrices that would take tiles multiply in f16 from 96 tokens where that is
/// allowed, on the architectures that have the kernels; else, and for every other type, each launch multiplies as any
/// does.
#[test]
fn launches_leave_tiles_for_f16_only_where_allowed() {
    for (at, &(backend, from)) in ARCHITECTURES.iter().enumerate() {
        assert_eq!(backend.leaves_tiles(), from.is_some(), "on {at}");
        for &kind in WeightType::ALL {
            let product = backend.product(kind);
            let leaves = from.is_some() && kind != WeightType::F32 && FLOATS.contains(&kind);
            for tokens in 1..1100 {
                for (cols, whole) in [(512, true), (3072, true), (100, false)] {
                    let any = product.many().in_half(kind, tokens, cols).is_some();
                    for allowed in [false, true] {
                        let many = product.many();
                        let takes = many.in_half_over_tiles(kind, tokens, cols, allowed);
                        let want = any || (allowed && leaves && tokens >= 96 && whole);
                        assert_eq!(
                            takes.is_some(),
                            want,
                            "{tokens} tokens of {cols}, {kind:?} on {at}, allowed: {allowed}"
                        );
                    }
                }
            }
        }
    }
}

/// The cards with kernels of their own modules, each with the card whose kernels it shares: with its own turned off and
/// with them on.
#[cfg(feature = "warps")]
const WITH_OWN: &[(&dyn Backend, [&dyn Backend; 2])] = &[
    #[cfg(feature = "cuda")]
    (&Ampere, [&Ada { own: false }, &Ada { own: true }]),
    #[cfg(feature = "cuda")]
    (
        &Ampere,
        [&Blackwell { own: false }, &Blackwell { own: true }],
    ),
    #[cfg(feature = "amd")]
    (&Rdna3, [&Rdna4 { own: false }, &Rdna4 { own: true }]),
];

/// Cards with kernels of their own modules run DeepSeek's by these, and with them turned off by those they share.
#[cfg(feature = "warps")]
#[test]
fn own_kernels_can_be_turned_off() {
    let builds = |backend: &dyn Backend| {
        let DeepSeek {
            fp8_rows,
            attend_merge,
            ..
        } = backend.deepseek();
        let AttendWide::Tiles { all, sums, .. } = backend.attend_wide() else {
            panic!("tiles in kernels of warps");
        };
        [fp8_rows, attend_merge, all, sums].map(|kernel| kernel.module.build())
    };
    for &(older, [shared, own]) in WITH_OWN {
        let theirs = builds(older);
        assert_eq!(builds(shared), theirs);
        let own = builds(own);
        assert!(own.iter().all(|build| !theirs.contains(build)), "{own:?}");
    }
}

/// Only cards with kernels of their own multiply in FP8, in blocks of the shared memory that f16 takes.
#[cfg(feature = "warps")]
#[test]
fn fp8_products_come_with_own_kernels() {
    for &(older, [shares, own]) in WITH_OWN {
        let Many::Decoded { shared, .. } = *older.product(WeightType::BF16).many() else {
            panic!("products in f16");
        };
        assert_eq!(own.fp8().expect("products in FP8").shared, shared);
        assert!(older.fp8().is_none() && shares.fp8().is_none());
    }
}

/// Every choice of blocks for a prompt's experts of few tokens has the threads that its tables need.
#[cfg(feature = "warps")]
#[test]
fn chosen_blocks_fill_their_tables() {
    for &(backend, _) in ARCHITECTURES {
        for &kind in WeightType::ALL {
            for few in [backend.experts_few(kind), backend.experts_few_halves(kind)] {
                let loaded = few.map(|few| few.load(Ok::<_, ()>).unwrap());
                assert_eq!(loaded.is_some(), few.is_some(), "{kind:?}");
            }
        }
    }
}

/// An RDNA card gives no block more than the 64 KB of shared memory that HIP launches one with.
#[cfg(feature = "amd")]
#[test]
fn rdnas_blocks_fit_what_hip_launches() {
    const MOST: u32 = 64 << 10;
    for backend in [&Rdna3 as &dyn Backend, &Rdna4 { own: true }] {
        let AttentionShared {
            groups,
            lists,
            shared,
        } = backend.attention_shared();
        let held = backend.attend_held().expect("the keys held").shared;
        let latent = backend.attend_latent();
        let mut all = vec![groups, lists, shared, held];
        all.extend([latent.many.shared, latent.few.shared]);
        for net in [DeltaNet::Once, DeltaNet::Thrice] {
            let DeltaMany::Chunks(chunks) = backend.delta_many(net) else {
                panic!("chunks for the larger nets");
            };
            all.extend([chunks.whole.shared, chunks.split.shared]);
        }
        if let AttendWide::Tiles { shared, .. } = backend.attend_wide() {
            all.push(shared);
        }
        for &kind in WeightType::ALL {
            let product = backend.product(kind);
            if let Many::Decoded { shared, .. } = *product.many() {
                all.push(shared);
            }
        }
        if let Some(fp8) = backend.fp8() {
            let experts = fp8.experts.expect("experts in FP8");
            let tiles = [experts.mxfp8, experts.mxfp4];
            let narrow = tiles.map(|tiles| tiles.narrow.expect("narrow tiles").1);
            all.extend(tiles.map(|tiles| tiles.shared));
            all.extend(narrow);
            all.push(fp8.shared);
        }
        assert!(all.iter().all(|&shared| shared <= MOST), "{all:?}");
    }
}

/// Blocks of 4 warps leave half of a table of 256 signs empty, so they do not load.
#[cfg(feature = "cuda")]
#[test]
#[should_panic(expected = "256 threads fill the tables")]
fn blocks_too_small_for_their_tables_do_not_load() {
    let blocks = FewBlocks {
        kernel: INT8_EXPERTS_FEW_128,
        most: TokenCount(32),
        warps: Warps(4),
        columns: 128,
        tables: kib(4),
        shared: kib(100),
        other: None,
    };
    let few = ExpertsFew {
        narrow: blocks,
        wide: blocks,
        wide_from: 1024,
        outruns_spread: true,
    };
    let _ = few.load(Ok::<_, ()>);
}
