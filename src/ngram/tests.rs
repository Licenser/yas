use super::{Before, HashTables, Lookback, NgramHash, NgramRules};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;

/// Qwen4-35B-A3B's end of sequence, which cuts the n-grams before it.
const EOS: u32 = 248_044;

/// The hash of Qwen4-35B-A3B's one PLE layer: its own multipliers, bucket counts and first rows.
fn qwen4() -> NgramHash {
    qwen4_by(Before::Cut(TokenId(EOS)), None)
}

/// [`qwen4`] with other rules for what no n-gram reaches past.
fn qwen4_by(before: Before, picture: Option<TokenId>) -> NgramHash {
    qwen4_with(before, picture, Vec::new())
}

/// [`qwen4_by`] with the tokens `silent`.
fn qwen4_with(before: Before, picture: Option<TokenId>, silent: Vec<TokenId>) -> NgramHash {
    let tables = HashTables {
        token_map: None,
        multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        primes: vec![
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ],
        offsets: vec![
            0,
            10_000_019,
            20_000_098,
            30_000_201,
            40_000_322,
            50_000_461,
            60_000_602,
            70_000_771,
            80_000_960,
            90_001_183,
            100_001_412,
            110_001_659,
            120_001_912,
            130_002_173,
            140_002_444,
            150_002_747,
        ],
    };
    let rules = NgramRules {
        max_ngram: 3,
        heads: 8,
        before,
        picture,
        silent,
    };
    NgramHash::new(tables, &rules)
}

/// Each token's rows, `tokens` hashed in one call after `lookback`.
fn rows(ngrams: &NgramHash, tokens: &[u32], lookback: &mut Lookback) -> Vec<Vec<usize>> {
    let tokens: Vec<TokenId> = tokens.iter().copied().map(TokenId).collect();
    let hashes = ngrams.hash(&tokens, lookback);
    let cols = hashes.cols();
    (hashes.layer(0).chunks_exact(cols))
        .map(<[usize]>::to_vec)
        .collect()
}

/// Rows the n-gram formula of Qwen4's PLE gives (products and xor in 64 bits, then the
/// remainder by each head's buckets), computed apart from yas for tokens 1000, 2000, 3000 from
/// a sequence's start, and for 3000 after an end of sequence.
const T0: [usize; 16] = [
    4_948_691,
    16_669_529,
    24_206_626,
    35_177_402,
    48_563_367,
    53_162_779,
    69_573_158,
    73_602_230,
    81_408_162,
    93_255_248,
    108_314_101,
    119_839_871,
    126_193_452,
    133_934_502,
    140_538_017,
    158_982_637,
];
const T1: [usize; 16] = [
    6_203_369,
    19_891_585,
    20_723_688,
    34_356_718,
    48_425_906,
    57_793_959,
    69_510_385,
    74_239_594,
    87_218_842,
    93_583_505,
    101_187_742,
    113_226_221,
    124_817_171,
    137_851_848,
    142_038_584,
    154_974_094,
];
const T2: [usize; 16] = [
    8_240_519,
    13_171_223,
    21_791_888,
    36_000_608,
    40_417_611,
    58_699_280,
    64_909_293,
    78_225_330,
    83_755_786,
    91_481_565,
    104_793_493,
    112_609_158,
    129_731_840,
    136_190_981,
    145_279_299,
    153_767_465,
];
const AFTER_EOS: [usize; 16] = [
    4_459_135,
    14_304_463,
    21_588_300,
    32_555_485,
    46_097_591,
    50_724_212,
    67_722_577,
    72_408_279,
    83_648_640,
    94_612_258,
    106_912_995,
    117_483_489,
    129_202_284,
    138_604_851,
    146_190_040,
    157_628_472,
];

/// Positions before the sequence hold the end of sequence, so its first tokens hash as if one
/// came before them.
#[test]
fn a_cut_fills_the_positions_before_the_sequence() {
    let got = rows(&qwen4(), &[1000, 2000, 3000], &mut Lookback::default());
    assert_eq!(got, [T0.to_vec(), T1.to_vec(), T2.to_vec()]);
}

/// An end of sequence stands in for itself and every token before it: 3000 after it hashes as
/// if the sequence started there, whatever came before.
#[test]
fn an_end_of_sequence_cuts_the_tokens_before_it() {
    let got = rows(&qwen4(), &[1000, 2000, EOS, 3000], &mut Lookback::default());
    assert_eq!(got[3], AFTER_EOS);
    let got = rows(&qwen4(), &[7, EOS, 3000], &mut Lookback::default());
    assert_eq!(got[2], AFTER_EOS);
}

proptest! {
    /// N-grams have equal keys exactly where they are of the same tokens, and then read the same rows:
    /// what a key is kept under is all its rows depend on.
    #[test]
    fn equal_keys_are_of_equal_ngrams(ids in vec(0_u32..4, 3..40)) {
        let ngrams = qwen4();
        let tokens: Vec<TokenId> = ids.iter().copied().map(TokenId).collect();
        let hashes = ngrams.hash(&tokens, &mut Lookback::default());
        let (rows, _) = hashes.layer(0).as_chunks::<8>();
        let read: Vec<_> = hashes.keys(0).iter().flatten().zip(rows).skip(4).collect();
        prop_assert_eq!(read.len(), 2 * (ids.len() - 2));
        let of = |n: usize| (n % 2, &ids[n / 2 + 1 - n % 2..n / 2 + 3]);
        for (a, (key, rows)) in read.iter().enumerate() {
            for (b, (other, others)) in read[..a].iter().enumerate() {
                prop_assert_eq!(key == other, of(a) == of(b));
                prop_assert!(key != other || rows == others);
            }
        }
    }

    /// Where pictures take no part, their tokens have no n-grams and those after them hash as from a
    /// sequence's start, however the sequence is cut into calls and whatever else cuts n-grams.
    #[test]
    fn ngrams_start_anew_after_a_picture(
        texts in vec(vec(prop_oneof![0_u32..50, Just(EOS)], 0..6), 2..5),
        long in 1_usize..5,
        cuts in any::<bool>(),
        at in any::<Index>(),
    ) {
        const PICTURE: u32 = 60;
        let before = if cuts { Before::Cut(TokenId(EOS)) } else { Before::Pad(TokenId(EOS)) };
        let read = |ngrams: &NgramHash, ids: &[u32], lookback: &mut Lookback| -> Vec<_> {
            let tokens: Vec<TokenId> = ids.iter().copied().map(TokenId).collect();
            let hashes = ngrams.hash(&tokens, lookback);
            let (rows, _) = hashes.layer(0).as_chunks::<8>();
            hashes.keys(0).iter().zip(rows).map(|(key, rows)| key.map(|key| (key, *rows))).collect()
        };
        let text_only = qwen4_by(before, None);
        let mut want = Vec::new();
        for (nth, text) in texts.iter().enumerate() {
            if nth > 0 {
                want.extend(vec![None; 2 * long]);
            }
            want.extend(read(&text_only, text, &mut Lookback::default()));
        }
        let ids = texts.join(&vec![PICTURE; long][..]);
        let (first, rest) = ids.split_at(at.index(ids.len() + 1));
        let ngrams = qwen4_by(before, Some(TokenId(PICTURE)));
        let mut lookback = Lookback::default();
        let mut got = read(&ngrams, first, &mut lookback);
        let mut followed = Lookback::default();
        ngrams.follow(&first.iter().copied().map(TokenId).collect::<Vec<_>>(), &mut followed);
        prop_assert_eq!(&followed.0, &lookback.0);
        got.extend(read(&ngrams, rest, &mut lookback));
        prop_assert_eq!(got, want);
    }

    /// No n-grams end at a silent token, and those of the others are what they are where none is silent.
    #[test]
    fn tokens_after_a_silent_one_read_it(ids in vec(0_u32..6, 1..20)) {
        const SILENT: TokenId = TokenId(3);
        let tokens: Vec<TokenId> = ids.iter().copied().map(TokenId).collect();
        let before = Before::Pad(TokenId(EOS));
        let with = |silent| {
            let ngrams = qwen4_with(before, None, silent);
            ngrams.hash(&tokens, &mut Lookback::default())
        };
        let (got, want) = (with(vec![SILENT]), with(Vec::new()));
        let each = got.keys(0).chunks(2).zip(want.keys(0).chunks(2));
        for (token, (got, want)) in tokens.iter().zip(each) {
            prop_assert_eq!(got, if *token == SILENT { &[None; 2] } else { want });
        }
        let apart: Vec<u8> = tokens.iter().map(|token| (*token == SILENT).into()).collect();
        prop_assert_eq!(got.apart(), tokens.contains(&SILENT).then_some(apart));
    }

    /// However a sequence is cut into calls, each token hashes as it does in one call: the
    /// lookback carries what a cut needs across calls.
    #[test]
    fn calls_hash_as_one_under_a_cut(
        ids in vec(prop_oneof![0_u32..50, Just(EOS)], 1..20),
        at in 0_usize..20,
    ) {
        let ngrams = qwen4();
        let whole = rows(&ngrams, &ids, &mut Lookback::default());
        let at = at.min(ids.len());
        let mut lookback = Lookback::default();
        let mut parts = rows(&ngrams, &ids[..at], &mut lookback);
        parts.extend(rows(&ngrams, &ids[at..], &mut lookback));
        prop_assert_eq!(parts, whole);
    }

    /// Tokens followed stand in the lookback as tokens hashed do: those after them hash as in
    /// one call over the whole sequence.
    #[test]
    fn tokens_after_followed_ones_hash_as_after_hashed_ones(
        ids in vec(prop_oneof![0_u32..50, Just(EOS)], 1..20),
        at in 0_usize..20,
    ) {
        let ngrams = qwen4();
        let whole = rows(&ngrams, &ids, &mut Lookback::default());
        let at = at.min(ids.len());
        let passed: Vec<TokenId> = ids[..at].iter().copied().map(TokenId).collect();
        let mut lookback = Lookback::default();
        ngrams.follow(&passed, &mut lookback);
        prop_assert_eq!(rows(&ngrams, &ids[at..], &mut lookback), &whole[at..]);
    }
}
