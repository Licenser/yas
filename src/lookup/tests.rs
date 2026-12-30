use super::given::{Entering, Given};
use super::{
    Cache, Lookup, LookupTable, begin_in, embeddings, embeddings_on_gpu, reading_ahead, settle_in,
    streams_on_gpu,
};
use crate::gpu::each_architecture;
use crate::gpu::{Bytes, Lane};
use crate::matrix::{Matrix, Table};
use crate::model_files::NumberFormat;
use crate::model_files::fixture::{model, spec};
use crate::ngram::NgramKey;
use crate::quant::exl3::Ring;
use crate::rows::RowKernels;
use crate::tokens::{Position, TokenId};
use half::f16;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use proptest::sample::Index;
use std::sync::{Arc, LazyLock};

/// The kernels on each of [`each_architecture`].
static KERNELS: LazyLock<Vec<RowKernels<'static>>> = LazyLock::new(|| {
    (each_architecture()
        .iter()
        .map(|gpu| RowKernels::new(gpu).unwrap()))
    .collect()
});

/// A model's tables are all read into memory where half of what is free holds them together, else none
/// is; beside the load that takes room for the rest of the files too.
#[test]
fn tables_are_in_memory_where_half_of_it_holds_them_all() {
    let table = |name| spec(name, NumberFormat::F32, &[4, 2], vec![0; 32]);
    let files = model(&[], &["a", "b"].map(table));
    let both = 2 * 32;
    let rest = files.size().0 - both;
    for (early, free, on_disk) in [
        (None, Some(2 * both), false),
        (None, Some(2 * both - 1), true),
        (None, None, true),
        (Some(rest + 2 * both), None, false),
        (Some(rest + 2 * both - 1), None, true),
    ] {
        let mut tables = ["a", "b"].map(|name| {
            let bytes = files.tensor(name).unwrap().mapped().unwrap();
            LookupTable::new(Table::new(NumberFormat::F32, &[4, 2], bytes).unwrap(), 1)
        });
        begin_in(early.map(Bytes), &files, &mut tables);
        settle_in(free.map(Bytes), &files, &mut tables);
        let left = tables.each_ref().map(LookupTable::on_disk);
        assert_eq!(
            left, [on_disk; 2],
            "{early:?} free before the load, {free:?} after"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Looked-up rows are the table's own in the order named, those of an n-gram named twice there twice,
    /// and zeros where none is named, in memory and on a GPU by either lane, also where they are read ahead
    /// and where a cache of any room holds them from an earlier pass.
    #[test]
    fn looked_up_rows_are_the_tables_in_the_order_named(
        (width, table, heads, ngrams) in (1_usize..70, 1_usize..40, 1_usize..9).prop_flat_map(
            |(width, rows, heads)| (
                Just(width),
                vec(-100.0_f32..100.0, rows * width),
                Just(heads),
                vec(vec(0..rows, heads), 1..30),
            )
        ),
        named in vec(option::weighted(0.8, any::<Index>()), 0..200),
        room in prop_oneof![Just(None), Just(Some(0)), Just(Some(1 << 20))],
    ) {
        let halves: Vec<f16> = table.iter().copied().map(f16::from_f32).collect();
        let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
        let dims = [width, table.len() / width].map(|n| n as u64);
        let mut table = LookupTable::new(Table::new(NumberFormat::F16, &dims, &bytes).unwrap(), heads);
        table.cache = room.map(|room| {
            let cache = Cache::new(width * size_of::<f16>(), heads);
            cache.resize(Bytes(room));
            Arc::new(cache)
        });
        let named: Vec<Option<usize>> =
            named.iter().map(|at| at.map(|at| at.index(ngrams.len()))).collect();
        let none = vec![usize::MAX; heads];
        let rows = named.iter().map(|at| at.map_or(&none, |at| &ngrams[at]));
        let rows: Vec<usize> = rows.flatten().copied().collect();
        let key = |at: usize| NgramKey { hash: i64::try_from(at).unwrap(), length: 0 };
        let keys: Vec<Option<NgramKey>> = named.iter().map(|at| at.map(key)).collect();
        let lookup = Lookup { index: 0, table: &table, rows: &rows, keys: &keys };
        let zeros = vec![f16::ZERO; width];
        let want: Vec<f32> = rows
            .iter()
            .flat_map(|&row| halves.get(row.saturating_mul(width)..).map_or(&zeros[..], |rows| &rows[..width]))
            .map(|half| half.to_f32())
            .collect();
        for pass in 0..2 {
            let mut got = vec![0.0; lookup.values()];
            reading_ahead(&[lookup], || lookup.decode(&mut got));
            prop_assert_eq!(&got, &want, "pass {}", pass);
        }
        for (gpu, lane) in each_architecture().iter().flat_map(|gpu| [(gpu, Lane::Work), (gpu, Lane::Copies)]) {
            let on_gpu = lookup.on_gpu(gpu, lane).unwrap();
            prop_assert_eq!(&gpu.download(&on_gpu).unwrap(), &want);
        }
    }

    /// Tokens enter a model with their own rows of the embedding, in each of their streams.
    #[test]
    fn tokens_enter_with_their_embedding_in_each_stream(
        (width, embedding, tokens) in (1_usize..70, 1_u32..40).prop_flat_map(|(width, vocab)| (
            Just(width),
            vec(-100.0_f32..100.0, vocab as usize * width),
            vec((0..vocab).prop_map(TokenId), 1..300),
        )),
        copies in 1_usize..5,
    ) {
        let bytes: Vec<u8> = embedding.iter().flat_map(|value| value.to_le_bytes()).collect();
        let dims = [width, embedding.len() / width].map(|n| n as u64);
        let matrix = Matrix::new(NumberFormat::F32, &dims, &bytes).unwrap();
        let rows = tokens.iter().map(|token| &embedding[token.0 as usize * width..][..width]);
        let want = rows.clone().collect::<Vec<_>>().concat();
        let streams: Vec<f32> = rows.flat_map(|row| row.repeat(copies)).collect();
        let entering = Entering::from(&tokens[..]);
        prop_assert_eq!(&embeddings(&matrix, entering), &want);
        for kernels in &*KERNELS {
            let gpu = kernels.gpu;
            let got = embeddings_on_gpu(gpu, &matrix, entering).unwrap();
            prop_assert_eq!(&gpu.download(&got).unwrap(), &want);
            let got = streams_on_gpu(kernels, &matrix, entering, copies).unwrap();
            prop_assert_eq!(&gpu.download(&got).unwrap(), &streams);
        }
    }

    /// A token enters with the row given for its position, where there is one, and else with its embedding,
    /// wherever the pass that reads it starts and ends.
    #[test]
    fn given_rows_enter_in_place_of_embeddings(
        (width, embedding, tokens) in (1_usize..20, 1_u32..20).prop_flat_map(|(width, vocab)| (
            Just(width),
            vec(-100.0_f32..100.0, vocab as usize * width),
            vec((0..vocab).prop_map(TokenId), 1..60),
        )),
        runs in vec((0_usize..8, 1_usize..8), 0..6),
        start in 0_usize..40,
    ) {
        let bytes: Vec<u8> = embedding.iter().flat_map(|value| value.to_le_bytes()).collect();
        let dims = [width, embedding.len() / width].map(|n| n as u64);
        let matrix = Matrix::new(NumberFormat::F32, &dims, &bytes).unwrap();
        // Each a value of its own, so that no row passes for another.
        let row = |position: usize| (0..width).map(move |at| f32::from(u16::try_from(1000 + position * width + at).unwrap()));
        let (mut given, mut named, mut end) = (Given::default(), vec![], 0);
        for (gap, len) in runs {
            let at = end + gap..end + gap + len;
            let rows: Vec<f32> = at.clone().flat_map(row).collect();
            given.give(Position::after(at.start)..Position::after(at.end), rows.into());
            end = at.end;
            named.extend(at);
        }
        let want: Vec<f32> = (start..).zip(&tokens).flat_map(|(position, token)| {
            if named.contains(&position) {
                return row(position).collect();
            }
            embedding[token.0 as usize * width..][..width].to_vec()
        }).collect();
        prop_assert_eq!(embeddings(&matrix, given.over(Position::after(start), &tokens)), want);
    }
}

/// Two rows of a real table in EXL3, which the first heads of its two lengths of n-grams read, and those heads' biases;
/// and the rows with the biases from Basalt's converter, by `quant/testdata/generate_exl3.py`.
const ROWS: &[u8] = include_bytes!("../quant/testdata/EXL3R_8.rows");
const BIASES: &[u8] = include_bytes!("../quant/testdata/EXL3R_8.biases");
const BIASED: &[u8] = include_bytes!("../quant/testdata/EXL3R_8.values");

#[test]
fn rows_take_the_biases_of_the_heads_that_read_them() {
    let kind = NumberFormat::EXL3R(Ring::new(8, 160).unwrap());
    let biases = BIASES.as_chunks().0.iter();
    let biases = biases.map(|half| f16::from_le_bytes(*half).to_f32());
    let table = Table::new(kind, &[160, 2], ROWS).unwrap();
    let mut table = LookupTable::new(table, 1).with_biases(biases.collect());
    let key = |length| Some(NgramKey { hash: 7, length });
    let want = BIASED.as_chunks().0.iter();
    let mut want: Vec<f32> = want.map(|value| f32::from_le_bytes(*value)).collect();
    want.extend([0.0; 160]);
    for room in [None, Some(1 << 20)] {
        table.cache = room.map(|room| {
            let cache = Cache::new(162, 1);
            cache.resize(Bytes(room));
            Arc::new(cache)
        });
        let lookup = Lookup {
            index: 0,
            table: &table,
            rows: &[0, 1, usize::MAX],
            keys: &[key(0), key(1), None],
        };
        // The second pass reads what the first brought into memory.
        for pass in 0..2 {
            let mut got = vec![0.0; lookup.values()];
            reading_ahead(&[lookup], || lookup.decode(&mut got));
            assert_eq!(got, want, "pass {pass}, a cache of {room:?} bytes");
        }
    }
}
