use super::{LoadError, Loader, Sublayer, head_mix, mixes_for_sublayers, tables};
use crate::deepseek41::config::{Config, ConfigError};
use crate::deepseek41::fixture::Reference;
use crate::engram::load::JOINT_TABLE;
use crate::model_files::{Metadata, NumberFormat, Shape, Source, TensorRef, Value};
use crate::ngram::{Lookback, NgramHash};
use crate::tensors::{TensorError, Tensors};
use crate::tokens::TokenId;
use crate::weights::{Weights, read_in};
use proptest::prelude::*;

/// How many of the weights `shown` by `Debug` are on a GPU, and how many on the host.
fn placed(shown: &str) -> (usize, usize, usize) {
    (
        shown.matches("GpuMatrix").count(),
        shown.matches("Host(").count(),
        shown.matches("Mapped(").count(),
    )
}

/// A loader of the tiny model that serves `swaps` in place of the tensors they name.
fn swapped<'a>(
    tiny: &'a Reference,
    config: Config,
    swaps: &'a [(&'a str, Option<TensorRef<'a>>)],
) -> Loader<'a> {
    let gguf = tiny.gguf();
    let lookup = move |name: &str| match swaps.iter().find(|(swapped, _)| *swapped == name) {
        Some((_, tensor)) => *tensor,
        None => gguf.tensor(name),
    };
    Loader::of(Tensors::found_by(Box::new(lookup)), gguf.metadata(), config)
}

/// The integers of tensor `name`.
fn integers(tiny: &Reference, name: &str) -> Vec<i64> {
    let tensor = tiny.gguf().tensor(name).unwrap();
    if tensor.kind == NumberFormat::I32 {
        return tiny.ints(name).into_iter().map(i64::from).collect();
    }
    let (values, _) = tensor.mapped().unwrap().as_chunks::<8>();
    values.iter().map(|b| i64::from_le_bytes(*b)).collect()
}

/// The values of the 2-D tensor `name`, innermost dimension first.
fn values(tiny: &Reference, name: &str) -> Vec<f32> {
    let matrix = tiny.matrix(name);
    let mut values = vec![0.0; matrix.rows() * matrix.cols()];
    for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
        matrix.row(row, out);
    }
    values
}

/// The tensors only older conversions store.
const OLDER_ONLY: [&str; 8] = [
    "engram_token_map.weight",
    "engram_multipliers.weight",
    "engram_primes.weight",
    "engram_offsets.weight",
    ".engram_q.weight",
    ".engram_k.weight",
    ".engram_wkv.weight",
    ".engram_embd.weight",
];

/// The tiny model as newer conversions store it: the hash tables as settings, each engram layer's
/// rows running on after the rows of the layers before it, the engram's match weights as their
/// product, its kv matrix under its newer name, the layers' tables as one, and each output
/// projection's groups as one matrix.
struct Newer {
    settings: Vec<(String, Value)>,
    /// Per engram layer, the name of its gate and the gate's f32 bytes.
    gates: Vec<(String, Vec<u8>)>,
    /// The output projection's groups, one after another.
    flat: Shape,
    /// The engram layers' tables as one, and its shape.
    joint: (Shape, Vec<u8>),
}

impl Newer {
    fn of(tiny: &Reference) -> Self {
        let config = tiny.config();
        let sizes = config.engram.as_ref().unwrap();
        let cols = (sizes.max_ngram - 1) * sizes.heads;
        let longs = |values: &[i64]| {
            let longs = values
                .iter()
                .map(|n| Value::U64(u64::try_from(*n).unwrap()));
            Value::Array(longs.collect())
        };
        let primes = integers(tiny, "engram_primes.weight");
        let offsets = integers(tiny, "engram_offsets.weight");
        let running: Vec<i64> = (offsets.iter().enumerate())
            .map(|(i, offset)| offset + primes[..i / cols * cols].iter().sum::<i64>())
            .collect();
        let map = tiny
            .ints("engram_token_map.weight")
            .into_iter()
            .map(Value::I32);
        let settings = [
            ("engram.token_map", Value::Array(map.collect())),
            (
                "ple.layer_multipliers",
                longs(&integers(tiny, "engram_multipliers.weight")),
            ),
            ("ple.head_vocab_sizes", longs(&primes)),
            ("ple.head_offsets", longs(&running)),
        ];
        let gates = (0..config.layers.len())
            .filter(|&layer| config.layers[layer].engram)
            .map(|layer| {
                let factor =
                    |part: &str| values(tiny, &format!("blk.{layer}.engram_{part}.weight"));
                let gate = factor("q").into_iter().zip(factor("k")).map(|(q, k)| q * k);
                let bytes = gate.flat_map(f32::to_le_bytes).collect();
                (format!("blk.{layer}.engram_gate.weight"), bytes)
            })
            .collect();
        let attention = &config.attention;
        let flat = Shape::from(vec![
            u64::try_from(attention.heads * attention.head_dim / attention.out_groups).unwrap(),
            u64::try_from(attention.out_rank * attention.out_groups).unwrap(),
        ]);
        let held: Vec<TensorRef> = tables(&config)
            .map(|name| tiny.gguf().tensor(&name).unwrap())
            .collect();
        let rows = held.iter().map(|table| table.shape.dims()[1]).sum();
        let shape = Shape::from(vec![held[0].shape.dims()[0], rows]);
        let bytes = held.iter().flat_map(|table| match table.source {
            Source::Mapped(bytes) => bytes.iter().copied(),
            other => panic!("{other:?}"),
        });
        let joint = (shape, bytes.collect());
        Self {
            joint,
            settings: (settings.into_iter())
                .map(|(key, value)| (format!("deepseek41.{key}"), value))
                .collect(),
            gates,
            flat,
        }
    }

    fn metadata(&self) -> Metadata {
        self.settings.iter().cloned().collect()
    }

    /// The settings, with `key` set to `value`; `None` removes it.
    fn changed(&self, key: &str, value: Option<Value>) -> Metadata {
        let key = format!("deepseek41.{key}");
        let mut settings: Vec<_> = (self.settings.iter())
            .filter(|(k, _)| *k != key)
            .cloned()
            .collect();
        settings.extend(value.map(|value| (key, value)));
        settings.into_iter().collect()
    }

    /// A loader of the tiny model in the newer layout, with `settings`.
    fn loader<'a>(&'a self, tiny: &'a Reference, settings: &'a Metadata) -> Loader<'a> {
        let gguf = tiny.gguf();
        let lookup = move |name: &str| {
            if OLDER_ONLY.iter().any(|only| name.ends_with(only)) {
                return None;
            }
            if name == JOINT_TABLE {
                let table = gguf.tensor("blk.1.engram_embd.weight")?;
                let (shape, bytes) = &self.joint;
                let source = Source::Mapped(bytes);
                return Some(TensorRef {
                    shape,
                    source,
                    ..table
                });
            }
            if let Some(layer) = name.strip_suffix(".engram_kv.weight") {
                return gguf.tensor(&format!("{layer}.engram_wkv.weight"));
            }
            if let Some((_, bytes)) = self.gates.iter().find(|(gate, _)| gate == name) {
                let q = gguf.tensor(&name.replace("engram_gate", "engram_q"))?;
                return Some(TensorRef {
                    kind: NumberFormat::F32,
                    shape: q.shape,
                    source: Source::Mapped(bytes),
                });
            }
            let tensor = gguf.tensor(name)?;
            if name.ends_with(".attn_output_a.weight") {
                return Some(TensorRef {
                    shape: &self.flat,
                    ..tensor
                });
            }
            Some(tensor)
        };
        Loader::of(Tensors::found_by(Box::new(lookup)), settings, tiny.config())
    }
}

#[test]
fn the_hash_tables_read_alike_from_settings_and_from_tensors() {
    let tiny = Reference::open("tiny.gguf");
    let newer = Newer::of(&tiny);
    let settings = newer.metadata();
    let older = Loader::new(tiny.gguf(), tiny.config()).ngram_hash();
    let from_settings = newer.loader(&tiny, &settings).ngram_hash();
    assert_eq!(
        format!("{:?}", from_settings.unwrap().unwrap()),
        format!("{:?}", older.unwrap().unwrap())
    );
}

#[test]
fn every_layer_of_the_newer_layout_loads_as_the_older() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let newer = Newer::of(&tiny);
    let settings = newer.metadata();
    let (older, newer) = (
        Loader::new(tiny.gguf(), config.clone()),
        newer.loader(&tiny, &settings),
    );
    let ngrams = older.ngram_hash().unwrap().unwrap();
    let hashes = ngrams.hash(
        &[TokenId(5), TokenId(7), TokenId(11)],
        &mut Lookback::default(),
    );
    for layer in 0..config.layers.len() {
        newer.attention(layer).unwrap();
        newer.moe(layer).unwrap();
        // Each group of the output projection is the same rows of the same bytes.
        let sizes = &config.attention;
        let width = sizes.heads * sizes.head_dim / sizes.out_groups;
        let groups = |loader: &Loader| {
            let name = format!("blk.{layer}.attn_output_a.weight");
            let groups =
                loader
                    .tensors
                    .stacked_weights(&name, width, sizes.out_rank, sizes.out_groups);
            let shown = groups.unwrap().into_iter().map(|weights| match weights {
                Weights::Mapped(m) => (m.kind(), m.rows(), m.cols(), m.bytes().as_ptr_range()),
                other => panic!("{other:?}"),
            });
            shown.collect::<Vec<_>>()
        };
        assert_eq!(groups(&newer), groups(&older), "layer {layer}");
        let (Some(mut a), Some(mut b)) = (
            older.engram(layer, &ngrams).unwrap(),
            newer.engram(layer, &ngrams).unwrap(),
        ) else {
            assert!(!config.layers[layer].engram, "layer {layer}");
            continue;
        };
        read_in(tiny.gguf(), [a.weights_mut(), b.weights_mut()].into_iter()).unwrap();
        let width = config.hyper.copies * config.dim;
        let stream: Vec<f32> = (0..3 * width)
            .map(|i| (f32::from(u16::try_from(i).unwrap()) * 0.37).sin())
            .collect();
        let (mut sa, mut sb) = (stream.clone(), stream);
        a.apply(&hashes, &mut sa);
        b.apply(&hashes, &mut sb);
        let bits = |s: &[f32]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&sb), bits(&sa), "layer {layer}");
    }
}

#[test]
fn a_hash_setting_of_the_wrong_length_is_named() {
    let tiny = Reference::open("tiny.gguf");
    let newer = Newer::of(&tiny);
    for key in [
        "engram.token_map",
        "ple.layer_multipliers",
        "ple.head_vocab_sizes",
        "ple.head_offsets",
    ] {
        let full = format!("deepseek41.{key}");
        let (_, Value::Array(values)) = newer.settings.iter().find(|(k, _)| *k == full).unwrap()
        else {
            panic!("{key}");
        };
        let shorter = Value::Array(values[1..].to_vec());
        let settings = newer.changed(key, Some(shorter));
        let error = newer.loader(&tiny, &settings).ngram_hash().unwrap_err();
        let LoadError::Config(ConfigError::Count {
            key: at,
            found,
            expected,
        }) = &error
        else {
            panic!("{key}: {error}");
        };
        assert_eq!(
            (at.as_str(), *found, *expected),
            (full.as_str(), values.len() - 1, values.len())
        );
        let settings = newer.changed(key, None);
        let error = newer.loader(&tiny, &settings).ngram_hash().unwrap_err();
        assert!(
            matches!(&error, LoadError::Config(ConfigError::Missing { keys }) if *keys == [full]),
            "{error}"
        );
    }
}

#[test]
fn hash_setting_values_out_of_range_are_named() {
    let tiny = Reference::open("tiny.gguf");
    let newer = Newer::of(&tiny);
    let cases = [
        ("ple.head_vocab_sizes", 3, 0),
        ("ple.layer_multipliers", 1, u64::MAX),
        ("ple.head_offsets", 2, u64::MAX),
    ];
    for (key, index, value) in cases {
        let full = format!("deepseek41.{key}");
        let (_, Value::Array(values)) = newer.settings.iter().find(|(k, _)| *k == full).unwrap()
        else {
            panic!("{key}");
        };
        let mut values = values.clone();
        values[index] = Value::U64(value);
        let settings = newer.changed(key, Some(Value::Array(values)));
        let error = newer.loader(&tiny, &settings).ngram_hash().unwrap_err();
        let LoadError::Config(ConfigError::Value {
            key: at,
            index: found,
            value: held,
            ..
        }) = &error
        else {
            panic!("{key}: {error}");
        };
        assert_eq!((at.as_str(), *found, *held), (full.as_str(), index, value));
    }
}

#[test]
fn a_tensor_missing_under_both_names_is_named_by_both() {
    let tiny = Reference::open("tiny.gguf");
    let ngrams = Loader::new(tiny.gguf(), tiny.config())
        .ngram_hash()
        .unwrap()
        .unwrap();
    let swaps = [
        ("blk.1.engram_wkv.weight", None),
        ("blk.4.engram_q.weight", None),
    ];
    let loader = swapped(&tiny, tiny.config(), &swaps);
    for (layer, want) in [
        (1, "blk.1.engram_kv.weight or blk.1.engram_wkv.weight"),
        (4, "blk.4.engram_gate.weight or blk.4.engram_q.weight"),
    ] {
        let error = loader.engram(layer, &ngrams).unwrap_err();
        assert_eq!(error.to_string(), format!("the model has no tensor {want}"));
    }
}

#[test]
fn every_layer_of_the_tiny_model_loads() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let loader = Loader::new(tiny.gguf(), config.clone());
    assert_eq!(loader.vocab().unwrap(), 300);
    assert_eq!(loader.embedding().unwrap().rows(), 300);
    assert_eq!(loader.head().unwrap().1.rows(), 300);
    let ngrams = loader.ngram_hash().unwrap().unwrap();
    for (layer, settings) in config.layers.iter().enumerate() {
        loader.attention(layer).unwrap();
        loader.hyper(layer, Sublayer::Attention).unwrap();
        loader.hyper(layer, Sublayer::FeedForward).unwrap();
        loader.norms(layer).unwrap();
        loader.moe(layer).unwrap();
        let engram = loader.engram(layer, &ngrams).unwrap();
        assert_eq!(engram.is_some(), settings.engram, "layer {layer}");
    }
}

/// The tiny files mix their streams for their sublayers alone; a mix of the head's own is found by
/// its name, wherever it stands.
#[test]
fn a_mix_of_the_heads_own_is_named() {
    for file in ["tiny.gguf", "draft.gguf", "dfly2-draft.gguf"] {
        mixes_for_sublayers(Reference::open(file).gguf()).unwrap();
    }
    for own in ["output_hc_fn.weight", "blk.2.hc_head_base.weight"] {
        let names = ["blk.0.hc_attn_fn.weight", own, "blk.0.hc_ffn_scale.weight"];
        assert_eq!(head_mix(names.into_iter()), Some(own));
    }
}

#[test]
fn a_missing_tensor_is_named() {
    let tiny = Reference::open("tiny.gguf");
    let name = "blk.2.attn_compressor_kv.weight";
    let swaps = [(name, None)];
    let error = swapped(&tiny, tiny.config(), &swaps)
        .attention(2)
        .unwrap_err();
    assert!(
        matches!(&error, LoadError::Tensor(TensorError::Missing(missing)) if *missing == [name])
    );
    assert_eq!(error.to_string(), format!("the model has no tensor {name}"));
}

/// Loads one part of a model, for its error.
type Load = fn(&Loader, &NgramHash) -> Result<(), LoadError>;

#[test]
fn a_misshapen_tensor_is_named() {
    let tiny = Reference::open("tiny.gguf");
    let ngrams = Loader::new(tiny.gguf(), tiny.config())
        .ngram_hash()
        .unwrap()
        .unwrap();
    let cases: [(&str, &str, Load); 4] = [
        ("blk.0.attn_q_a.weight", "blk.0.attn_q_b.weight", |l, _| {
            l.attention(0).map(drop)
        }),
        (
            "blk.0.attn_output_a.weight",
            "blk.0.attn_q_a.weight",
            |l, _| l.attention(0).map(drop),
        ),
        ("token_embd.weight", "blk.0.attn_q_b.weight", |l, _| {
            l.embedding().map(drop)
        }),
        (
            "blk.1.engram_embd.weight",
            "blk.1.engram_wkv.weight",
            |l, n| l.engram(1, n).map(drop),
        ),
    ];
    for (name, substitute, load) in cases {
        let tensor = tiny.gguf().tensor(substitute).unwrap();
        let swaps = [(name, Some(tensor))];
        let error = load(&swapped(&tiny, tiny.config(), &swaps), &ngrams).unwrap_err();
        let LoadError::Tensor(TensorError::Shape {
            name: at, found, ..
        }) = &error
        else {
            panic!("{name}: {error}");
        };
        assert_eq!((at.as_str(), found.as_slice()), (name, tensor.shape.dims()));
    }
}

#[test]
fn an_engram_table_short_of_its_hashes_is_named() {
    let tiny = Reference::open("tiny.gguf");
    let name = "blk.4.engram_embd.weight";
    let shorter = tiny.gguf().tensor("blk.1.engram_embd.weight").unwrap();
    let swaps = [(name, Some(shorter))];
    let loader = swapped(&tiny, tiny.config(), &swaps);
    let ngrams = loader.ngram_hash().unwrap().unwrap();
    let error = loader.engram(4, &ngrams).unwrap_err();
    let LoadError::Tensor(TensorError::Short {
        name: at,
        rows,
        reach,
    }) = error
    else {
        panic!("{error}");
    };
    assert_eq!((at.as_str(), rows as u64), (name, shorter.shape.dims()[1]));
    assert_eq!(reach, ngrams.reach(1));
    assert!(rows < reach);
}

#[test]
fn tensors_of_the_wrong_type_are_named() {
    let tiny = Reference::open("tiny.gguf");
    let as_kind = |name, kind| TensorRef {
        kind,
        ..tiny.gguf().tensor(name).unwrap()
    };
    let map = "engram_token_map.weight";
    let swaps = [(map, Some(as_kind(map, NumberFormat::F32)))];
    let error = swapped(&tiny, tiny.config(), &swaps)
        .ngram_hash()
        .unwrap_err();
    assert!(
        matches!(&error, LoadError::Tensor(TensorError::Integers { name, found: NumberFormat::F32 }) if name == map)
    );
    // A vector, a matrix and a stack of matrices, each decoded differently.
    let ngrams = Loader::new(tiny.gguf(), tiny.config())
        .ngram_hash()
        .unwrap()
        .unwrap();
    let cases: [(&str, Load); 3] = [
        ("blk.0.attn_sinks.weight", |l, _| l.attention(0).map(drop)),
        ("blk.0.attn_q_a.weight", |l, _| l.attention(0).map(drop)),
        ("blk.0.ffn_gate_exps.weight", |l, _| l.moe(0).map(drop)),
    ];
    for (name, load) in cases {
        let swaps = [(name, Some(as_kind(name, NumberFormat::I32)))];
        let error = load(&swapped(&tiny, tiny.config(), &swaps), &ngrams).unwrap_err();
        assert!(
            matches!(&error, LoadError::Tensor(TensorError::Matrix { name: at, .. }) if at == name),
            "{error}"
        );
        assert_eq!(
            error.to_string(),
            format!("tensor {name}: I32 values cannot be decoded")
        );
    }
}

#[test]
fn a_model_without_an_engram_hashes_nothing() {
    let tiny = Reference::open("tiny.gguf");
    let mut config = tiny.config();
    config.engram = None;
    for layer in &mut config.layers {
        layer.engram = false;
    }
    assert!(swapped(&tiny, config, &[]).ngram_hash().unwrap().is_none());
}

#[test]
fn a_pad_token_outside_the_vocabulary_is_refused() {
    let tiny = Reference::open("tiny.gguf");
    let mut config = tiny.config();
    config.engram.as_mut().unwrap().pad = TokenId(300);
    let error = swapped(&tiny, config, &[]).ngram_hash().unwrap_err();
    assert!(
        matches!(
            error,
            LoadError::Pad {
                pad: 300,
                vocab: 300
            }
        ),
        "{error}"
    );
}

proptest! {
    /// A hash table value out of its range is refused, naming the table, the index and the value.
    #[test]
    fn hash_table_values_out_of_range_are_named(
        table in 0_usize..3,
        index in 0_usize..8,
        below in 1_i64..100,
    ) {
        let tiny = Reference::open("tiny.gguf");
        let (name, least) = [
            ("engram_token_map.weight", 0),
            ("engram_primes.weight", 1),
            ("engram_offsets.weight", 0),
        ][table];
        let value = least - below;
        let original = tiny.gguf().tensor(name).unwrap();
        let mut bytes = original.mapped().unwrap().to_vec();
        if original.kind == NumberFormat::I32 {
            let value = i32::try_from(value).unwrap();
            bytes[index * 4..(index + 1) * 4].copy_from_slice(&value.to_le_bytes());
        } else {
            bytes[index * 8..(index + 1) * 8].copy_from_slice(&value.to_le_bytes());
        }
        let swaps = [(name, Some(TensorRef { source: Source::Mapped(&bytes), ..original }))];
        let error = swapped(&tiny, tiny.config(), &swaps).ngram_hash().unwrap_err();
        let LoadError::Tensor(TensorError::Value { name: at, index: found, value: held, .. }) = &error else {
            panic!("{error}");
        };
        prop_assert_eq!((at.as_str(), *found, *held), (name, index, value));
    }
}

/// The model places every weight it multiplies once all are loaded, and its experts with those of
/// other networks.
#[test]
fn the_loader_leaves_every_multiplied_weight_in_the_file() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let loader = Loader::new(tiny.gguf(), config);
    let moe = format!("{:?}", loader.moe(0).unwrap());
    assert_eq!(placed(&moe), (0, 0, 4), "{moe}");
    let attention = format!("{:?}", loader.attention(2).unwrap());
    let (gpu, host, mapped) = placed(&attention);
    assert!((gpu, host) == (0, 0) && mapped > 0, "{attention}");
    let head = format!("{:?}", loader.head().unwrap().1);
    assert_eq!(placed(&head), (0, 0, 1));
    let hyper = format!("{:?}", loader.hyper(0, Sublayer::Attention).unwrap());
    assert_eq!(placed(&hyper), (0, 0, 1));
}
