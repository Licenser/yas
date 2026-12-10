use super::{LoadError, Loader, Sublayer};
use crate::deepseek41::config::Config;
use crate::deepseek41::engram::NgramHash;
use crate::deepseek41::fixture::Reference;
use crate::gguf::{GgmlType, TensorRef};
use crate::gpu::{Gpu, GpuError};
use crate::tokens::TokenId;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The GPU with the most memory, shared by the tests of this process.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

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
    Loader::with_lookup(gguf, Box::new(lookup), config)
}

#[test]
fn every_layer_of_the_tiny_model_loads() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let loader = Loader::new(tiny.gguf(), config.clone());
    assert_eq!(loader.vocab().unwrap(), 300);
    assert_eq!(loader.embedding().unwrap().matrix().rows(), 300);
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

#[test]
fn a_missing_tensor_is_named() {
    let tiny = Reference::open("tiny.gguf");
    let name = "blk.2.attn_compressor_kv.weight";
    let swaps = [(name, None)];
    let error = swapped(&tiny, tiny.config(), &swaps)
        .attention(2)
        .unwrap_err();
    assert!(matches!(&error, LoadError::Missing(missing) if missing == name));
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
    let cases: [(&str, &str, Load); 3] = [
        ("blk.0.attn_q_a.weight", "blk.0.attn_q_b.weight", |l, _| {
            l.attention(0).map(drop)
        }),
        ("token_embd.weight", "output_norm.weight", |l, _| {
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
        let LoadError::Shape {
            name: at, found, ..
        } = &error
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
    let LoadError::Short {
        name: at,
        rows,
        reach,
    } = error
    else {
        panic!("{error}");
    };
    assert_eq!((at.as_str(), rows), (name, shorter.shape.dims()[1]));
    assert_eq!(reach, ngrams.reach(1));
    assert!(usize::try_from(rows).unwrap() < reach);
}

#[test]
fn tensors_of_the_wrong_type_are_named() {
    let tiny = Reference::open("tiny.gguf");
    let as_kind = |name, kind| TensorRef {
        kind,
        ..tiny.gguf().tensor(name).unwrap()
    };
    let map = "engram_token_map.weight";
    let swaps = [(map, Some(as_kind(map, GgmlType::F32)))];
    let error = swapped(&tiny, tiny.config(), &swaps)
        .ngram_hash()
        .unwrap_err();
    assert!(matches!(&error, LoadError::Integers { name, found: GgmlType::F32 } if name == map));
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
        let swaps = [(name, Some(as_kind(name, GgmlType::I32)))];
        let error = load(&swapped(&tiny, tiny.config(), &swaps), &ngrams).unwrap_err();
        assert!(
            matches!(&error, LoadError::Matrix { name: at, .. } if at == name),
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
        let mut bytes = original.bytes.to_vec();
        if original.kind == GgmlType::I32 {
            let value = i32::try_from(value).unwrap();
            bytes[index * 4..(index + 1) * 4].copy_from_slice(&value.to_le_bytes());
        } else {
            bytes[index * 8..(index + 1) * 8].copy_from_slice(&value.to_le_bytes());
        }
        let swaps = [(name, Some(TensorRef { bytes: &bytes, ..original }))];
        let error = swapped(&tiny, tiny.config(), &swaps).ngram_hash().unwrap_err();
        let LoadError::Value { name: at, index: found, value: held, .. } = &error else {
            panic!("{error}");
        };
        prop_assert_eq!((at.as_str(), *found, *held), (name, index, value));
    }
}

#[test]
fn multiplied_weights_go_to_the_gpu_and_routed_experts_stay_in_the_file() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    let loader = Loader::new(tiny.gguf(), config).onto(&GPU);
    // The router and the shared expert's three matrices go; each routed expert's three stay.
    let moe = format!("{:?}", loader.moe(0).unwrap());
    assert_eq!(placed(&moe), (4, 0, 3 * experts), "{moe}");
    let attention = format!("{:?}", loader.attention(0).unwrap());
    assert_eq!(
        placed(&attention).1 + placed(&attention).2,
        0,
        "{attention}"
    );
    assert_eq!(
        placed(&format!("{:?}", loader.head().unwrap().1)),
        (1, 0, 0)
    );
    let hyper = loader.hyper(0, Sublayer::Attention).unwrap();
    assert_eq!(placed(&format!("{hyper:?}")), (1, 0, 0));
}

#[test]
fn without_a_gpu_multiplied_weights_go_into_memory_and_routed_experts_stay_in_the_file() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    let loader = Loader::new(tiny.gguf(), config);
    let moe = format!("{:?}", loader.moe(0).unwrap());
    assert_eq!(placed(&moe), (0, 4, 3 * experts), "{moe}");
    assert_eq!(
        placed(&format!("{:?}", loader.head().unwrap().1)),
        (0, 1, 0)
    );
}

/// The loader reads what it places on the GPU from the model's files.
#[test]
fn weights_outside_the_models_files_do_not_load_onto_the_gpu() {
    let tiny = Reference::open("tiny.gguf");
    let name = "blk.0.attn_q_a.weight";
    let original = tiny.gguf().tensor(name).unwrap();
    let bytes = original.bytes.to_vec();
    let swaps = [(
        name,
        Some(TensorRef {
            bytes: &bytes,
            ..original
        }),
    )];
    let error = swapped(&tiny, tiny.config(), &swaps)
        .onto(&GPU)
        .attention(0)
        .unwrap_err();
    assert!(
        matches!(&error, LoadError::Gpu { name: at, source: GpuError::Read(_) } if at == name),
        "{error}"
    );
}

#[test]
fn weights_of_a_type_without_a_gpu_kernel_stay_on_the_host() {
    let tiny = Reference::open("tiny.gguf");
    let name = "blk.0.attn_q_a.weight";
    // F16 takes the BF16 tensor's bytes, and only the CPU decodes it.
    let f16 = TensorRef {
        kind: GgmlType::F16,
        ..tiny.gguf().tensor(name).unwrap()
    };
    let swaps = [(name, Some(f16))];
    let loader = swapped(&tiny, tiny.config(), &swaps).onto(&GPU);
    let attention = format!("{:?}", loader.attention(0).unwrap());
    assert_eq!(placed(&attention).1, 1, "{attention}");
}
