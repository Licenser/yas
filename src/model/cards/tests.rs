use super::{Alike, CardTimes, Routing, TokenWork};
use crate::alone::prices::{Price, Product};
use crate::experts::profile::Profile;
use crate::gpu::links::Link;
use crate::gpu::{Bytes, Ordinal};
use crate::model_files::NumberFormat;
use crate::model_files::fixture::{model, spec};
use crate::stats::BytesPerSecond;
use std::time::Duration;
use yas_plan::units;

/// Zeros for `values` values in `kind`.
fn zeros(kind: NumberFormat, values: usize) -> Vec<u8> {
    let layout = kind.layout();
    vec![0; values / layout.block * layout.bytes]
}

/// A model's tokens go over its dense matrices, but over no table, router or matrix that only drafts; experts count by
/// themselves, by their most common sizes.
#[test]
fn a_tokens_work_is_what_it_multiplies() {
    let of = |name: &str, kind, dims: &[u64]| {
        let values: u64 = dims.iter().product();
        spec(
            name,
            kind,
            dims,
            zeros(kind, usize::try_from(values).unwrap()),
        )
    };
    let tensors = [
        of("token_embd.weight", NumberFormat::Q4_K, &[256, 64]),
        of("output.weight", NumberFormat::Q8_K, &[256, 64]),
        of("output_norm.weight", NumberFormat::F32, &[256]),
        of("blk.0.attn_q.weight", NumberFormat::Q4_K, &[256, 32]),
        of("blk.1.attn_q.weight", NumberFormat::Q4_K, &[256, 32]),
        of("blk.1.ffn_gate_inp.weight", NumberFormat::F32, &[256, 4]),
        of("blk.1.attn_k.weight", NumberFormat::Q6_K, &[256, 2]),
        of(
            "blk.1.ffn_up_exps.weight",
            NumberFormat::Q2_K,
            &[256, 512, 4],
        ),
        of(
            "blk.1.ffn_down_exps.weight",
            NumberFormat::Q2_K,
            &[512, 256, 4],
        ),
        of("blk.2.attn_q.weight", NumberFormat::Q4_K, &[256, 32]),
    ];
    let work = TokenWork::of(&model(&[], &tensors), |name| name.starts_with("blk.2."));
    let alike = |kind: NumberFormat, count, values| Alike {
        kind,
        count,
        bytes: Bytes(zeros(kind, values).len()),
    };
    // The matrix of a type that few weights have counts with the most common one.
    let mut most = alike(NumberFormat::Q8_K, 2, 256 * 64);
    most.bytes.0 += zeros(NumberFormat::Q6_K, 256 * 2).len();
    assert_eq!(
        work.dense,
        [most, alike(NumberFormat::Q4_K, 2, 2 * 256 * 32)]
    );
    let experts = Product::Picked {
        kind: NumberFormat::Q2_K,
        hidden: 512,
        dim: 256,
    };
    assert_eq!(work.picked, Some(experts));
}

/// A card's time for the dense weights is that of all their types, each by its own price.
#[test]
fn dense_weights_take_what_their_types_take() {
    let alike = |kind, count, bytes| Alike {
        kind,
        count,
        bytes: Bytes(bytes),
    };
    let work = TokenWork {
        dense: vec![
            alike(NumberFormat::Q4_K, 10, 1 << 30),
            alike(NumberFormat::Q8_K, 1, 1 << 29),
        ],
        picked: None,
    };
    let price = |start, each_gib| Price { start, each_gib };
    let prices = [
        (Product::Dense(NumberFormat::Q4_K), price(2.0, 1000.0)),
        (Product::Dense(NumberFormat::Q8_K), price(4.0, 3000.0)),
    ];
    let link = Link {
        to_card: BytesPerSecond(12e9),
        from_card: BytesPerSecond(12e9),
        to_card_among: BytesPerSecond(6e9),
    };
    let times = CardTimes::of(
        Ordinal(1),
        &work,
        &prices,
        link,
        [40, 20].map(Duration::from_micros),
    );
    assert_eq!(times.dense, Duration::from_micros(20 + 1000 + 4 + 1500));
    assert_eq!(times.dense_read, Duration::ZERO);
    assert_eq!((times.gpu, times.picked), (Ordinal(1), None));
}

/// GLADOS sees the experts of each layer that has some by their bytes, without those that only draft, and as likely as
/// they were picked before; those of a layer that no profile counts lean to the first.
#[test]
fn experts_are_as_likely_as_they_were_picked() {
    let layer = |blk: usize, kind, dims: [u64; 3]| {
        let values: u64 = dims.iter().product();
        let name = format!("blk.{blk}.ffn_down_exps.weight");
        spec(
            &name,
            kind,
            &dims,
            zeros(kind, usize::try_from(values).unwrap()),
        )
    };
    let tensors = [
        layer(3, NumberFormat::Q2_K, [256, 256, 4]),
        layer(10, NumberFormat::Q4_K, [256, 256, 4]),
        layer(11, NumberFormat::Q4_K, [256, 256, 4]),
    ];
    let files = model(&[], &tensors);
    let profile = Profile::of_rows(4, [&[5, 0, 1, 2][..], &[0; 4]]);
    let routing = Routing {
        files: &files,
        layers: 2,
        experts: 4,
        picks: 2,
        profile: Some(&profile),
    };
    let seen = routing.model(|name| name.starts_with("blk.11."));
    let bytes = |kind| units::Bytes(zeros(kind, 256 * 256).len() as u64);
    assert_eq!(
        seen.expert_bytes,
        [bytes(NumberFormat::Q2_K), bytes(NumberFormat::Q4_K)]
    );
    let chances: Vec<f64> = seen.chances.iter().map(|chance| chance.0).collect();
    assert_eq!(chances[..4], [5.0, 0.0, 1.0, 2.0]);
    assert!(chances[4..].is_sorted_by(|one, next| one > next));
    assert!(seen.check().is_ok());
}
