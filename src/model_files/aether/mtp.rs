//! The next-token layer of Basalt's files, which lies in sections of its own under the names of the model's release: it
//! is listed under those of GGUF, as the layer after the model's own.

#[cfg(test)]
mod tests;

use super::{AetherProblem, Sections, numbers, part, size, tensor, whole};
use crate::model_files::{Held, NumberFormat, Order, Parsed, Shape};
use crate::quant::basalt::Form;
use serde_json::{Map, Value as Json, json};

/// The architecture whose next-token layer it is.
const ARCHITECTURE: &str = "qwen4exp";

/// The sections of the layer: its tensors but those of the experts, their list, and the experts.
const DENSE: &str = "mtp/dense";
const INDEX: &str = "mtp/dense.index";
const EXPERTS: &str = "mtp/experts";

/// What the names of the layer's tensors start with in the sections of the whole model.
const ELSEWHERE: &str = "mtp.";

/// The layer's tensors by the names of the release, and by those of GGUF.
const NAMES: [(&str, &str); 26] = [
    ("pre_fc_norm_embedding", "nextn.enorm"),
    ("pre_fc_norm_hidden", "nextn.hnorm"),
    ("hyper_connection_mixer.hc_norm", "nextn.hc_head_norm"),
    (
        "hyper_connection_mixer.input_mix_weight_down",
        "nextn.hc_head_down",
    ),
    (
        "hyper_connection_mixer.input_mix_weight_up",
        "nextn.hc_head_up",
    ),
    ("attn_hyper_connection.hc_norm", "hc_attn_norm"),
    (
        "attn_hyper_connection.input_mix_weight_down",
        "hc_attn_down",
    ),
    (
        "attn_hyper_connection.block_inject_weight",
        "hc_attn_inject",
    ),
    ("attn_hyper_connection.input_mix_weight_up", "hc_attn_up"),
    ("mlp_hyper_connection.hc_norm", "hc_ffn_norm"),
    ("mlp_hyper_connection.input_mix_weight_down", "hc_ffn_down"),
    ("mlp_hyper_connection.block_inject_weight", "hc_ffn_inject"),
    ("mlp_hyper_connection.input_mix_weight_up", "hc_ffn_up"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.indexer.q_layernorm", "indexer.q_norm"),
    ("self_attn.indexer.k_layernorm", "indexer.k_norm"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
];

/// The matrices of a token's embedding and of the hidden state before it, which GGUF holds side by side.
const PAIR: [&str; 2] = ["fc_embedding", "fc_hidden"];

/// The rows of the indexer's queries and then of its keys, in one matrix.
const QUERIES_KEYS: &str = "self_attn.indexer.index_qk_proj";

/// Adds the next-token layer of `sections` to `tensors` and tells of it in `settings`; gives the sections that hold it,
/// if yas can read them.
// TODO: score only the tokens of `mtp/draft_vocab` for drafts, and the conversation's own, as Basalt does.
pub(super) fn add(
    sections: &Sections,
    settings: &mut Map<String, Json>,
    tensors: &mut Vec<Parsed>,
) -> Option<[&'static str; 3]> {
    let of_it = settings.get("general.architecture").and_then(Json::as_str) == Some(ARCHITECTURE);
    if !of_it || sections.find(INDEX).is_none() {
        return None;
    }
    let trunk = usize::try_from(setting(settings, "block_count").ok()?).ok()?;
    // Those in the sections of the whole model, which leave the list of its tensors.
    let elsewhere: Vec<Parsed> = tensors
        .extract_if(.., |tensor| tensor.name.starts_with(ELSEWHERE))
        .collect();
    let layer = layer(sections, settings, trunk, elsewhere);
    let layer = layer
        .inspect_err(|err| tracing::warn!("cannot read the file's next-token layer: {err}"))
        .ok()?;
    tensors.extend(layer);
    count(settings, trunk);
    Some([DENSE, INDEX, EXPERTS])
}

/// The setting `name` of the model's architecture.
fn setting(settings: &Map<String, Json>, name: &str) -> Result<u64, AetherProblem> {
    let key = format!("{ARCHITECTURE}.{name}");
    let value = settings.get(&key).and_then(Json::as_u64);
    value.ok_or(AetherProblem::Setting(key))
}

/// The tensors of the next-token layer, `elsewhere` those that lie outside its sections, as layer `number`.
fn layer(
    sections: &Sections,
    settings: &Map<String, Json>,
    number: usize,
    elsewhere: Vec<Parsed>,
) -> Result<Vec<Parsed>, AetherProblem> {
    let within = sections.range(DENSE)?;
    let named = |own: &str| format!("blk.{number}.{own}.weight");
    let mut held = elsewhere;
    for tensor in &mut held {
        tensor.name = tensor.name[ELSEWHERE.len()..].to_owned();
    }
    for line in sections.text(INDEX)?.lines() {
        let unread = || AetherProblem::Index(line.to_owned());
        let mut words = line.split(' ');
        let (name, kind) = words.next().zip(words.next()).ok_or_else(unread)?;
        let kind = match kind {
            "f32" => NumberFormat::F32,
            "bf16" => NumberFormat::BF16,
            "q8_0" => NumberFormat::Q8_0,
            _ => return Err(unread()),
        };
        let Some([rows, cols, start, bytes]) =
            numbers::<usize>(words).and_then(|all| <[usize; 4]>::try_from(all).ok())
        else {
            return Err(unread());
        };
        let dims = [cols, rows].map(|dim| dim as u64);
        if size(kind, &dims) != Some(bytes) {
            return Err(AetherProblem::Shape(name.to_owned()));
        }
        held.push(tensor(name.to_owned(), kind, &dims, (&within, start))?);
    }
    let mut take = |name: &'static str| {
        let own = |tensor: &Parsed| tensor.name.strip_suffix(".weight") == Some(name);
        let at = held.iter().position(own);
        at.map(|at| held.swap_remove(at))
            .ok_or(AetherProblem::Tensor(name))
    };
    let mut layer = Vec::with_capacity(NAMES.len() + 3);
    for (theirs, own) in NAMES {
        let name = named(own);
        layer.push(Parsed {
            name,
            ..take(theirs)?
        });
    }
    let [left, right] = [take(PAIR[0])?, take(PAIR[1])?];
    layer.push(side_by_side(named("nextn.eh_proj"), left, right)?);
    let heads = setting(settings, "attention.indexer.head_count")?;
    let both = take(QUERIES_KEYS)?;
    layer.extend(queries_keys(
        both,
        heads,
        ["q", "k"].map(|of| named(&format!("indexer.{of}_proj"))),
    )?);
    if let Some(unknown) = held.first() {
        return Err(AetherProblem::Elsewhere(unknown.name.clone()));
    }
    let [experts, hidden, width] = [
        setting(settings, "expert_count")?,
        setting(settings, "expert_feed_forward_length")?,
        setting(settings, "embedding_length")?,
    ];
    let within = sections.range(EXPERTS)?;
    let experts = usize::try_from(experts).unwrap_or(usize::MAX);
    let bytes = within.len().checked_div(experts).unwrap_or(0);
    for expert in 0..experts {
        let named = |part: &str| format!("blk.{number}.ffn_{part}.{expert}.weight");
        let held = part(&within, expert * bytes, bytes);
        let matrices = held.and_then(|held| whole(Form::Q2, &held, [hidden, width], named));
        layer.extend(matrices.ok_or_else(|| AetherProblem::Shape(EXPERTS.to_owned()))?);
    }
    Ok(layer)
}

/// Whether the file holds the blocks of `tensor` one after another.
fn in_blocks(tensor: &Parsed) -> bool {
    matches!(tensor.held, Held::Blocks(Order::Blocks))
}

/// The matrix `name` whose rows are those of `left`, each with that of `right` after it.
fn side_by_side(name: String, left: Parsed, right: Parsed) -> Result<Parsed, AetherProblem> {
    if !(in_blocks(&left) && in_blocks(&right))
        || (left.kind, &left.shape) != (right.kind, &right.shape)
    {
        return Err(AetherProblem::Shape(right.name));
    }
    let mut dims = left.shape.dims().to_vec();
    dims[0] *= 2;
    Ok(Parsed {
        name,
        kind: left.kind,
        shape: Shape::from(dims),
        bytes: left.bytes,
        held: Held::Halves { right: right.bytes },
    })
}

/// The matrices of the queries of `heads` heads and of the keys of one, whose rows `both` holds, by their `names`.
fn queries_keys(
    both: Parsed,
    heads: u64,
    names: [String; 2],
) -> Result<[Parsed; 2], AetherProblem> {
    let (&[cols, rows], true) = (both.shape.dims(), in_blocks(&both)) else {
        return Err(AetherProblem::Shape(both.name));
    };
    let head = rows / (heads + 1);
    let mut within = both.bytes.clone();
    let mut parts = names
        .into_iter()
        .zip([heads * head, head])
        .map(|(name, rows)| {
            let own = tensor(name, both.kind, &[cols, rows], (&within, 0))?;
            within.start = own.bytes.end;
            Ok(own)
        });
    match (parts.next(), parts.next()) {
        (Some(queries), Some(keys)) if head * (heads + 1) == rows => Ok([queries?, keys?]),
        _ => Err(AetherProblem::Shape(both.name)),
    }
}

/// Counts the next-token layer in `settings` after the `trunk` layers of the model: one that attends.
fn count(settings: &mut Map<String, Json>, trunk: usize) {
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    settings.insert(key("block_count"), json!(trunk + 1));
    settings.insert(key("nextn_predict_layers"), json!(1));
    let mut list = |name: &str, own: fn(&[Json]) -> Json| {
        if let Some(Json::Array(layers)) = settings.get_mut(&key(name)) {
            layers.truncate(trunk);
            let own = own(layers);
            layers.push(own);
        }
    };
    list("attention.recurrent_layers", |_| json!(false));
    // The ratio of the last layer that attends.
    list("attention.compress_ratios", |ratios| {
        let attends = ratios.iter().rev().find(|ratio| ratio.as_u64() != Some(0));
        attends.cloned().unwrap_or_else(|| json!(0))
    });
}
