//! The names of Mistral's own release of Mistral 5: the settings in `params.json`, the tensors numbered by
//! half-layers, a mixer or what follows it each counting as one. Experts go by the number of their mixer.

use super::{NamesError, tekken};
use crate::model_files::metadata::integer;
use crate::model_files::{Listing, MakeError, Metadata, Value};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

/// The setting that holds `params.json` whole.
pub(super) const PARAMETERS: &str = "nemochonk.params_json";

/// What the names of the next-token layer's tensors start with.
pub(super) const NEXT: &str = "mtp_layers.0";

/// How often a token updates a delta net's state.
const UPDATES: usize = 3;

/// The settings of `params.json` that yas reads.
#[derive(Deserialize)]
pub(super) struct Parameters {
    dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    hidden_dim: u32,
    norm_eps: f32,
    vocab_size: u32,
    max_position_embeddings: u32,
    hybrid_layer_pattern: String,
    ffn_type: String,
    squared_relu_tanh_clamp_scale: f32,
    nope: String,
    dsa: Indexing,
    pub(super) gdp: DeltaNet,
    pub(super) moe: Experts,
    residual: Residual,
}

#[derive(Deserialize)]
struct Indexing {
    head_dim: u32,
    n_heads: u32,
    norm_eps: f32,
    topk: u32,
}

#[derive(Deserialize)]
pub(super) struct DeltaNet {
    conv_kernel_size: u32,
    decay: Decay,
    n_qk_heads: usize,
    n_v_heads: usize,
    num_householder: usize,
    output_gate: String,
    qk_head_dim: usize,
    v_head_dim: usize,
}

#[derive(Deserialize)]
struct Decay {
    activation: String,
    lower_bound: Option<f32>,
}

#[derive(Deserialize)]
pub(super) struct Experts {
    expert_hidden_dim: u32,
    pub(super) expert_latent_dim: u32,
    #[serde(rename = "num_experts")]
    pub(super) count: u32,
    num_experts_per_tok: u32,
    #[serde(rename = "num_shared_experts")]
    shared: u32,
    renorm_strategy: String,
    routed_scale: f32,
    router_bias_space: String,
}

#[derive(Deserialize)]
struct Residual {
    wide_residual: Streams,
}

#[derive(Deserialize)]
struct Streams {
    num_residuals: u32,
    retention: Retention,
}

#[derive(Deserialize)]
struct Retention {
    max_forget: f32,
}

/// A layer of yas's: a mixer with its number, and the network after it with the one its tensors go by.
struct Layer {
    mixer: usize,
    attends: bool,
    feed: Option<(usize, Feed)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Feed {
    Dense,
    Experts,
}

/// Whether `metadata` and `tensors`, a model's or its next-token layer's alone, are named as here.
pub(super) fn names(metadata: &Metadata, tensors: &Listing) -> bool {
    let held = ["tok_embeddings.weight", "mtp_linear.weight"];
    metadata.get(PARAMETERS).is_some() && held.iter().any(|name| tensors.has(name))
}

/// The settings and tensors under the names yas reads.
pub(super) fn translate(
    metadata: &Metadata,
    tensors: &Listing,
) -> Result<(Metadata, Listing), NamesError> {
    let parameters = Parameters::of(metadata)?;
    let layers = layers(&parameters.hybrid_layer_pattern)?;
    let drafts = tensors.has("mtp_linear.weight");
    let kept = metadata.pairs().filter(|(key, _)| {
        ["general.", "tokenizer."]
            .iter()
            .any(|of| key.starts_with(of))
    });
    let mut settings: HashMap<String, Value> = kept.collect();
    settings.extend(parameters.settings(&layers, drafts));
    vocabulary(&mut settings);
    let mut names = Names {
        of: tensors,
        to: Listing::default(),
        parameters: &parameters,
    };
    names.model(&layers)?;
    Ok((settings.into_iter().collect(), names.to))
}

/// Has `settings` name the split of text that Mistral 5's vocabulary goes with, and list its merges whole,
/// as files name and list them in ways of their own.
fn vocabulary(settings: &mut HashMap<String, Value>) {
    let (Some(Value::Array(tokens)), Some(Value::Array(types))) = (
        settings.get("tokenizer.ggml.tokens"),
        settings.get("tokenizer.ggml.token_type"),
    ) else {
        return;
    };
    let texts: Vec<&str> = (tokens.iter())
        .map(|token| match token {
            Value::String(text) => text.as_str(),
            _ => "",
        })
        .collect();
    let plain = |rank: usize| types.get(rank).and_then(integer) == Some(1);
    let merges = tekken::merges(&texts, plain)
        .into_iter()
        .map(Value::String)
        .collect();
    settings.insert("tokenizer.ggml.merges".into(), Value::Array(merges));
    settings.insert(
        "tokenizer.ggml.pre".into(),
        Value::String("tekken-num3".into()),
    );
}

/// The layers that `pattern` writes, a character to each half-layer.
fn layers(pattern: &str) -> Result<Vec<Layer>, NamesError> {
    let mut layers: Vec<Layer> = Vec::new();
    for (number, half) in pattern.chars().enumerate() {
        let feed = match half {
            'M' | '*' => {
                layers.push(Layer {
                    mixer: number,
                    attends: half == '*',
                    feed: None,
                });
                continue;
            }
            '-' => Feed::Dense,
            'E' => Feed::Experts,
            _ => return Err(NamesError::Pattern(half)),
        };
        match layers.last_mut() {
            Some(layer) if layer.feed.is_none() => {
                let named = match feed {
                    Feed::Dense => number,
                    Feed::Experts => layer.mixer,
                };
                layer.feed = Some((named, feed));
            }
            _ => return Err(NamesError::Pattern(half)),
        }
    }
    Ok(layers)
}

impl Parameters {
    /// Those that `metadata` holds, of a model that yas runs.
    pub(super) fn of(metadata: &Metadata) -> Result<Self, NamesError> {
        let text = metadata.str(PARAMETERS).unwrap_or_default();
        let parameters: Self = serde_json::from_str(text)?;
        parameters.check()?;
        Ok(parameters)
    }

    /// How many half-layers the model has.
    pub(super) fn halves(&self) -> usize {
        self.hybrid_layer_pattern.chars().count()
    }

    /// The numbers of the half-layers that the tensors of the layers with experts go by.
    pub(super) fn routed(&self) -> Result<Vec<usize>, NamesError> {
        let layers = layers(&self.hybrid_layer_pattern)?;
        let feeds = layers.iter().filter_map(|layer| layer.feed);
        let routed = feeds.filter(|(_, feed)| *feed == Feed::Experts);
        Ok(routed.map(|(half, _)| half).collect())
    }

    /// The matrices of an attention layer's queries, keys and values, with their rows.
    pub(super) fn projections(&self) -> [(&'static str, usize); 3] {
        let [queries, own] =
            [self.n_heads, self.n_kv_heads].map(|n| n as usize * self.head_dim as usize);
        [("wq", queries), ("wk", own), ("wv", own)]
    }

    /// The matrices of an indexer's keys and of the weights of its heads, with their rows.
    pub(super) fn indexing(&self) -> [(&'static str, usize); 2] {
        let [keys, heads] = [self.dsa.head_dim, self.dsa.n_heads].map(|n| n as usize);
        [("indexer.wk", keys), ("indexer.weights_proj", heads)]
    }

    /// Checks what yas takes as given.
    fn check(&self) -> Result<(), NamesError> {
        let (gdp, moe) = (&self.gdp, &self.moe);
        let given = [
            ("network", &self.ffn_type, "squared_relu"),
            ("position encoding", &self.nope, "nope"),
            ("output gate", &gdp.output_gate, "mamba2"),
            ("decay", &gdp.decay.activation, "softplus"),
            ("router", &moe.renorm_strategy, "NORMALIZED_SIGMOID"),
        ];
        for (name, found, runs) in given {
            if found != runs {
                return Err(NamesError::Unsupported {
                    name,
                    found: found.clone(),
                    runs,
                });
            }
        }
        let numbers = [
            (
                "clamp",
                self.squared_relu_tanh_clamp_scale.to_string(),
                "16",
            ),
            ("updates a token", gdp.num_householder.to_string(), "3"),
            ("key heads", self.n_kv_heads.to_string(), "1"),
        ];
        for (name, found, runs) in numbers {
            if found != runs {
                return Err(NamesError::Unsupported { name, found, runs });
            }
        }
        Ok(())
    }

    /// The settings of a model of `layers`, with its next-token layer where it `drafts`.
    fn settings(&self, layers: &[Layer], drafts: bool) -> Vec<(String, Value)> {
        let count = |n: usize| Value::U32(u32::try_from(n).unwrap_or(u32::MAX));
        // The next-token layer follows the others; it attends and has experts.
        let each = |of: &dyn Fn(&Layer) -> u32, next: u32| {
            let next = drafts.then_some(next);
            Value::Array(layers.iter().map(of).chain(next).map(Value::U32).collect())
        };
        let width = |feed: Feed, width: u32| {
            move |layer: &Layer| match layer.feed {
                Some((_, own)) if own == feed => width,
                _ => 0,
            }
        };
        let (gdp, moe, dsa) = (&self.gdp, &self.moe, &self.dsa);
        let mut settings = vec![
            ("block_count", count(layers.len() + usize::from(drafts))),
            ("context_length", Value::U32(self.max_position_embeddings)),
            ("embedding_length", Value::U32(self.dim)),
            ("vocab_size", Value::U32(self.vocab_size)),
            (
                "feed_forward_length",
                each(&width(Feed::Dense, self.hidden_dim), 0),
            ),
            (
                "expert_feed_forward_length",
                each(
                    &width(Feed::Experts, moe.expert_hidden_dim),
                    moe.expert_hidden_dim,
                ),
            ),
            ("attention.head_count", Value::U32(self.n_heads)),
            (
                "attention.head_count_kv",
                each(&|layer| u32::from(layer.attends), 1),
            ),
            ("attention.key_length", Value::U32(self.head_dim)),
            ("attention.value_length", Value::U32(self.head_dim)),
            (
                "attention.layer_norm_rms_epsilon",
                Value::F32(self.norm_eps),
            ),
            ("attention.layer_norm_epsilon", Value::F32(dsa.norm_eps)),
            ("attention.indexer.head_count", Value::U32(dsa.n_heads)),
            ("attention.indexer.key_length", Value::U32(dsa.head_dim)),
            ("attention.indexer.top_k", Value::U32(dsa.topk)),
            ("expert_count", Value::U32(moe.count)),
            ("expert_used_count", Value::U32(moe.num_experts_per_tok)),
            ("expert_shared_count", Value::U32(moe.shared)),
            ("expert_weights_scale", Value::F32(moe.routed_scale)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_gating_func", Value::U32(2)),
            ("moe_latent_size", Value::U32(moe.expert_latent_dim)),
            (
                "router_bias_space",
                Value::String(moe.router_bias_space.clone()),
            ),
            ("ssm.conv_kernel", Value::U32(gdp.conv_kernel_size)),
            ("ssm.group_count", count(gdp.n_v_heads)),
            ("ssm.state_size", count(gdp.qk_head_dim)),
            ("ssm.time_step_rank", count(gdp.n_qk_heads)),
            ("ssm.inner_size", count(gdp.n_v_heads * gdp.v_head_dim)),
            (
                "hyper_connection.count",
                Value::U32(self.residual.wide_residual.num_residuals),
            ),
        ];
        if drafts {
            settings.push(("nextn_predict_layers", Value::U32(1)));
        }
        if let Some(least) = gdp.decay.lower_bound {
            settings.push(("ssm.decay_min", Value::F32(least)));
        }
        (settings.into_iter())
            .map(|(name, value)| (format!("nemochonk.{name}"), value))
            .collect()
    }
}

impl DeltaNet {
    /// The matrices of a delta net's inputs, with their rows: the first three make what its convolution takes.
    pub(super) fn inputs(&self) -> [(&'static str, usize); 6] {
        let [q, k, v] = self.convolved().map(|(_, rows)| rows);
        [
            ("wq", q),
            ("wk", k),
            ("wv", v),
            ("wo_gate", self.n_v_heads * self.v_head_dim),
            ("w_decay", self.n_v_heads),
            ("w_beta", self.n_v_heads * UPDATES),
        ]
    }

    /// The matrices of a delta net's convolution, with their rows.
    pub(super) fn convolved(&self) -> [(&'static str, usize); 3] {
        let values = self.n_v_heads * self.v_head_dim;
        [
            ("q_conv1d", self.n_qk_heads * self.qk_head_dim),
            ("k_conv1d", self.n_v_heads * UPDATES * self.qk_head_dim),
            ("v_conv1d", UPDATES * values),
        ]
    }
}

/// The logistic function.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Lists the tensors of a model under the names yas reads.
struct Names<'n> {
    of: &'n Listing,
    to: Listing,
    parameters: &'n Parameters,
}

impl Names<'_> {
    /// Lists `from` as `name`.
    fn take(&mut self, name: String, from: &str) {
        self.to.take(name, self.of, from);
    }

    /// Lists every tensor of a model of `layers`, those of its next-token layer after them.
    fn model(&mut self, layers: &[Layer]) -> Result<(), MakeError> {
        self.take("token_embd.weight".into(), "tok_embeddings.weight");
        self.take("output.weight".into(), "output.weight");
        self.take("output_norm.weight".into(), "norm.weight");
        self.read(
            "hc_head_read.weight".into(),
            "wide_residual_readout.read_logit",
        )?;
        for (number, layer) in layers.iter().enumerate() {
            let (to, from) = (format!("blk.{number}"), format!("layers.{}", layer.mixer));
            self.mixer(&to, &from, layer.attends)?;
            self.connection(
                &format!("{to}.hc_attn"),
                &format!("{from}.attention_connection"),
            )?;
            let Some((feed, kind)) = layer.feed else {
                continue;
            };
            let from = format!("layers.{feed}");
            self.connection(&format!("{to}.hc_ffn"), &format!("{from}.ffn_connection"))?;
            self.take(
                format!("{to}.ffn_norm.weight"),
                &format!("{from}.ffn_norm.weight"),
            );
            match kind {
                Feed::Dense => {
                    for (part, own) in [("ffn_up", "w1"), ("ffn_down", "w2")] {
                        self.take(
                            format!("{to}.{part}.weight"),
                            &format!("{from}.ffn.ffn.{own}.weight"),
                        );
                    }
                }
                Feed::Experts => self.experts(&to, &from)?,
            }
        }
        let (to, from) = (format!("blk.{}", layers.len()), NEXT);
        self.mixer(&to, from, true)?;
        self.take(
            format!("{to}.ffn_norm.weight"),
            &format!("{from}.ffn_norm.weight"),
        );
        self.experts(&to, from)?;
        let next = [
            ("eh_proj", "mtp_linear"),
            ("enorm", "mtp_norm_e"),
            ("hnorm", "mtp_norm_h"),
            ("shared_head_norm", "mtp_norm"),
        ];
        for (part, own) in next {
            self.take(
                format!("{to}.nextn.{part}.weight"),
                &format!("{own}.weight"),
            );
        }
        Ok(())
    }

    /// Lists as `name` the weights a read of the streams takes them by, stored before their sigmoid.
    fn read(&mut self, name: String, from: &str) -> Result<(), MakeError> {
        let shape = vec![self.streams()];
        let weigh = |of: &[Vec<f32>]| of[0].iter().copied().map(sigmoid).collect();
        self.to
            .values(name, self.of, &[from], shape, Arc::new(weigh))
    }

    fn streams(&self) -> u64 {
        self.parameters.residual.wide_residual.num_residuals.into()
    }

    /// Lists as `to` the read and the write of the streams in `from`: each stream keeps all of itself but a
    /// part, at most `max_forget`, and takes the update by a weight of up to two.
    fn connection(&mut self, to: &str, from: &str) -> Result<(), MakeError> {
        let (streams, most) = (
            self.streams(),
            self.parameters.residual.wide_residual.retention.max_forget,
        );
        self.read(
            format!("{to}_read.weight"),
            &format!("{from}.reader.read_logit"),
        )?;
        let write = |of: &[Vec<f32>]| of[0].iter().map(|x| 2.0 * sigmoid(*x)).collect();
        self.to.values(
            format!("{to}_write.weight"),
            self.of,
            &[&format!("{from}.writer.write_logit")],
            vec![streams],
            Arc::new(write),
        )?;
        let mix = move |of: &[Vec<f32>]| {
            let kept = |x: f32| 1.0 - most * sigmoid(-x);
            let count = of[0].len();
            let row = |(i, x): (usize, &f32)| {
                let kept = kept(*x);
                (0..count).map(move |j| if i == j { kept } else { 0.0 })
            };
            of[0].iter().enumerate().flat_map(row).collect()
        };
        self.to.values(
            format!("{to}_mix.weight"),
            self.of,
            &[&format!("{from}.writer.discount.retention_logit")],
            vec![streams, streams],
            Arc::new(mix),
        )
    }

    /// Lists as layer `to` the mixer in `from`, which `attends` or is a delta net.
    fn mixer(&mut self, to: &str, from: &str, attends: bool) -> Result<(), MakeError> {
        self.take(
            format!("{to}.attn_norm.weight"),
            &format!("{from}.attention_norm.weight"),
        );
        let from = &format!("{from}.attention");
        self.take(
            format!("{to}.attn_output.weight"),
            &format!("{from}.wo.weight"),
        );
        self.take(format!("{to}.attn_q.weight"), &format!("{from}.wq.weight"));
        if !attends {
            return self.delta_net(to, from);
        }
        let parts = [
            ("attn_k.weight", "wk.weight"),
            ("attn_v.weight", "wv.weight"),
            ("indexer.q_norm.weight", "indexer.q_input_norm.weight"),
            ("indexer.q_norm.bias", "indexer.q_input_norm.bias"),
            ("indexer.k_norm.weight", "indexer.k_norm.weight"),
            ("indexer.k_norm.bias", "indexer.k_norm.bias"),
            ("indexer.attn_q_b.weight", "indexer.wq_b.weight"),
            ("indexer.attn_k.weight", "indexer.wk.weight"),
            ("indexer.proj.weight", "indexer.weights_proj.weight"),
        ];
        for (part, own) in parts {
            self.take(format!("{to}.{part}"), &format!("{from}.{own}"));
        }
        Ok(())
    }

    /// Lists as layer `to` the delta net in `from`, whose keys, values and rates go head by head, where
    /// yas reads them update by update, or head by head under a name of their own.
    fn delta_net(&mut self, to: &str, from: &str) -> Result<(), MakeError> {
        let gdp = &self.parameters.gdp;
        let heads = gdp.n_v_heads;
        let by_update = |width: usize| {
            (0..UPDATES).flat_map(move |update| {
                (0..heads).map(move |head| {
                    let start = (head * UPDATES + update) * width;
                    start..start + width
                })
            })
        };
        let (key, value) = (gdp.qk_head_dim, gdp.v_head_dim);
        for (part, own, width) in [
            ("attn_k", "wk", key),
            ("attn_v", "wv", value),
            ("ssm_beta", "w_beta", 1),
        ] {
            let own = format!("{from}.{own}.weight");
            if self.of.is_in_tiles(&own) {
                // Rows of tiles are rotated together, so the model orders their products.
                self.take(format!("{to}.{part}_by_head.weight"), &own);
                continue;
            }
            let runs: Vec<_> = by_update(width).map(|rows| (&*own, rows)).collect();
            self.to
                .rows(format!("{to}.{part}.weight"), self.of, &runs)?;
        }
        let [q, k, v] = ["q", "k", "v"].map(|own| format!("{from}.{own}_conv1d.weight"));
        let runs: Vec<_> = [(&*q, 0..gdp.n_qk_heads * key)]
            .into_iter()
            .chain(by_update(key).map(|rows| (&*k, rows)))
            .chain(by_update(value).map(|rows| (&*v, rows)))
            .collect();
        self.to
            .rows(format!("{to}.ssm_conv1d.weight"), self.of, &runs)?;
        for (part, own) in [
            ("attn_gate.weight", "wo_gate.weight"),
            ("ssm_alpha.weight", "w_decay.weight"),
            ("ssm_dt.bias", "decay.dt_bias"),
            ("ssm_norm.weight", "o_norm.weight"),
        ] {
            self.take(format!("{to}.{part}"), &format!("{from}.{own}"));
        }
        // The decay is stored as the logarithm of its size.
        let decay = |of: &[Vec<f32>]| of[0].iter().map(|x| -x.exp()).collect();
        self.to.values(
            format!("{to}.ssm_a.weight"),
            self.of,
            &[&format!("{from}.decay.A_log")],
            vec![heads as u64],
            Arc::new(decay),
        )
    }

    /// Lists as layer `to` the experts in `from`, the routed and the shared.
    fn experts(&mut self, to: &str, from: &str) -> Result<(), MakeError> {
        let parts = [
            ("ffn_up_exps.weight", "experts.w1.weight"),
            ("ffn_down_exps.weight", "experts.w2.weight"),
            ("ffn_up_shexp.weight", "shared_experts.w1.weight"),
            ("ffn_down_shexp.weight", "shared_experts.w2.weight"),
            ("ffn_gate_inp.weight", "gate.weight"),
            ("exp_probs_b.bias", "router_biases"),
            ("ffn_latent_down.weight", "routed_expert_down_proj.weight"),
            ("ffn_latent_up.weight", "routed_expert_up_proj.weight"),
            ("ffn_routed_norm.weight", "routed_expert_norm.weight"),
            ("ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight"),
        ];
        for (part, own) in parts {
            self.take(format!("{to}.{part}"), &format!("{from}.{own}"));
        }
        // Files whose experts differ in format hold each by itself.
        for expert in 0..self.parameters.moe.count {
            for (part, own) in [("ffn_up", "w1"), ("ffn_down", "w2")] {
                self.take(
                    format!("{to}.{part}.{expert}.weight"),
                    &format!("{from}.experts.{expert}.{own}.weight"),
                );
            }
        }
        self.read(
            format!("{to}.hc_moe_read.weight"),
            &format!("{from}.shortcut_moe_reader.read_logit"),
        )
    }
}

#[cfg(test)]
pub(super) mod tests;
