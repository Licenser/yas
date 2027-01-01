use super::{BESIDE, DRAFTER as MAYAS, OF_STAGE, SETTINGS, START};
use crate::hy::draft::{ARCHITECTURE, DraftSettings, Drafter};
use crate::hy::fixture::{DRAFTER, TINY};
use crate::model_files::fixture::{Spec, model, spec};
use crate::model_files::names::dfly::tests::parts;
use crate::model_files::{NumberFormat, Value};

/// The settings that Maya's files leave out.
const LEFT_OUT: [&str; 9] = [
    "attention.causal",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.key_length_mla",
    "attention.value_length_mla",
    "rope.dimension_count",
    "rope.freq_base",
    "logit_correction_length",
];

/// The name that Maya gives the tensor `name`.
fn mayas(name: &str) -> String {
    if let Some((from, _)) = BESIDE.iter().find(|(_, to)| *to == name) {
        return format!("{START}{from}");
    }
    let [_, stage, part, _] = name.split('.').collect::<Vec<_>>().try_into().unwrap();
    let (from, _) = OF_STAGE.iter().find(|(_, to)| *to == part).unwrap();
    format!("{START}{stage}.{from}")
}

/// The matrix of both the keys and the values of each head, a head's `keys`, turned over, before its `values`.
fn joined(stage: usize, keys: &Spec, values: &Spec) -> Spec {
    let sizes = |of: &Spec| [0, 1, 2].map(|at| usize::try_from(of.dims[at]).unwrap());
    let ([plain, latent, heads], [_, output, _]) = (sizes(keys), sizes(values));
    let (keys, values) = (keys.data.as_chunks::<4>().0, values.data.as_chunks::<4>().0);
    let mut data = Vec::new();
    for head in 0..heads {
        let key = &keys[head * plain * latent..][..plain * latent];
        for row in 0..plain {
            data.extend(key[row..].iter().step_by(plain).flatten());
        }
        let value = &values[head * output * latent..][..output * latent];
        data.extend(value.iter().flatten());
    }
    let name = format!("{START}{stage}.self_attn.kv_b_proj.weight");
    let dims = [latent, heads * (plain + output)].map(|size| size as u64);
    spec(&name, NumberFormat::F32, &dims, data)
}

/// A drafter by Maya's names, its heads' matrices in one, has the settings and the values of the one it was made from.
#[test]
fn mayas_drafter_is_read() {
    let (_, config) = &*TINY;
    let (settings, tensors) = parts();
    let settings = settings.into_iter().filter_map(|(key, value)| {
        if key == "general.architecture" {
            return Some((key, Value::String(MAYAS.to_owned())));
        }
        if key == "tokenizer.ggml.mask_token_id" {
            return Some((format!("{MAYAS}.mask_token_id"), value));
        }
        let own = key.strip_prefix(ARCHITECTURE)?.strip_prefix('.')?;
        let renamed = SETTINGS.iter().find(|(_, read_as)| *read_as == own);
        let own = renamed.map_or(own, |(name, _)| name);
        (!LEFT_OUT.contains(&own)).then(|| (format!("{MAYAS}.{own}"), value))
    });
    let settings: Vec<_> = settings.collect();

    let held = |name: &str| tensors.iter().find(|tensor| tensor.name == name).unwrap();
    let mut own = Vec::new();
    for tensor in &tensors {
        if tensor.name.ends_with(".attn_v_b.weight") {
            continue;
        }
        if let Some(stage) = tensor.name.strip_suffix(".attn_k_b.weight") {
            let number = stage.strip_prefix("blk.").unwrap().parse().unwrap();
            own.push(joined(
                number,
                tensor,
                held(&format!("{stage}.attn_v_b.weight")),
            ));
            continue;
        }
        let mut tensor = tensor.clone();
        tensor.name = mayas(&tensor.name);
        own.push(tensor);
    }
    let files = model(&settings, &own);

    let read = DraftSettings::from_metadata(files.metadata(), config).unwrap();
    let wanted = DraftSettings::from_metadata(DRAFTER.metadata(), config).unwrap();
    assert_eq!(read, wanted);
    for tensor in &tensors {
        let bytes = |name: &str| {
            let tensor = files.tensor(name).unwrap_or_else(|| panic!("{name}"));
            tensor.bytes().into_owned()
        };
        let stem = tensor
            .name
            .strip_suffix("_b.weight")
            .filter(|stem| !stem.ends_with("_q"));
        let bytes = match stem {
            Some(stem) => {
                let heads = 0..tensor.dims[2];
                heads
                    .flat_map(|head| bytes(&format!("{stem}_b.{head}.weight")))
                    .collect()
            }
            None => bytes(&tensor.name),
        };
        assert_eq!(bytes, tensor.data, "{}", tensor.name);
    }
    let vocab = held("dfly_logit_correction_out.weight").dims[1];
    Drafter::load(&files, config, usize::try_from(vocab).unwrap(), None).unwrap();
}
