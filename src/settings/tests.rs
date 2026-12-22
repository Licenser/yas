use super::{ConfigError, Settings};
use crate::model_files::{Metadata, Value};
use crate::rows::{Biased, Score};

/// The metadata of a model whose architecture is `kind`, with `settings`.
fn metadata(settings: &[(&str, Value)]) -> Metadata {
    let prefixed = |(name, value): &(&str, Value)| (format!("kind.{name}"), value.clone());
    settings.iter().map(prefixed).collect()
}

/// A setting is read under its own name first, then its older ones; what refuses it names the key
/// the file holds, or every key it may come under.
#[test]
fn settings_are_found_under_either_name() {
    const OLDER: [(&str, &str); 1] = [("width", "wide")];
    let width = |settings: &[(&str, Value)]| {
        let metadata = metadata(settings);
        Settings::new(&metadata, "kind", &OLDER).integer::<u8>("width")
    };
    let (newer, older) = (("width", Value::U32(3)), ("wide", Value::U64(4)));
    assert_eq!(width(&[older.clone(), newer]).unwrap(), 3);
    assert_eq!(width(&[older]).unwrap(), 4);
    let error = |settings: &[(&str, Value)]| width(settings).unwrap_err().to_string();
    assert_eq!(
        error(&[]),
        "metadata `kind.width` or `kind.wide` is missing"
    );
    assert_eq!(
        error(&[("wide", Value::U32(256))]),
        "metadata `kind.wide` is too large"
    );
}

/// A file may say how experts are scored by id, by name or not at all; what it says must be the
/// score the model runs.
#[test]
fn another_score_than_the_models_is_refused() {
    let id = |id| ("expert_gating_func", Value::U32(id));
    let name = |name: &str| ("expert_scoring_func", Value::String(name.into()));
    for (score, own, other) in [
        (Score::Softmax, (1, "softmax"), (4, "sqrtsoftplus")),
        (Score::SqrtSoftplus, (4, "sqrtsoftplus"), (2, "sigmoid")),
        (
            Score::Sigmoid(Biased::Score),
            (2, "sigmoid"),
            (1, "softmax"),
        ),
    ] {
        let scored = |settings: &[(&str, Value)]| {
            Settings::new(&metadata(settings), "kind", &[]).scored_by(score)
        };
        assert!(!scored(&[]).unwrap());
        for stated in [
            vec![id(own.0)],
            vec![name(own.1)],
            vec![id(own.0), name(own.1)],
        ] {
            assert!(scored(&stated).unwrap(), "{stated:?}");
        }
        for stated in [vec![id(other.0)], vec![id(own.0), name(other.1)]] {
            let refused = scored(&stated);
            assert!(
                matches!(refused, Err(ConfigError::Invalid { .. })),
                "{stated:?}"
            );
        }
    }
}
