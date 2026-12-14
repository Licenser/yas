use super::{ChatTemplate, tojson};
use crate::openai::{Content, Message};
use minijinja::value::{Kwargs, Serde, Value};
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use serde::Deserialize;
use std::sync::LazyLock;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const DEEPSEEK: &str = include_str!("testdata/deepseek-v4.1.jinja");

static DEEPSEEK_TEMPLATE: LazyLock<ChatTemplate> =
    LazyLock::new(|| ChatTemplate::new(DEEPSEEK.to_owned(), BOS, EOS).unwrap());

/// A conversation, and how transformers renders it, written by `testdata/generate.py`.
#[derive(Deserialize)]
struct Case {
    template: String,
    messages: Vec<Message>,
    add_generation_prompt: bool,
    prompt: Option<String>,
    error: Option<String>,
}

fn source(name: &str) -> &'static str {
    match name {
        "deepseek-v4.1.jinja" => DEEPSEEK,
        "features.jinja" => include_str!("testdata/features.jinja"),
        other => panic!("no template {other}"),
    }
}

#[test]
fn conversations_render_as_transformers_renders_them() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("testdata/rendered.json")).unwrap();
    for case in cases {
        let template = ChatTemplate::new(source(&case.template).to_owned(), BOS, EOS).unwrap();
        let rendered = template.render(&case.messages, case.add_generation_prompt);
        let what = format!(
            "{} with {} messages, generation prompt {}",
            case.template,
            case.messages.len(),
            case.add_generation_prompt
        );
        match (case.prompt, case.error) {
            (Some(prompt), None) => assert_eq!(rendered.unwrap(), prompt, "{what}"),
            (None, Some(error)) => {
                let raised = rendered.unwrap_err().to_string();
                assert!(raised.contains(&error), "{what}: {raised}");
            }
            _ => panic!("{what}: a case has a prompt or an error"),
        }
    }
}

/// Transformers' `generation` block marks the reply for training and renders its body in place,
/// with the whitespace control of any block tag.
#[test]
fn a_generation_block_renders_its_body() {
    let messages: Vec<Message> =
        serde_json::from_str(r#"[{"role": "user", "content": "hi"}]"#).unwrap();
    let render = |source: &str| {
        let template = ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap();
        template.render(&messages, false).unwrap()
    };
    let each = |body: &str| format!("{{% for m in messages %}}<{body}>{{% endfor %}}");
    let trimmed = "{%- generation -%} {{ m.content }} {%- endgeneration -%}";
    assert_eq!(render(&each(trimmed)), "<hi>");
    let kept = "{% generation %} {{ m.content }} {% endgeneration %}";
    assert_eq!(render(&each(kept)), "< hi >");
    assert_eq!(
        render("{{ 'generation' }}{% set generation = 1 %}{{ generation }}"),
        "generation1"
    );
}

#[test]
fn syntax_errors_are_found_when_the_template_is_read() {
    assert!(ChatTemplate::new("{% if %}".to_owned(), BOS, EOS).is_err());
}

/// JSON values without floats, whose text form reads back exactly.
fn json() -> impl Strategy<Value = serde_json::Value> {
    let leaf = prop_oneof![
        Just(serde_json::Value::Null),
        any::<bool>().prop_map(serde_json::Value::from),
        any::<i64>().prop_map(serde_json::Value::from),
        any::<String>().prop_map(serde_json::Value::from),
    ];
    leaf.prop_recursive(3, 32, 4, |inner| {
        prop_oneof![
            vec(inner.clone(), 0..4).prop_map(serde_json::Value::Array),
            vec((any::<String>(), inner), 0..4)
                .prop_map(|pairs| serde_json::Value::Object(pairs.into_iter().collect())),
        ]
    })
}

proptest! {
    /// `tojson` writes JSON that reads back as the value, compact or indented.
    #[test]
    fn tojson_reads_back_as_the_value(value in json(), indent in option::of(0..4_i64)) {
        let kwargs = Kwargs::from_iter(indent.map(|n| ("indent", Value::from(n))));
        let written = tojson(&Value::from(Serde(&value)), kwargs).unwrap();
        let read: serde_json::Value = serde_json::from_str(written.as_str().unwrap()).unwrap();
        prop_assert_eq!(read, value);
    }

    /// The text of a message reaches the prompt as written, never escaped.
    #[test]
    fn message_text_reaches_the_prompt_verbatim(text in any::<String>()) {
        let messages = [Message::User { content: Content::Text(text.clone()) }];
        let prompt = DEEPSEEK_TEMPLATE.render(&messages, true).unwrap();
        prop_assert!(prompt.contains(&text), "{:?}", prompt);
    }
}
