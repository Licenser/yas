use super::{Asked, ChatTemplate, MISTRAL5, QWEN4, tojson};
use crate::openai::{
    Author, Content, Function, Message, Reasoning, ReasoningEffort, ResponseFormat, Thinking, Tool,
};
use minijinja::value::{Kwargs, Serde, Value};
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::sync::LazyLock;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const DEEPSEEK: &str = include_str!("testdata/deepseek-v4.1.jinja");

static DEEPSEEK_TEMPLATE: LazyLock<ChatTemplate> =
    LazyLock::new(|| ChatTemplate::new(DEEPSEEK.to_owned(), BOS, EOS).unwrap());

/// A conversation, and how transformers or Mistral's encoder renders it, written by `testdata/generate.py`.
#[derive(Deserialize)]
struct Case {
    template: String,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Tool>,
    response_format: Option<ResponseFormat>,
    add_generation_prompt: bool,
    prompt: Option<String>,
    error: Option<String>,
}

fn source(name: &str) -> &'static str {
    match name {
        "deepseek-v4.1.jinja" => DEEPSEEK,
        "features.jinja" => include_str!("testdata/features.jinja"),
        "mistral5.jinja" => MISTRAL5,
        "qwen4.jinja" => QWEN4,
        other => panic!("no template {other}"),
    }
}

#[test]
fn conversations_render_as_their_references_render_them() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("testdata/rendered.json")).unwrap();
    for case in cases {
        let template = ChatTemplate::new(source(&case.template).to_owned(), BOS, EOS).unwrap();
        let schema = (case.response_format.as_ref()).and_then(ResponseFormat::schema);
        // The references rendered the cases with each template's own default.
        let asked = Asked {
            reasoning: Reasoning::default(),
            schema: schema.as_deref(),
        };
        let rendered = template.render(
            &case.messages,
            &case.tools,
            case.add_generation_prompt,
            asked,
        );
        let what = format!(
            "{} with {} messages, {} tools, generation prompt {}",
            case.template,
            case.messages.len(),
            case.tools.len(),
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
        template
            .render(&messages, &[], false, Thinking::Off)
            .unwrap()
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

/// Mistral's encoder takes pictures from users and tools alone, so any other message with one is refused by its role.
#[test]
fn mistral_5_is_shown_pictures_by_users_and_tools_alone() {
    let template = ChatTemplate::new(MISTRAL5.to_owned(), BOS, EOS).unwrap();
    for role in ["system", "assistant"] {
        let shown = r#""content": [{"type": "image_url", "image_url": {"url": ""}}]"#;
        let messages = format!(r#"[{{"role": "{role}", {shown}}}]"#);
        let messages: Vec<Message> = serde_json::from_str(&messages).unwrap();
        let refused = template.render(&messages, &[], true, Reasoning::default());
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains(&format!("not of the {role}")), "{refused}");
    }
}

/// A template sees the name a request gives a message's author, and none where the request gives none.
#[test]
fn templates_see_the_name_of_a_messages_author() {
    let user = |name: Option<&str>| Message::User {
        name: name.map(|name| Author(name.to_owned())),
        content: Content::Text("hi".into()),
    };
    let source =
        "{% for m in messages %}{{ m.name if m.name is defined else 'nobody' }} {% endfor %}";
    let shown = ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap();
    let messages = [user(Some("ada")), user(None)];
    let prompt = shown.render(&messages, &[], false, Thinking::Off);
    assert_eq!(prompt.unwrap(), "ada nobody ");
}

/// A template that takes `no_think` as an effort, and refuses all but it and `high`, as Hy4.1's does.
const EFFORTS: &str = "{% set effort = reasoning_effort | default('high') %}\
    {% if effort not in ['no_think', 'high'] %}{{ raise_exception('refused') }}{% endif %}{{ effort }}";

/// Thinking is turned off by the effort of that name where the template has one, whichever effort is asked for.
#[test]
fn no_think_is_an_effort_of_some_templates() {
    let messages = [Message::User {
        name: None,
        content: Content::Text("hi".into()),
    }];
    let template = ChatTemplate::new(EFFORTS.to_owned(), BOS, EOS).unwrap();
    for (thinking, effort, written) in [
        (None, None, "high"),
        (Some(Thinking::On), Some(ReasoningEffort::Low), "high"),
        (Some(Thinking::Off), None, "no_think"),
    ] {
        let reasoning = Reasoning { thinking, effort };
        let prompt = template.render(&messages, &[], true, reasoning);
        assert_eq!(prompt.unwrap(), written, "{thinking:?}, {effort:?}");
    }
    assert_eq!(template.levels(), []);
}

/// A template can tell an effort from none asked for, where `DeepSeek`'s takes its own default.
#[test]
fn templates_see_the_effort_that_is_asked_for() {
    let messages = [Message::User {
        name: None,
        content: Content::Text("hi".into()),
    }];
    let source = "{{ reasoning_effort if reasoning_effort is defined else 'default' }}";
    let shown = ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap();
    let thinking = Some(Thinking::On);
    for (effort, name, budget) in [
        (None, "default", "Effort: 75 "),
        (Some(ReasoningEffort::Low), "low", "Effort: 50 "),
        (Some(ReasoningEffort::Xhigh), "xhigh", "Effort: 75 "),
        (Some(ReasoningEffort::Max), "max", "Effort: 100 "),
    ] {
        let render = |template: &ChatTemplate| {
            let reasoning = Reasoning { thinking, effort };
            template.render(&messages, &[], true, reasoning).unwrap()
        };
        assert_eq!(render(&shown), name);
        let prompt = render(&DEEPSEEK_TEMPLATE);
        assert!(prompt.contains(budget), "{name}: {prompt}");
    }
}

/// A template that refuses an effort gets the next one up that it takes, else the next one down,
/// and none when it takes none. What it refuses for another reason stays refused.
#[test]
fn a_template_gets_an_effort_it_takes() {
    let messages = [Message::User {
        name: None,
        content: Content::Text("hi".into()),
    }];
    let taking = |levels: &str| {
        let source = format!(
            "{{% if reasoning_effort is defined and reasoning_effort not in {levels} %}}\
             {{{{ raise_exception('refused ' ~ reasoning_effort) }}}}{{% endif %}}\
             {{{{ reasoning_effort if reasoning_effort is defined else 'default' }}}}"
        );
        ChatTemplate::new(source, BOS, EOS).unwrap()
    };
    let (some, none) = (taking("('low', 'high', 'xhigh')"), taking("('off',)"));
    let broken = "{{ raise_exception('no ' ~ reasoning_effort) }}".to_owned();
    let broken = ChatTemplate::new(broken, BOS, EOS).unwrap();
    for (effort, taken) in [
        (ReasoningEffort::Minimal, "low"),
        (ReasoningEffort::Low, "low"),
        (ReasoningEffort::Medium, "high"),
        (ReasoningEffort::High, "high"),
        (ReasoningEffort::Xhigh, "xhigh"),
        (ReasoningEffort::Max, "xhigh"),
    ] {
        let reasoning = Reasoning {
            thinking: Some(Thinking::On),
            effort: Some(effort),
        };
        let render = |template: &ChatTemplate| template.render(&messages, &[], true, reasoning);
        assert_eq!(render(&some).unwrap(), taken, "{effort:?}");
        assert_eq!(render(&none).unwrap(), "default", "{effort:?}");
        let refused = render(&broken).unwrap_err().to_string();
        let asked = format!("no {effort:?}").to_lowercase();
        assert!(refused.contains(&asked), "{refused}");
    }
}

/// Of the efforts a template words alike, the one with the plainest name is told, with the others
/// and with those it stands in for; a template that words them all alike has none to choose from.
#[test]
fn levels_are_the_efforts_the_template_tells_apart() {
    use ReasoningEffort::{High, Low, Max, Medium, Minimal, Xhigh};
    let told = |template: &ChatTemplate| -> Vec<(ReasoningEffort, Vec<ReasoningEffort>)> {
        let levels = template.levels().into_iter();
        levels.map(|level| (level.effort, level.reads)).collect()
    };
    let deepseek = told(&DEEPSEEK_TEMPLATE)
        .into_iter()
        .map(|(effort, _)| effort);
    assert_eq!(deepseek.collect::<Vec<_>>(), [Low, High, Max]);
    let refusing = "{% if reasoning_effort == 'high' %}{% set reasoning_effort = 'xhigh' %}{% endif %}\
                    {% if reasoning_effort not in ('xhigh', 'medium', 'low') %}\
                    {{ raise_exception('refused') }}{% endif %}{{ reasoning_effort }}";
    let of = |source: &str| told(&ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap());
    let expected = [
        (Low, vec![Low, Minimal]),
        (Medium, vec![Medium]),
        (High, vec![High, Xhigh, Max]),
    ];
    assert_eq!(of(refusing), expected);
    assert_eq!(of("{{ messages[0].content }}"), []);
    let mistral = [
        (Low, vec![Low, Minimal]),
        (High, vec![High, Medium]),
        (Max, vec![Max, Xhigh]),
    ];
    assert_eq!(of(MISTRAL5), mistral);
}

/// What a template does where a request asks nothing is told by the effort that asks for the same:
/// one it tells apart, else none or any where its switch for thinking does something, and nothing
/// where no effort asks for it.
#[test]
fn a_template_tells_what_it_does_by_itself() {
    let messages = [Message::User {
        name: None,
        content: Content::Text("hi".into()),
    }];
    let switched = |default: &str| {
        format!("{{% if enable_thinking | default({default}) %}}<think>{{% endif %}}")
    };
    let (high, none) = (Some(ReasoningEffort::High), Some(ReasoningEffort::None));
    for (source, own) in [
        (DEEPSEEK, high),
        (QWEN4, high),
        (MISTRAL5, high),
        (EFFORTS, high),
        (&switched("true"), high),
        (&switched("false"), none),
        ("{{ reasoning_effort | default('high') }}", high),
        ("{{ messages[0].content }}", None),
        (
            "{{ enable_thinking }}{{ reasoning_effort | default(60) }}",
            None,
        ),
    ] {
        let template = ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap();
        assert_eq!(template.own_effort(), own, "{source}");
        let Some(effort) = own else { continue };
        let render = |asked: Reasoning| template.render(&messages, &[], true, asked).unwrap();
        assert_eq!(
            render(Reasoning::default()),
            render(effort.into()),
            "{source}"
        );
    }
}

/// Thinking can be turned off only by a template that writes another prompt for it.
#[test]
fn a_template_that_ignores_the_switch_cannot_turn_thinking_off() {
    for (source, turns_off) in [
        (DEEPSEEK, true),
        (QWEN4, true),
        (MISTRAL5, false),
        (EFFORTS, true),
        ("{{ reasoning_effort | default('high') }}", false),
        ("{{ messages[0].content }}", false),
    ] {
        let template = ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap();
        assert_eq!(template.turns_off(), turns_off, "{source}");
    }
}

/// Every effort is read as one level, the one whose prompt the template writes for it.
#[test]
fn each_effort_is_read_as_the_level_that_its_prompt_is_of() {
    let messages = [Message::User {
        name: None,
        content: Content::Text("Hi".into()),
    }];
    let prompt = |effort| {
        let effort = Some(effort);
        let reasoning = Reasoning {
            thinking: Some(Thinking::On),
            effort,
        };
        DEEPSEEK_TEMPLATE
            .render(&messages, &[], true, reasoning)
            .unwrap()
    };
    let levels = DEEPSEEK_TEMPLATE.levels();
    for effort in ReasoningEffort::THINKING {
        let mut reading = levels.iter().filter(|level| level.reads.contains(&effort));
        let level = reading.next().unwrap();
        assert_eq!(reading.next(), None, "{effort:?}");
        assert_eq!(prompt(effort), prompt(level.effort), "{effort:?}");
    }
}

/// A template is given the schema of the answer where it reads one: in a variable, or in the system message that leads
/// the conversation, which is made where there is none. The prompt of one that reads none stays as it is.
#[test]
fn templates_see_the_schema_where_they_read_one() {
    let schema = json!({"type": "object", "properties": {"b": {}, "a": {}}});
    let written = r#"{"type": "object", "properties": {"b": {}, "a": {}}}"#;
    let system = |text: &str| Message::System {
        content: Content::Text(text.into()),
        name: None,
    };
    let user = || Message::User {
        name: None,
        content: Content::Text("hi".into()),
    };
    let tools: [Tool; 1] = [Tool {
        function: Function {
            name: "ls".into(),
            description: None,
            parameters: None,
            strict: None,
        },
    }];
    let variable = "{% for m in messages %}{{ m.content }}{% endfor %}\
                    {% if response_format is defined %}<{{ response_format.type }} \
                    {{ response_format.json_schema.schema | tojson }}>{% endif %}";
    let variable = ChatTemplate::new(variable.to_owned(), BOS, EOS).unwrap();
    let qwen = ChatTemplate::new(QWEN4.to_owned(), BOS, EOS).unwrap();
    let told = format!(
        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{written}"
    );
    for thinking in [Thinking::Off, Thinking::On] {
        for tools in [&[][..], &tools] {
            let render = |template: &ChatTemplate, messages: &[Message], schema| {
                let reasoning = thinking.into();
                let asked = Asked { reasoning, schema };
                template.render(messages, tools, true, asked).unwrap()
            };
            let (alone, led) = ([user()], [system("Be brief."), user()]);
            let format = format!("hi<json_schema {written}>");
            assert_eq!(render(&variable, &alone, Some(&schema)), format);
            assert_eq!(render(&variable, &alone, None), "hi");
            for messages in [&alone[..], &led] {
                let plain = render(&qwen, messages, None);
                assert_eq!(render(&qwen, messages, Some(&schema)), plain);
            }
            let empty = [system(""), user()];
            for (messages, as_led) in [(&alone[..], &empty), (&led, &led)] {
                let plain = render(&DEEPSEEK_TEMPLATE, as_led, None);
                let (before, after) = plain.split_once("<｜User｜>").unwrap();
                assert_eq!(
                    render(&DEEPSEEK_TEMPLATE, messages, Some(&schema)),
                    format!("{before}{told}<｜User｜>{after}")
                );
            }
        }
    }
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

fn thinking() -> impl Strategy<Value = Thinking> {
    prop_oneof![Just(Thinking::Off), Just(Thinking::On)]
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

    /// With `ensure_ascii`, `tojson` writes printable ASCII that reads back as the value; without it, what it writes by default.
    #[test]
    fn tojson_escapes_what_is_beyond_ascii_only_when_asked(value in json()) {
        let write = |ensure_ascii: Option<bool>| {
            let kwargs = Kwargs::from_iter(ensure_ascii.map(|on| ("ensure_ascii", Value::from(on))));
            tojson(&Value::from(Serde(&value)), kwargs).unwrap().to_string()
        };
        let escaped = write(Some(true));
        prop_assert!(escaped.bytes().all(|byte| (b' '..=b'~').contains(&byte)), "{:?}", escaped);
        let read: serde_json::Value = serde_json::from_str(&escaped).unwrap();
        prop_assert_eq!(read, value.clone());
        prop_assert_eq!(write(Some(false)), write(None));
    }

    /// The text of a message reaches the prompt as written, never escaped.
    #[test]
    fn message_text_reaches_the_prompt_verbatim(text in any::<String>(), thinking in thinking()) {
        let messages = [Message::User { name: None, content: Content::Text(text.clone()) }];
        let prompt = DEEPSEEK_TEMPLATE.render(&messages, &[], true, thinking).unwrap();
        prop_assert!(prompt.contains(&text), "{:?}", prompt);
    }

    /// The answer begins inside the model's reasoning when thinking is on, and after it when off.
    #[test]
    fn the_answer_begins_in_reasoning_only_when_thinking_is_on(
        turns in vec((any::<String>(), any::<String>()), 0..3),
        last in any::<String>(),
    ) {
        let mut messages = Vec::new();
        for (asked, answered) in turns {
            messages.push(Message::User { name: None, content: Content::Text(asked) });
            messages.push(Message::Assistant { name: None,
                content: Some(Content::Text(answered)),
                reasoning_content: None,
                tool_calls: None,
            });
        }
        messages.push(Message::User { name: None, content: Content::Text(last) });
        let on = DEEPSEEK_TEMPLATE.render(&messages, &[], true, Thinking::On).unwrap();
        let off = DEEPSEEK_TEMPLATE.render(&messages, &[], true, Thinking::Off).unwrap();
        prop_assert!(on.ends_with("<｜Assistant｜><think>"), "{:?}", on);
        prop_assert!(off.ends_with("<｜Assistant｜></think>"), "{:?}", off);
    }
}
