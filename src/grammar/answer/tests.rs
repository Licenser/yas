use super::{Constraint, Refused, demanded};
use crate::chat::ChatTemplate;
use crate::grammar::fixture::written;
use crate::openai::Warning;
use crate::prompt::form::Form;
use crate::tokenizer::fixture::tokenizer;
use crate::tools::fixture::CALLS;
use serde_json::{Value, json};
use std::sync::{Arc, LazyLock};

const TURNS: &str = "{% for m in messages %}{{ m.content or '' }}";

/// The form of a model that calls tools as DeepSeek-V4.1 does.
static CALLING: LazyLock<Form> = LazyLock::new(|| form(&[TURNS, CALLS, "{% endfor %}"].concat()));

/// The form of a model whose calls yas does not read.
static SILENT: LazyLock<Form> = LazyLock::new(|| form(&[TURNS, "{% endfor %}"].concat()));

fn form(template: &str) -> Form {
    let template = ChatTemplate::new(template.to_owned(), "", "").unwrap();
    Form::of(&template, Arc::new(tokenizer()))
}

/// What the answer to a request with `fields` is held to by a model of `form`.
fn asked(form: &Form, fields: &Value) -> Result<(Option<Constraint>, Vec<Warning>), Refused> {
    let mut request = json!({"messages": []});
    (request.as_object_mut().unwrap()).extend(fields.as_object().unwrap().clone());
    demanded(&serde_json::from_value(request).unwrap(), form)
}

/// Tools named `a`, `b` and so on, each with its parameters and whether it is strict.
fn tools(tools: &[(Value, bool)]) -> Value {
    let tool = |(name, (parameters, strict)): (char, &(Value, bool))| {
        let name = name.to_string();
        json!({"type": "function", "function": {"name": name, "parameters": parameters, "strict": strict}})
    };
    ('a'..).zip(tools).map(tool).collect()
}

fn named(name: &str) -> Value {
    json!({"type": "function", "function": {"name": name}})
}

/// A request that demands nothing is answered freely, tools or none.
#[test]
fn nothing_is_held_where_nothing_is_demanded() {
    for fields in [
        json!({}),
        json!({"response_format": {"type": "text"}}),
        json!({"tools": tools(&[(json!({}), false)])}),
        json!({"tools": tools(&[(json!({}), true)]), "tool_choice": "none"}),
    ] {
        let (held, warnings) = asked(&CALLING, &fields).unwrap();
        assert!(held.is_none() && warnings.is_empty(), "{fields}");
    }
}

/// A call can be forced only of a tool that is offered, by a model whose calls yas reads.
#[test]
fn a_call_that_cannot_be_had_is_refused() {
    let offered = tools(&[(json!({}), false)]);
    for (form, tools, choice, why) in [
        (&CALLING, json!([]), json!("required"), "no tools"),
        (&CALLING, offered.clone(), named("other"), "other"),
        (
            &SILENT,
            offered.clone(),
            json!("required"),
            "how this model",
        ),
        (&SILENT, offered, named("a"), "how this model"),
    ] {
        let fields = json!({"tools": tools, "tool_choice": choice});
        let refused = asked(form, &fields).unwrap_err().to_string();
        assert!(
            refused.contains("tool_choice") && refused.contains(why),
            "{refused}"
        );
    }
}

/// Of several schemas the one that cannot be enforced is named: a strict one refuses the request, another is told.
#[test]
fn the_schema_that_is_not_enforced_is_named() {
    let object = |property: Value| json!({"type": "object", "properties": {"p": property}});
    let fine = object(json!({"type": "integer"}));
    let unique = object(json!({"type": "array", "uniqueItems": true}));
    let wrong = object(json!({"type": "nonsense"}));
    for unenforced in [&unique, &wrong] {
        let offered = tools(&[(fine.clone(), true), (unenforced.clone(), true)]);
        let refused = asked(&CALLING, &json!({"tools": offered})).unwrap_err();
        let Refused::Schema { param, .. } = refused else {
            panic!("{refused}");
        };
        assert_eq!(param, "tools[1].function.parameters");
    }
    let offered = tools(&[(fine, true), (wrong, false)]);
    let format = json!({"type": "json_object", "schema": unique});
    let both = json!({"tools": offered, "response_format": format});
    let (held, warnings) = asked(&CALLING, &both).unwrap();
    assert!(held.is_some());
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].param, "response_format.schema");
    assert!(warnings[0].message.contains("uniqueItems"));
}

/// Strict tools of a model whose calls yas does not read are told of, and the format is held.
#[test]
fn strict_tools_that_cannot_be_read_are_told() {
    let offered = tools(&[(json!({}), true)]);
    let (held, warnings) = asked(&SILENT, &json!({"tools": offered})).unwrap();
    assert!(held.is_none());
    assert_eq!(warnings[0].param, "tools[0].function.parameters");
    let format = json!({"type": "json_schema", "json_schema": {"schema": {"const": 5}}});
    let both = json!({"tools": offered, "response_format": format});
    let (held, warnings) = asked(&SILENT, &both).unwrap();
    let Some(Constraint::Whole(mut grammar)) = held else {
        panic!("{held:?}");
    };
    assert_eq!(written(&mut grammar, "\n\n5"), (3, true));
    assert_eq!(warnings.len(), 1);
}
