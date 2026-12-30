use super::{CallReader, Part, Syntax};
use crate::chat::ChatTemplate;
use crate::openai::{
    Arguments, Content, FunctionCall, Message, Thinking, Tool, ToolCall, ToolCallId,
};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{Index, select};
use serde_json::{Map, Value, json};
use std::sync::LazyLock;

/// The tools the models were offered when they wrote the answers below.
static TOOLS: LazyLock<Vec<Tool>> = LazyLock::new(|| {
    let text = json!({"type": "string"});
    let filter = json!({"type": "object", "properties": {"depth": {"type": "integer"}}});
    vec![
        tool(
            "read_file",
            &json!({"path": text, "limit": {"type": "integer"}}),
        ),
        tool(
            "write_file",
            &json!({"path": text, "content": text, "overwrite": {"type": "boolean"}}),
        ),
        tool("search", &json!({"query": text, "filter": filter})),
        tool("now", &json!({})),
    ]
});

fn tool(name: &str, properties: &Value) -> Tool {
    let parameters = json!({"type": "object", "properties": properties});
    let function = json!({"name": name, "parameters": parameters});
    serde_json::from_value(json!({"type": "function", "function": function})).unwrap()
}

fn call(name: &str, arguments: &Value) -> Part {
    Part::Call(FunctionCall {
        name: name.into(),
        arguments: Arguments(arguments.as_object().unwrap().clone()),
    })
}

fn text(text: &str) -> Part {
    Part::Text(text.into())
}

/// The parts of the answer `pieces` make, as they are settled.
fn parts<'p>(
    syntax: Syntax,
    tools: &[Tool],
    pieces: impl IntoIterator<Item = &'p str>,
) -> Vec<Part> {
    let mut reader = CallReader::new(syntax, tools);
    let mut parts: Vec<Part> = pieces.into_iter().flat_map(|p| reader.push(p)).collect();
    parts.extend(reader.finish());
    parts
}

/// The texts and calls of the answer `pieces` make, texts that follow each other as one.
fn read<'p>(
    syntax: Syntax,
    tools: &[Tool],
    pieces: impl IntoIterator<Item = &'p str>,
) -> Vec<Part> {
    let mut joined: Vec<Part> = Vec::new();
    for part in parts(syntax, tools, pieces) {
        match (joined.last_mut(), part) {
            (_, Part::Markup(_)) => {}
            (Some(Part::Text(before)), Part::Text(text)) => before.push_str(&text),
            (_, part) => joined.push(part),
        }
    }
    joined
}

fn qwen(answer: &str) -> Vec<Part> {
    read(Syntax::Qwen, &TOOLS, [answer])
}

fn deepseek(answer: &str) -> Vec<Part> {
    read(Syntax::DeepSeek, &TOOLS, [answer])
}

fn mistral(answer: &str) -> Vec<Part> {
    read(Syntax::Mistral, &TOOLS, [answer])
}

fn glm(answer: &str) -> Vec<Part> {
    read(Syntax::Glm, &TOOLS, [answer])
}

fn hy(answer: &str) -> Vec<Part> {
    read(Syntax::Hy, &TOOLS, [answer])
}

const HY_TWO: &str = "I'll read both files at once.<tool_calls><tool_call>read_file<arg_key>path</arg_key>\
    <arg_value>a.txt</arg_value><arg_key>limit</arg_key><arg_value>20</arg_value></tool_call>\
    <tool_call>read_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call></tool_calls>";

const GLM_TWO: &str = "I'll read both files at once.<tool_call>read_file<arg_key>path</arg_key>\
<arg_value>a.txt</arg_value><arg_key>limit</arg_key><arg_value>20</arg_value></tool_call>\
<tool_call>read_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>";

const MISTRAL_TWO: &str = "I'll read both files at once.[TOOL_CALLS]read_file[ARGS]{\"path\": \"a}.txt\", \
\"limit\": 20}[TOOL_CALLS]read_file[ARGS]{\"path\": \"b.txt\"}";

const QWEN_TWO: &str = "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n\
</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nb.txt\n\
</parameter>\n</function>\n</tool_call>";

const QWEN_WRITE: &str = "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/x.py\n\
</parameter>\n<parameter=content>\ndef f():\n    \"\"\"Docs.\"\"\"\n    print(\"a < b & c\")\n\n\
</parameter>\n<parameter=overwrite>\nTrue\n</parameter>\n</function>\n</tool_call>";

const DEEPSEEK_TWO: &str = "I'll read both files at once.\n\n<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"read_file\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">a.txt</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"limit\" string=\"false\">20</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"read_file\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">b.txt</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n</｜DSML｜ calls>";

#[test]
fn qwens_calls_are_read_as_it_writes_them() {
    let two = [
        call("read_file", &json!({"path": "a.txt"})),
        call("read_file", &json!({"path": "b.txt"})),
    ];
    assert_eq!(qwen(QWEN_TWO), two);
    let content = "def f():\n    \"\"\"Docs.\"\"\"\n    print(\"a < b & c\")\n";
    let written = json!({"path": "/tmp/x.py", "content": content, "overwrite": true});
    assert_eq!(qwen(QWEN_WRITE), [call("write_file", &written)]);
    let nested = "<tool_call>\n<function=search>\n<parameter=query>\nfn main\n</parameter>\n\
        <parameter=filter>\n{\"extensions\": [\".rs\"], \"depth\": 3}\n</parameter>\n</function>\n\
        </tool_call>";
    let found = json!({"query": "fn main", "filter": {"extensions": [".rs"], "depth": 3}});
    assert_eq!(qwen(nested), [call("search", &found)]);
    let bare = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    assert_eq!(qwen(bare), [call("now", &json!({}))]);
}

#[test]
fn deepseeks_calls_are_read_as_it_writes_them() {
    let two = [
        text("I'll read both files at once."),
        call("read_file", &json!({"path": "a.txt", "limit": 20})),
        call("read_file", &json!({"path": "b.txt"})),
    ];
    assert_eq!(deepseek(DEEPSEEK_TWO), two);
    let bare = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"now\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(deepseek(bare), [call("now", &json!({}))]);
}

#[test]
fn mistrals_calls_are_read_as_it_writes_them() {
    let two = [
        text("I'll read both files at once."),
        call("read_file", &json!({"path": "a}.txt", "limit": 20})),
        call("read_file", &json!({"path": "b.txt"})),
    ];
    assert_eq!(mistral(MISTRAL_TWO), two);
    let nested = "[TOOL_CALLS]search[ARGS]{\"query\": \"fn\", \"filter\": {\"depth\": 3}}";
    let found = json!({"query": "fn", "filter": {"depth": 3}});
    assert_eq!(mistral(nested), [call("search", &found)]);
    let bare = "[TOOL_CALLS]now[ARGS]{}";
    assert_eq!(mistral(bare), [call("now", &json!({}))]);
}

#[test]
fn glms_calls_are_read_as_it_writes_them() {
    let two = [
        text("I'll read both files at once."),
        call("read_file", &json!({"path": "a.txt", "limit": 20})),
        call("read_file", &json!({"path": "b.txt"})),
    ];
    assert_eq!(glm(GLM_TWO), two);
    assert_eq!(
        glm(&GLM_TWO
            .replace("><", ">\n<")
            .replace("read_file", "read_file\n")),
        two
    );
    let content = "\n<arg_key>path</arg_key>\n<arg_value>x</arg_value>, then 5\n";
    let write = format!(
        "<tool_call>write_file<arg_key>content</arg_key><arg_value>{content}</arg_value>\
         <arg_key>overwrite</arg_key><arg_value>true</arg_value></tool_call>"
    );
    let written = json!({"content": content, "overwrite": true});
    assert_eq!(glm(&write), [call("write_file", &written)]);
    let bare = "<tool_call>now</tool_call>";
    assert_eq!(glm(bare), [call("now", &json!({}))]);
}

/// Hy4.1's block holds one or more calls, a call without arguments in front of one with some too, and
/// is text where it holds none or something else.
#[test]
fn hys_calls_are_read_as_it_writes_them() {
    let two = [
        text("I'll read both files at once."),
        call("read_file", &json!({"path": "a.txt", "limit": 20})),
        call("read_file", &json!({"path": "b.txt"})),
    ];
    assert_eq!(hy(HY_TWO), two);
    assert_eq!(hy(&HY_TWO.replace("><", ">\n<")), two);
    let mixed = "<tool_calls><tool_call>now</tool_call><tool_call>read_file<arg_key>path</arg_key>\
                 <arg_value></tool_calls></arg_value></tool_call></tool_calls>";
    let read = call("read_file", &json!({"path": "</tool_calls>"}));
    assert_eq!(hy(mixed), [call("now", &json!({})), read]);
    for none in ["<tool_calls></tool_calls>", "<tool_calls>now</tool_calls>"] {
        assert_eq!(hy(none), [text(none)]);
    }
}

/// V4 writes the tags without the space and names the block `tool_calls`.
#[test]
fn deepseeks_calls_are_read_in_v4s_spelling() {
    let v4 = DEEPSEEK_TWO
        .replace("｜ calls", "｜tool_calls")
        .replace("｜ ", "｜");
    assert_eq!(deepseek(&v4), deepseek(DEEPSEEK_TWO));
}

#[test]
fn a_deepseek_call_outside_a_block_counts() {
    let bare = "Look:\n<｜DSML｜ invoke name=\"now\">\n</｜DSML｜ invoke>\ndone";
    let parts = [text("Look:"), call("now", &json!({})), text("\ndone")];
    assert_eq!(deepseek(bare), parts);
}

/// A value that DeepSeek-V4.1 marks as JSON and that is none reaches the client as text, for the
/// client to refuse.
#[test]
fn a_deepseek_value_that_is_not_the_json_it_claims_is_text() {
    let wrong = DEEPSEEK_TWO.replace(">20<", ">twenty<");
    let limit = json!({"path": "a.txt", "limit": "twenty"});
    assert_eq!(deepseek(&wrong)[1], call("read_file", &limit));
}

/// Qwen's value for a parameter of `schema`, whose references lead to `$defs`.
fn qwen_value(schema: &Value, written: &str) -> Value {
    let parameters = json!({
        "properties": {"v": schema},
        "$defs": {"Name": {"type": "string"}, "Loop": {"$ref": "#/$defs/Loop"}}
    });
    let function = json!({"name": "f", "parameters": parameters});
    let tool = serde_json::from_value(json!({"function": function})).unwrap();
    let answer = format!(
        "<tool_call>\n<function=f>\n<parameter=v>\n{written}\n</parameter>\n</function>\n</tool_call>"
    );
    match &read(Syntax::Qwen, &[tool], [answer.as_str()])[..] {
        [Part::Call(call)] => call.arguments.0["v"].clone(),
        other => panic!("{other:?}"),
    }
}

/// Qwen writes values without their types: a parameter that takes text gets it as written, and
/// any other gets the JSON or Python literal it is.
#[test]
fn a_qwen_value_has_the_type_its_schema_gives_it() {
    let string = json!({"type": "string"});
    let integer = json!({"type": "integer"});
    let optional = json!({"anyOf": [{"type": "string"}, {"type": "null"}]});
    let cases = [
        (&string, "5", json!("5")),
        (&string, "null", json!("null")),
        (&string, "\"quoted\"", json!("\"quoted\"")),
        (&integer, "5", json!(5)),
        (&integer, "five", json!("five")),
        (&json!({"type": "boolean"}), "False", json!(false)),
        (&json!({"type": ["integer", "null"]}), "None", json!(null)),
        (&optional, "null", json!(null)),
        (&optional, "5", json!("5")),
        (&json!({"enum": ["1", "2"]}), "1", json!("1")),
        (&json!({"enum": [1, 2]}), "1", json!(1)),
        (&json!({"$ref": "#/$defs/Name"}), "5", json!("5")),
        (&json!({"$ref": "#/$defs/Loop"}), "5", json!(5)),
        (&json!({}), "[1, \"a\"]", json!([1, "a"])),
        (&json!({}), "plain", json!("plain")),
    ];
    for (schema, written, expected) in cases {
        assert_eq!(qwen_value(schema, written), expected, "{schema} {written}");
    }
}

/// A value may hold the tags of a call, as a file about tool calling does.
#[test]
fn a_qwen_value_may_hold_closing_tags() {
    let value = "ends with </parameter> here\n</tool_call>";
    let string = json!({"type": "string"});
    assert_eq!(qwen_value(&string, value), json!(value));
}

/// A model may end its answer after the last call without the tag that closes it.
#[test]
fn a_whole_call_counts_without_its_last_tag() {
    let cut = QWEN_TWO.strip_suffix("\n</tool_call>").unwrap();
    assert_eq!(qwen(cut), qwen(QWEN_TWO));
    let cut = DEEPSEEK_TWO.strip_suffix("\n</｜DSML｜ calls>").unwrap();
    assert_eq!(deepseek(cut), deepseek(DEEPSEEK_TWO));
    let cut = GLM_TWO.strip_suffix("</tool_call>").unwrap();
    assert_eq!(glm(cut), glm(GLM_TWO));
}

#[test]
fn a_call_cut_short_is_text() {
    let cut = &QWEN_WRITE[..QWEN_WRITE.find("<parameter=overwrite>").unwrap()];
    assert_eq!(qwen(cut), [text(cut)]);
    let cut = "Wait.\n\n<｜DSML｜ invoke name=\"now\">\n";
    assert_eq!(deepseek(cut), [text(cut)]);
    let cut = "Wait.[TOOL_CALLS]read_file[ARGS]{\"path\": \"a.txt\", \"limit\": 2";
    assert_eq!(mistral(cut), [text(cut)]);
    let cut = "Wait.<tool_call>read_file<arg_key>path</arg_key><arg_value>a.txt";
    assert_eq!(glm(cut), [text(cut)]);
}

#[test]
fn a_malformed_call_is_text_and_those_after_it_count() {
    let malformed = "<tool_call>\n{\"name\": \"now\"}\n</tool_call>";
    let answer = format!("{malformed}\n{QWEN_TWO}");
    let mut expected = vec![text(malformed)];
    expected.extend(qwen(QWEN_TWO));
    assert_eq!(qwen(&answer), expected);
    let malformed = "Say [TOOL_CALLS], then a name[ARGS]{}.";
    let mut expected = mistral(MISTRAL_TWO);
    expected[0] = text(&format!("{malformed}I'll read both files at once."));
    assert_eq!(mistral(&format!("{malformed}{MISTRAL_TWO}")), expected);
    let malformed = "<tool_call>{\"name\": \"now\"}</tool_call>";
    let mut expected = glm(GLM_TWO);
    expected[0] = text(&format!("{malformed}I'll read both files at once."));
    assert_eq!(glm(&format!("{malformed}{GLM_TWO}")), expected);
}

/// The text in front of a call reaches the client before the call is whole.
#[test]
fn text_is_passed_on_as_it_comes() {
    let mut reader = CallReader::new(Syntax::Qwen, &TOOLS);
    assert_eq!(reader.push("I look. "), [text("I look.")]);
    assert_eq!(reader.push("Now <tool"), [text(" Now")]);
    assert_eq!(reader.push("s>"), [text(" <tools>")]);
    assert_eq!(reader.push("\n\n<tool_call>"), []);
}

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";

static DEEPSEEK_TEMPLATE: LazyLock<ChatTemplate> = LazyLock::new(|| {
    let source = include_str!("../chat/testdata/deepseek-v4.1.jinja").to_owned();
    ChatTemplate::new(source, BOS, EOS).unwrap()
});

/// A JSON value without floats, its texts full of the characters tags are made of.
fn value() -> impl Strategy<Value = Value> {
    let leaf = prop_oneof![
        3 => "[a-z5</>=\"' \n{}]{0,12}".prop_map(Value::from),
        1 => any::<i64>().prop_map(Value::from),
        1 => any::<bool>().prop_map(Value::from),
        1 => Just(Value::Null),
    ];
    leaf.prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            vec(inner.clone(), 0..3).prop_map(Value::Array),
            vec(("[a-z]{1,3}", inner), 0..3)
                .prop_map(|pairs| Value::Object(pairs.into_iter().collect())),
        ]
    })
}

fn function_call() -> impl Strategy<Value = FunctionCall> {
    let arguments = vec(("[a-z_]{1,6}", value()), 0..4);
    ("[a-z_]{1,8}", arguments).prop_map(|(name, arguments)| FunctionCall {
        name,
        arguments: Arguments(arguments.into_iter().collect()),
    })
}

/// `call` as Qwen4's chat template writes it.
fn as_qwen_writes(call: &FunctionCall) -> String {
    let parameters: Vec<String> = (call.arguments.0.iter())
        .map(|(name, value)| {
            let written = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned);
            format!("<parameter={name}>\n{written}\n</parameter>\n")
        })
        .collect();
    let name = &call.name;
    format!(
        "<tool_call>\n<function={name}>\n{}</function>\n</tool_call>",
        parameters.concat()
    )
}

/// `call` as GLM-5.4's chat template writes it.
fn as_glm_writes(call: &FunctionCall) -> String {
    let arguments = call.arguments.0.iter().map(|(name, value)| {
        let written = value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned);
        format!("<arg_key>{name}</arg_key><arg_value>{written}</arg_value>")
    });
    let arguments: String = arguments.collect();
    format!("<tool_call>{}{arguments}</tool_call>", call.name)
}

/// A tool that declares the arguments of `call` with the types they have.
fn declaring(call: &FunctionCall) -> Tool {
    let kind = |value: &Value| match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    let properties: Map<String, Value> = (call.arguments.0.iter())
        .map(|(name, value)| (name.clone(), json!({"type": kind(value)})))
        .collect();
    tool(&call.name, &Value::Object(properties))
}

/// An answer put together from tags, whole and cut, calls and text.
fn answer(syntax: Syntax) -> impl Strategy<Value = String> {
    let fragments: &[&str] = match syntax {
        Syntax::Qwen => &[
            QWEN_TWO,
            "<tool_call>",
            "</tool_call>",
            "<function=now>",
            "</function>",
            "<tool",
            "<parameter=a>",
            "</parameter>",
            "\n",
            " ",
            "é",
            "text",
        ],
        Syntax::DeepSeek => &[
            DEEPSEEK_TWO,
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"now\">",
            "</｜DSML｜ invoke>",
            "<｜DSML｜tool_calls>",
            "<｜DS",
            "\n",
            " ",
            "é",
            "text",
        ],
        Syntax::Glm => &[
            GLM_TWO,
            "<tool_call>",
            "</tool_call>",
            "now",
            "<tool",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "\n",
            " ",
            "é",
        ],
        Syntax::Hy => &[
            HY_TWO,
            "<tool_calls>",
            "</tool_calls>",
            "<tool_call>",
            "</tool_call>",
            "now",
            "<tool_c",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "\n",
            "é",
        ],
        Syntax::Mistral => &[
            MISTRAL_TWO,
            "[TOOL_CALLS]",
            "now",
            "[ARGS]",
            "[AR",
            "{",
            "}",
            "\"}",
            "\n",
            " ",
            "é",
            "text",
        ],
    };
    vec(select(fragments.to_vec()), 0..10).prop_map(|fragments| fragments.concat())
}

fn written() -> impl Strategy<Value = (Syntax, String)> {
    prop_oneof![
        answer(Syntax::Qwen).prop_map(|answer| (Syntax::Qwen, answer)),
        answer(Syntax::DeepSeek).prop_map(|answer| (Syntax::DeepSeek, answer)),
        answer(Syntax::Mistral).prop_map(|answer| (Syntax::Mistral, answer)),
        answer(Syntax::Glm).prop_map(|answer| (Syntax::Glm, answer)),
        answer(Syntax::Hy).prop_map(|answer| (Syntax::Hy, answer)),
    ]
}

proptest! {
    /// What DeepSeek's chat template writes for calls reads as those calls.
    #[test]
    fn deepseeks_template_and_the_reader_agree(calls in vec(function_call(), 1..4)) {
        let made = |function: &FunctionCall| ToolCall {
            id: ToolCallId("a".into()),
            function: function.clone(),
        };
        let messages = [Message::Assistant { name: None,
            content: Some(Content::Text("Looking.".into())),
            reasoning_content: None,
            tool_calls: Some(calls.iter().map(made).collect()),
        }];
        let prompt = DEEPSEEK_TEMPLATE.render(&messages, &[], false, Thinking::Off).unwrap();
        let answer = &prompt[prompt.find("Looking.").unwrap()..prompt.rfind(EOS).unwrap()];
        let mut expected = vec![text("Looking.")];
        expected.extend(calls.into_iter().map(Part::Call));
        prop_assert_eq!(read(Syntax::DeepSeek, &[], [answer]), expected);
    }

    /// What Qwen4's chat template writes for a call reads as that call, given its tool.
    #[test]
    fn qwens_template_and_the_reader_agree(call in function_call()) {
        let parts = read(Syntax::Qwen, &[declaring(&call)], [as_qwen_writes(&call).as_str()]);
        prop_assert_eq!(parts, [Part::Call(call)]);
    }

    /// What GLM-5.4's chat template writes for calls reads as those calls, given their tools.
    #[test]
    fn glms_template_and_the_reader_agree(call in function_call()) {
        let parts = read(Syntax::Glm, &[declaring(&call)], [as_glm_writes(&call).as_str()]);
        prop_assert_eq!(parts, [Part::Call(call)]);
    }

    /// What Hy4.1's chat template writes for calls reads as those calls, given their tools.
    #[test]
    fn hys_template_and_the_reader_agree(calls in vec(function_call(), 1..4)) {
        let written: String = calls.iter().map(as_glm_writes).collect();
        // Of tools with one name, the first declares what its calls take.
        prop_assume!(calls.iter().enumerate().all(|(i, call)| calls[..i].iter().all(|c| c.name != call.name)));
        let tools: Vec<Tool> = calls.iter().map(declaring).collect();
        let parts = read(Syntax::Hy, &tools, [format!("<tool_calls>{written}</tool_calls>").as_str()]);
        prop_assert_eq!(parts, calls.into_iter().map(Part::Call).collect::<Vec<_>>());
    }

    /// What Mistral 5's chat template writes for calls reads as those calls.
    #[test]
    fn mistrals_template_and_the_reader_agree(calls in vec(function_call(), 1..4)) {
        let written = |call: &FunctionCall| {
            format!("[TOOL_CALLS]{}[ARGS]{}", call.name, Value::Object(call.arguments.0.clone()))
        };
        let answer: String = calls.iter().map(written).collect();
        let expected: Vec<Part> = calls.into_iter().map(Part::Call).collect();
        prop_assert_eq!(mistral(&answer), expected);
    }

    /// An answer reads the same however the model's tokens cut it into pieces.
    #[test]
    fn pieces_read_as_the_whole((syntax, answer) in written(), cuts in vec(any::<Index>(), 0..12)) {
        let mut at: Vec<usize> = (cuts.iter())
            .map(|cut| answer.floor_char_boundary(cut.index(answer.len() + 1)))
            .chain([0, answer.len()])
            .collect();
        at.sort_unstable();
        let pieces = at.windows(2).map(|ends| &answer[ends[0]..ends[1]]);
        prop_assert_eq!(read(syntax, &TOOLS, pieces), read(syntax, &TOOLS, [answer.as_str()]));
    }

    /// Texts and markup are the answer's bytes in order, however its tokens cut it.
    #[test]
    fn texts_and_markup_cover_the_answer((syntax, answer) in written()) {
        let characters: Vec<&str> = answer.split_inclusive(|_: char| true).collect();
        for pieces in [vec![answer.as_str()], characters] {
            let mut rest = answer.as_str();
            for part in parts(syntax, &TOOLS, pieces) {
                let after = match &part {
                    Part::Text(text) => rest.strip_prefix(text.as_str()),
                    Part::Markup(bytes) => rest.get(*bytes..),
                    Part::Call(_) => Some(rest),
                };
                prop_assert!(after.is_some(), "{part:?} at {rest:?}");
                rest = after.unwrap();
            }
            prop_assert_eq!(rest, "");
        }
    }

    /// An answer without a call reaches the client as the model wrote it.
    #[test]
    fn an_answer_without_calls_is_its_text((syntax, answer) in written()) {
        let parts = read(syntax, &TOOLS, [answer.as_str()]);
        if !parts.iter().any(|part| matches!(part, Part::Call(_))) {
            let written: Vec<Part> = (!answer.is_empty()).then(|| text(&answer)).into_iter().collect();
            prop_assert_eq!(parts, written);
        }
    }
}
