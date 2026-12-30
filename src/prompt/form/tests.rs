use super::{Answer, Form, Marks, Stage};
use crate::chat::ChatTemplate;
use crate::model_files::Value;
use crate::openai::{Message, Thinking};
use crate::prompt::{answers, asks};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::{TOKENIZER, VOCABULARY, metadata, strings};
use crate::tokens::{Position, TokenId};
use crate::tools::Syntax;
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::{Arc, LazyLock};

/// The fixture vocabulary with `names` for some of its tokens.
fn renamed(names: &[(usize, &str)]) -> Arc<Tokenizer> {
    let mut tokens = VOCABULARY.tokens.clone();
    for (id, name) in names {
        tokens[*id] = (*name).into();
    }
    let vocabulary = metadata(|pairs| {
        let listed = (pairs.iter_mut()).find(|(key, _)| *key == "tokenizer.ggml.tokens");
        listed.unwrap().1 = strings(&tokens);
    });
    Arc::new(Tokenizer::from_metadata(&vocabulary).unwrap())
}

fn form(template: &str, tokenizer: &Arc<Tokenizer>) -> (ChatTemplate, Form) {
    let eos = tokenizer.control_text(tokenizer.eos()).unwrap();
    let template = ChatTemplate::new(template.to_owned(), "", &eos).unwrap();
    let form = Form::of(&template, Arc::clone(tokenizer));
    (template, form)
}

/// Where the answer to `messages` starts, as `template` writes their prompt.
fn started(
    (template, form): &(ChatTemplate, Form),
    tokenizer: &Tokenizer,
    messages: &[Message],
    thinking: Thinking,
) -> Stage {
    let prompt = template.render(messages, &[], true, thinking).unwrap();
    form.start(&tokenizer.encode(&prompt).unwrap())
}

const DEEPSEEK: &str = include_str!("../../chat/testdata/deepseek-v4.1.jinja");

/// DeepSeek-V4.1's form: answers open with `<｜Assistant｜>`, reason between `<think>` and
/// `</think>`, and end with the end of sentence, after calls too.
#[test]
fn deepseeks_form_is_read_from_its_template() {
    let tokenizer = Arc::new(crate::tokenizer::fixture::tokenizer());
    let read = form(DEEPSEEK, &tokenizer);
    let marks = Marks {
        open: TokenId(740),
        close: TokenId(741),
    };
    assert_eq!(read.1.calls(), Some(Syntax::DeepSeek));
    assert_eq!(read.1.reasoning(), Some(marks));
    assert_eq!(read.1.opening, [TokenId(739)]);
    assert!(read.1.ends.iter().all(|end| *end == TOKENIZER.eos()));
    let messages = [asks("what does <think> do?")];
    let start = |thinking| started(&read, &tokenizer, &messages, thinking);
    assert_eq!(start(Thinking::On), Stage::Reasoning);
    assert_eq!(start(Thinking::Off), Stage::Text);
}

/// An answer reasons from the mark that opens its reasoning, when that comes first, up to the one
/// that closes it; marks after that are text.
#[test]
fn an_answer_reasons_between_the_marks_it_starts_with() {
    let (_, form) = form(DEEPSEEK, &Arc::new(crate::tokenizer::fixture::tokenizer()));
    let Marks { open, close } = form.reasoning().unwrap();
    let word = TokenId(5);
    let stages = |mut stage: Stage, tokens: &[TokenId]| -> Vec<Stage> {
        let mut after = |token: &TokenId| {
            stage = form.after(stage, *token);
            stage
        };
        tokens.iter().map(&mut after).collect()
    };
    let reasoned = stages(Stage::Begun, &[open, word, open, close, word, open]);
    let (within, text) = reasoned.split_at(3);
    assert_eq!(within, [Stage::Reasoning; 3]);
    assert_eq!(text, [Stage::Text; 3]);
    let plain = stages(Stage::Begun, &[word, open, close]);
    assert_eq!(plain, [Stage::Text; 3]);
    let on = stages(Stage::Reasoning, &[word, close, open]);
    assert_eq!(on, [Stage::Reasoning, Stage::Text, Stage::Text]);
}

/// A template whose every turn opens with `<|im_start|>` and its role and ends with `<|im_end|>`,
/// and which writes calls as Qwen4 does.
const TURNS: &str = "{%- for message in messages -%}\
{{- '<|im_start|>' + message.role + '\n' -}}\
{%- if message.role == 'assistant' -%}\
{{- '<think>' + (message.reasoning_content or '') + '</think>' -}}\
{%- endif -%}\
{{- message.content or '' -}}\
{%- for call in message.tool_calls or [] -%}\
{{- '<tool_call>\n<function=' + call.function.name + '>\n' -}}\
{%- for name, value in call.function.arguments|items -%}\
{{- '<parameter=' + name + '>\n' + value + '\n</parameter>\n' -}}\
{%- endfor -%}\
{{- '</function>\n</tool_call>' -}}\
{%- endfor -%}\
{{- '<|im_end|>\n' -}}\
{%- endfor -%}\
{%- if add_generation_prompt -%}\
{{- '<|im_start|>assistant\n<think>' -}}\
{%- if not enable_thinking -%}{{- '</think>' -}}{%- endif -%}\
{%- endif -%}";

static TURNS_TOKENIZER: LazyLock<Arc<Tokenizer>> =
    LazyLock::new(|| renamed(&[(1, "<|im_end|>"), (2, "<|im_start|>")]));

/// Where a template opens every turn alike, the role after it tells an answer's.
#[test]
fn an_answer_is_told_from_other_turns_that_open_and_end_alike() {
    let tokenizer = &TURNS_TOKENIZER;
    let read = form(TURNS, tokenizer);
    assert_eq!(read.1.calls(), Some(Syntax::Qwen));
    let opening = tokenizer.encode("<|im_start|>assistant").unwrap();
    assert_eq!(read.1.opening, opening);
    let start = |thinking| started(&read, tokenizer, &[asks("Hi")], thinking);
    assert_eq!(start(Thinking::On), Stage::Reasoning);
    assert_eq!(start(Thinking::Off), Stage::Text);
}

/// Mistral 5 writes no mark of whose turn begins: an answer opens with the token that ends the
/// question, and the model opens its reasoning itself.
#[test]
fn mistrals_form_is_read_from_its_template() {
    let template = "{%- for m in messages -%}\
        {%- if m.role == 'assistant' -%}\
        {%- if m.reasoning_content -%}{{- '[THINK]' + m.reasoning_content + '[/THINK]' -}}{%- endif -%}\
        {{- m.content or '' -}}\
        {%- for call in m.tool_calls or [] -%}\
        {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + call.function.arguments|tojson -}}\
        {%- endfor -%}{{- eos_token -}}\
        {%- else -%}{{- '[INST]' + m.content + '[/INST]' -}}{%- endif -%}\
        {%- endfor -%}";
    let names = [
        (0, "[TOOL_CALLS]"),
        (2, "[ARGS]"),
        (738, "[INST]"),
        (739, "[/INST]"),
        (740, "[THINK]"),
        (741, "[/THINK]"),
    ];
    let tokenizer = renamed(&names);
    let read = form(template, &tokenizer);
    let marks = Marks {
        open: TokenId(740),
        close: TokenId(741),
    };
    assert_eq!(read.1.calls(), Some(Syntax::Mistral));
    assert_eq!(read.1.reasoning(), Some(marks));
    assert_eq!(read.1.opening, [TokenId(739)]);
    assert_eq!(read.1.ends, [tokenizer.eos()]);
    let start = started(&read, &tokenizer, &[asks("Hi")], Thinking::On);
    assert_eq!(start, Stage::Begun);
}

/// A template that refuses to render without reasoning is probed with it: its calls, marks and ends are read.
#[test]
fn a_template_that_refuses_one_setting_is_probed_by_the_other() {
    let template = "{%- if enable_thinking is false -%}{{- raise_exception('off') -}}{%- endif -%}\
        {%- for m in messages -%}\
        {%- if m.role == 'assistant' -%}\
        {%- if m.reasoning_content -%}{{- '[THINK]' + m.reasoning_content + '[/THINK]' -}}{%- endif -%}\
        {{- m.content or '' -}}\
        {%- for call in m.tool_calls or [] -%}\
        {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + call.function.arguments|tojson -}}\
        {%- endfor -%}{{- eos_token -}}\
        {%- else -%}{{- '[INST]' + m.content + '[/INST]' -}}{%- endif -%}\
        {%- endfor -%}";
    let names = [
        (0, "[TOOL_CALLS]"),
        (2, "[ARGS]"),
        (738, "[INST]"),
        (739, "[/INST]"),
        (740, "[THINK]"),
        (741, "[/THINK]"),
    ];
    let tokenizer = renamed(&names);
    let read = form(template, &tokenizer);
    let marks = Marks {
        open: TokenId(740),
        close: TokenId(741),
    };
    assert_eq!(read.1.calls(), Some(Syntax::Mistral));
    assert_eq!(read.1.reasoning(), Some(marks));
    assert_eq!(read.1.opening, [TokenId(739)]);
    assert_eq!(read.1.ends, [tokenizer.eos()]);
}

/// The marks of a vocabulary may end in a suffix of its own, as Hy4.1's do: an answer shows them without, and the calls
/// and the reasoning are found by them.
#[test]
fn marks_are_read_without_the_suffix_of_their_vocabulary() {
    let template = "{%- for m in messages -%}\
        {%- if m.role == 'assistant' -%}\
        {{- '<bot:own><think:own>' + (m.reasoning_content or '') + '</think:own>' + (m.content or '') -}}\
        {%- if m.tool_calls -%}{{- '<tool_calls:own>' -}}\
        {%- for call in m.tool_calls -%}{{- '<tool_call:own>' + call.function.name -}}\
        {%- for key, value in call.function.arguments.items() -%}\
        {{- '<arg_key:own>' + key + '</arg_key:own><arg_value:own>' + value + '</arg_value:own>' -}}\
        {%- endfor -%}{{- '</tool_call:own>' -}}{%- endfor -%}\
        {{- '</tool_calls:own>' -}}{%- endif -%}{{- '<end:own>' -}}\
        {%- else -%}{{- '<user:own>' + m.content -}}{%- endif -%}\
        {%- endfor -%}\
        {%- if add_generation_prompt -%}{{- '<bot:own><think:own>' -}}{%- endif -%}";
    let names = ["think", "tool_calls", "tool_call", "arg_key", "arg_value"];
    let marks = names
        .iter()
        .flat_map(|name| ["", "/"].map(|end| format!("<{end}{name}:own>")));
    let turns = ["bot", "user", "end"].map(|name| format!("<{name}:own>"));
    let mut tokens = VOCABULARY.tokens.clone();
    let first = u32::try_from(tokens.len()).unwrap();
    tokens.extend(marks.chain(turns));
    let types = |i: usize| Value::I32(VOCABULARY.types.get(i).copied().unwrap_or(3));
    let vocabulary = metadata(|pairs| {
        for (key, value) in pairs {
            match *key {
                "tokenizer.ggml.tokens" => *value = strings(&tokens),
                "tokenizer.ggml.token_type" => {
                    *value = Value::Array((0..tokens.len()).map(types).collect());
                }
                _ => {}
            }
        }
    });
    let tokenizer = Arc::new(Tokenizer::from_metadata(&vocabulary).unwrap());
    let read = form(template, &tokenizer);
    let shown = super::shown(
        "<bot:own><think:own>a</think:own><tool_calls:own>",
        &tokenizer,
    );
    assert_eq!(shown.unwrap(), "<think>a</think><tool_calls>");
    assert_eq!(read.1.calls(), Some(Syntax::Hy));
    let marks = Marks {
        open: TokenId(first),
        close: TokenId(first + 1),
    };
    assert_eq!(read.1.reasoning(), Some(marks));
    assert_eq!(read.1.opening, [TokenId(first + 10)]);
    assert_eq!(read.1.ends, [tokenizer.eos(), TokenId(first + 12)]);
    let start = started(&read, &tokenizer, &[asks("Hi")], Thinking::On);
    assert_eq!(start, Stage::Reasoning);
}

/// A model may have marks of its own, open its reasoning itself, and end an answer with what
/// opens the next turn.
#[test]
fn marks_and_ends_are_those_the_template_writes() {
    let template = "{%- for message in messages -%}\
        {%- if message.role == 'assistant' -%}{{- '<bot>' -}}\
        {%- if message.reasoning_content -%}\
        {{- '<thoughts>\n' + message.reasoning_content + '\n</thoughts>\n' -}}\
        {%- endif -%}{{- message.content -}}\
        {%- else -%}{{- '<user>' + message.content -}}{%- endif -%}\
        {%- endfor -%}\
        {%- if add_generation_prompt -%}{{- '<bot>' -}}{%- endif -%}";
    let names = [
        (0, "<thoughts>"),
        (2, "</thoughts>"),
        (738, "<user>"),
        (739, "<bot>"),
    ];
    let tokenizer = renamed(&names);
    let read = form(template, &tokenizer);
    let marks = Marks {
        open: TokenId(0),
        close: TokenId(2),
    };
    assert_eq!(read.1.reasoning(), Some(marks));
    assert!(read.1.ends(tokenizer.eos()) && read.1.ends(TokenId(738)));
    let messages = [asks("what is <thoughts>?")];
    let start = started(&read, &tokenizer, &messages, Thinking::On);
    assert_eq!(start, Stage::Begun);
}

/// A template that drops earlier reasoning leaves the vocabulary's marks, and one that writes calls
/// as plain JSON, or not at all, has no syntax that is read.
#[test]
fn a_form_the_template_does_not_show_is_the_vocabularys_or_unknown() {
    let tokenizer = Arc::new(crate::tokenizer::fixture::tokenizer());
    let json = "{% for m in messages %}{{ m.content or '' }}{{ m.tool_calls|tojson }}{% endfor %}";
    for template in [json, "{% for m in messages %}{{ m.content }}{% endfor %}"] {
        let (_, read) = form(template, &tokenizer);
        assert_eq!(read.calls(), None);
        assert_eq!(read.reasoning().unwrap().close, TokenId(741));
        assert_eq!(read.opening, []);
    }
}

/// The metadata names more tokens an answer may end with, each where it is a control token.
#[test]
fn the_metadata_names_ends() {
    let ends = |key, token| {
        let vocabulary = metadata(|pairs| pairs.push((key, Value::U32(token))));
        let tokenizer = Arc::new(Tokenizer::from_metadata(&vocabulary).unwrap());
        form("{{ messages[0].content }}", &tokenizer)
            .1
            .ends(TokenId(token))
    };
    for key in [
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
        "tokenizer.ggml.padding_token_id",
    ] {
        assert!(ends(key, 2), "{key}");
        assert!(!ends(key, 5), "{key}");
    }
}

proptest! {
    /// Each answer of a conversation is found from the start of its turn to the token that ends it,
    /// whatever the turns around it, and the one a prompt asks for is open.
    #[test]
    fn answers_are_found_where_their_turns_are(
        roles in vec((any::<bool>(), "[a-z <|>\n]{0,12}"), 1..8),
    ) {
        static READ: LazyLock<(ChatTemplate, Form)> = LazyLock::new(|| form(TURNS, &TURNS_TOKENIZER));
        let (template, read) = &*READ;
        let said = |(answer, text): &(bool, String)| if *answer { answers(text) } else { asks(text) };
        let messages: Vec<Message> = roles.iter().map(said).collect();
        let tokens = |messages: &[Message], open| {
            let text = template.render(messages, &[], open, Thinking::Off).unwrap();
            TURNS_TOKENIZER.encode(&text).unwrap()
        };
        let position = |at: usize| Position(u32::try_from(at).unwrap());
        let mut expected: Vec<Answer> = (roles.iter().enumerate())
            .filter(|(_, (answer, _))| *answer)
            .map(|(at, _)| Answer {
                start: position(tokens(&messages[..at], false).len()),
                // White space follows the token that ends a turn.
                end: (tokens(&messages[..=at], false).iter())
                    .rposition(|&token| token == TURNS_TOKENIZER.eos())
                    .map(position),
            })
            .collect();
        let start = position(tokens(&messages, false).len());
        expected.push(Answer { start, end: None });
        prop_assert_eq!(read.answers(&tokens(&messages, true)), expected);
    }
}
