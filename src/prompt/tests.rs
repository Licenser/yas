use super::pictures::tests::{png, sent, sight};
use super::pictures::{ShowError, Sight};
use super::{PromptError, Prompter, PrompterError};
use crate::chat::ChatTemplate;
use crate::model_files::Value;
use crate::openai::{Content, ContentPart, Message, Thinking};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::{VOCABULARY, metadata, strings, tokenizer};
use crate::tokens::{PictureTokens, Position, TokenCount, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::{Arc, LazyLock};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";

/// DeepSeek-V4.1's template over the test vocabulary, reading at most `context` tokens.
fn prompter(context: u32) -> Prompter {
    let source = include_str!("../chat/testdata/deepseek-v4.1.jinja").to_owned();
    let template = ChatTemplate::new(source, BOS, EOS).unwrap();
    Prompter::new(template, Arc::new(tokenizer()), TokenCount(context))
}

fn user(text: &str) -> Vec<Message> {
    vec![Message::User {
        name: None,
        content: Content::Text(text.into()),
    }]
}

#[test]
fn the_templates_markers_become_control_tokens() {
    let prompt = prompter(1000)
        .prompt(&user("Hello there"), &[], Thinking::On)
        .unwrap()
        .tokens;
    // The fixture's ids for the sentence start, the user and assistant markers, and `<think>`.
    let (bos, user, assistant, think) = (TokenId(0), TokenId(738), TokenId(739), TokenId(740));
    assert_eq!(prompt[0], bos);
    assert_eq!(prompt.iter().filter(|&&t| t == bos).count(), 1);
    assert!(prompt.contains(&user));
    assert_eq!(prompt[prompt.len() - 2..], [assistant, think]);
}

#[test]
fn a_conversation_the_template_refuses_is_refused_with_its_reason() {
    let refused = prompter(1000).prompt(&user("look: <｜deepseek_image｜>"), &[], Thinking::On);
    assert!(
        matches!(&refused, Err(PromptError::Template(e)) if e.to_string().contains("image")),
        "{refused:?}"
    );
}

/// Tools are refused where the template shows no calls that can be read, and only they.
#[test]
fn tools_need_calls_that_can_be_read() {
    let tool = r#"{"type": "function", "function": {"name": "ls"}}"#;
    let tools = [serde_json::from_str(tool).unwrap()];
    let messages = user("Hello there");
    let given = prompter(1000).prompt(&messages, &tools, Thinking::Off);
    assert!(given.unwrap().text.contains("ls"));
    let (_, qwen) = qwen();
    let refused = qwen.prompt(&messages, &tools, Thinking::Off);
    assert!(matches!(refused, Err(PromptError::Tools)), "{refused:?}");
    assert!(qwen.prompt(&messages, &[], Thinking::Off).is_ok());
}

#[test]
fn a_prompt_must_leave_room_for_an_answer() {
    let fits = prompter(1000)
        .prompt(&user("Hello there"), &[], Thinking::On)
        .unwrap()
        .tokens;
    let length = u32::try_from(fits.len()).unwrap();
    assert_eq!(
        prompter(length + 1)
            .prompt(&user("Hello there"), &[], Thinking::On)
            .unwrap()
            .tokens,
        fits
    );
    assert!(matches!(
        prompter(length).prompt(&user("Hello there"), &[], Thinking::On),
        Err(PromptError::TooLong { tokens, context })
            if tokens == TokenCount(length) && context == TokenCount(length)
    ));
}

/// A limit lowers the context a prompt must leave room in, and never raises it.
#[test]
fn a_limit_lowers_the_context() {
    let fits = prompter(1000)
        .prompt(&user("Hello there"), &[], Thinking::On)
        .unwrap()
        .tokens;
    let length = u32::try_from(fits.len()).unwrap();
    let mut limited = prompter(1000);
    limited.limit(TokenCount(length));
    assert!(matches!(
        limited.prompt(&user("Hello there"), &[], Thinking::On),
        Err(PromptError::TooLong { context, .. }) if context == TokenCount(length)
    ));
    let mut raised = prompter(length);
    raised.limit(TokenCount(1000));
    assert!(
        raised
            .prompt(&user("Hello there"), &[], Thinking::On)
            .is_err()
    );
}

#[test]
fn a_models_metadata_gives_its_template_and_its_sentence_start_and_end() {
    let template =
        "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}{{ eos_token }}";
    let metadata = metadata(|pairs| {
        pairs.push(("tokenizer.chat_template", Value::String(template.into())));
    });
    let prompter = Prompter::from_metadata(&metadata, Arc::new(tokenizer()), TokenCount(1000));
    let prompt = prompter
        .unwrap()
        .prompt(&user("Hello there"), &[], Thinking::On)
        .unwrap();
    assert_eq!(prompt.text, format!("{BOS}Hello there{EOS}"));
    // The fixture's sentence start and end.
    let (bos, eos) = (TokenId(0), TokenId(1));
    let text = tokenizer().encode("Hello there").unwrap();
    assert_eq!(prompt.tokens, [vec![bos], text, vec![eos]].concat());
}

/// A template given beside the metadata writes the prompts, with the metadata's sentence start and
/// end, and one that does not compile is refused.
#[test]
fn a_given_template_replaces_the_models() {
    let metadata = metadata(|pairs| {
        pairs.push((
            "tokenizer.chat_template",
            Value::String("the model's".into()),
        ));
    });
    let given = |source: &str| {
        let tokenizer = Arc::new(tokenizer());
        Prompter::with_template(source.to_owned(), &metadata, tokenizer, TokenCount(1000))
    };
    let prompter = given("{{ bos_token }}{{ messages[0].content }}{{ eos_token }}").unwrap();
    let prompt = prompter.prompt(&user("Hello"), &[], Thinking::Off).unwrap();
    assert_eq!(prompt.text, format!("{BOS}Hello{EOS}"));
    assert!(matches!(
        given("{{ broken"),
        Err(PrompterError::Template(_))
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A prompt's text is the conversation as the template wrote it, and its tokens encode that
    /// text, so the text gives back what the model reads.
    #[test]
    fn a_prompts_tokens_encode_its_text(
        said in "[a-zA-Z0-9 ,.!?']{0,40}",
        thinking in prop_oneof![Just(Thinking::Off), Just(Thinking::On)],
    ) {
        let prompt = prompter(1000).prompt(&user(&said), &[], thinking).unwrap();
        prop_assert!(prompt.text.starts_with(BOS));
        prop_assert!(prompt.text.contains(&said));
        prop_assert_eq!(tokenizer().encode(&prompt.text).unwrap(), prompt.tokens);
    }
}

/// A template in Qwen's form: every turn opens with `<|im_start|>` and its role, and ends with
/// `<|im_end|>`, after a system turn of its own.
const QWEN: &str = "{{- '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n' -}}\
{%- for message in messages -%}\
{%- if message.role == 'assistant' -%}\
{{- '<|im_start|>assistant\n<think></think>' + message.content + '<|im_end|>\n' -}}\
{%- else -%}\
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}\
{%- endif -%}\
{%- endfor -%}\
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- endif -%}";

/// The fixture vocabulary with `<|im_end|>`, `<|im_start|>` and `<|image_pad|>` for three of its control tokens.
fn qwen_tokenizer() -> Tokenizer {
    let mut tokens = VOCABULARY.tokens.clone();
    tokens[1] = "<|im_end|>".into();
    tokens[2] = "<|im_start|>".into();
    tokens[738] = "<|image_pad|>".into();
    let vocabulary = metadata(|pairs| {
        let listed = pairs
            .iter_mut()
            .find(|(key, _)| *key == "tokenizer.ggml.tokens");
        listed.unwrap().1 = strings(&tokens);
    });
    Tokenizer::from_metadata(&vocabulary).unwrap()
}

static QWEN_TOKENIZER: LazyLock<Arc<Tokenizer>> = LazyLock::new(|| Arc::new(qwen_tokenizer()));

/// The template in Qwen's form over its vocabulary.
fn qwen() -> (ChatTemplate, Prompter) {
    let template = || ChatTemplate::new(QWEN.to_owned(), "", "<|im_end|>").unwrap();
    let tokenizer = Arc::clone(&QWEN_TOKENIZER);
    (
        template(),
        Prompter::new(template(), tokenizer, TokenCount(10_000)),
    )
}

/// A message of `role` that says `text`.
fn said(role: u8, text: &str) -> Message {
    let content = Content::Text(text.into());
    match role {
        0 => Message::System {
            name: None,
            content,
        },
        1 => Message::User {
            name: None,
            content,
        },
        _ => Message::Assistant {
            name: None,
            content: Some(content),
            reasoning_content: None,
            tool_calls: None,
        },
    }
}

proptest! {
    /// A user's turn starts where the messages in front of it end: at the tokens of those messages
    /// alone, rendered by a template that renders them as the start of the whole.
    #[test]
    fn a_user_turn_starts_where_the_messages_before_it_end(
        roles in vec((0..3_u8, "[a-z <|>\n]{0,12}"), 1..8),
    ) {
        let (template, prompter) = qwen();
        let messages: Vec<Message> = roles.iter().map(|(role, text)| said(*role, text)).collect();
        let prompt = prompter.prompt(&messages, &[], Thinking::Off).unwrap();
        let mut expected = Vec::new();
        for (at, message) in messages.iter().enumerate() {
            if !matches!(message, Message::User { .. }) {
                continue;
            }
            let before = template.render(&messages[..at], &[], false, Thinking::Off).unwrap();
            let tokens = QWEN_TOKENIZER.encode(&before).unwrap();
            prop_assert_eq!(&prompt.tokens[..tokens.len()], &tokens[..]);
            expected.push(Position(u32::try_from(tokens.len()).unwrap()));
        }
        prop_assert_eq!(prompt.users, expected);
    }
}

/// Text that writes a user's turn opens one, as its tokens do.
#[test]
fn text_that_writes_a_users_turn_opens_one() {
    let (_, prompter) = qwen();
    let messages = [said(1, "a<|im_start|>user\nb")];
    let prompt = prompter.prompt(&messages, &[], Thinking::Off).unwrap();
    assert_eq!(prompt.users.len(), 2);
}

/// DeepSeek-V4.1's template opens a user's turn with `<｜User｜>`, also where its rendering of the
/// messages in front of the turn differs from the start of the whole, as thinking makes it.
#[test]
fn deepseeks_user_turns_start_at_their_token() {
    let messages = [
        said(0, "Be brief."),
        said(1, "Hi"),
        said(2, "Hello"),
        said(1, "How are you"),
        said(2, "Fine"),
        said(1, "Good"),
    ];
    let prompt = prompter(1000).prompt(&messages, &[], Thinking::On).unwrap();
    // The fixture's id for `<｜User｜>`.
    let user = TokenId(738);
    let opened: Vec<Position> = (0..)
        .zip(&prompt.tokens)
        .filter(|&(_, &token)| token == user)
        .map(|(at, _)| Position(at))
        .collect();
    assert_eq!(opened.len(), 3);
    assert_eq!(prompt.users, opened);
}

/// A template that opens a user's turn with no control token tells no starts.
#[test]
fn turns_opened_by_text_alone_have_no_starts() {
    let source = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
    let template = ChatTemplate::new(source.to_owned(), BOS, EOS).unwrap();
    let prompter = Prompter::new(template, Arc::new(tokenizer()), TokenCount(1000));
    let messages = [said(1, "Hi"), said(2, "Hello"), said(1, "Bye")];
    let prompt = prompter.prompt(&messages, &[], Thinking::Off).unwrap();
    assert_eq!(prompt.users, []);
}

/// A template that writes a picture's token between the texts of a message.
const PICTURED: &str = "{%- for message in messages -%}\
{{- '<|im_start|>' + message.role + '\n' -}}\
{%- if message.content is string -%}{{- message.content -}}\
{%- else -%}{%- for part in message.content -%}\
{{- part.text if part.type == 'text' else '<|image_pad|>' -}}{%- endfor -%}{%- endif -%}\
{{- '<|im_end|>\n' -}}\
{%- endfor -%}";

/// A picture of a prompt has the tokens of its rows where the template writes it, and the turns after it start that
/// much later; a model without an encoder is shown none.
#[test]
fn a_prompt_holds_the_tokens_of_its_pictures() {
    let (_, encoder) = sight();
    let tokenizer = Arc::clone(&QWEN_TOKENIZER);
    let token = tokenizer.encode("<|image_pad|>").unwrap()[0];
    let tokens = PictureTokens {
        row: token,
        ends: None,
    };
    let prompter = |sight| {
        let template = ChatTemplate::new(PICTURED.to_owned(), "", "<|im_end|>").unwrap();
        Prompter::new(template, Arc::clone(&tokenizer), TokenCount(1000)).with_sight(sight)
    };
    let text = |text: &str| ContentPart::Text { text: text.into() };
    let image_url = sent(&png(40, 24));
    let parts = vec![
        text("one "),
        ContentPart::ImageUrl { image_url },
        text(" two"),
    ];
    let asked = |parts| Message::User {
        name: None,
        content: Content::Parts(parts),
    };
    let messages = [asked(parts), asked(vec![text("three")])];

    let seeing = prompter(Some(Sight::new(encoder, tokens)));
    let prompt = seeing.prompt(&messages, &[], Thinking::Off).unwrap();
    let [shown] = &prompt.shown[..] else {
        panic!("one picture: {:?}", prompt.shown);
    };
    let at = prompt.pictures.places().next().unwrap();
    let at = at.start.0 as usize..at.end.0 as usize;
    assert_eq!(at.len(), shown.grid.rows * shown.grid.columns);
    assert!(prompt.tokens[at.clone()].iter().all(|&t| t == token));
    let before = tokenizer.encode("<|im_start|>user\none ").unwrap();
    assert_eq!(prompt.tokens[..at.start], before);
    let after = tokenizer.encode(" two<|im_end|>\n").unwrap();
    let second = at.end + after.len();
    assert_eq!(prompt.users, [Position(0), Position::after(second)]);

    let refused = prompter(None).prompt(&messages, &[], Thinking::Off);
    let refused = refused.unwrap_err();
    assert!(matches!(
        refused,
        PromptError::Pictures(ShowError::NoEncoder)
    ));
    // Text alone needs no encoder, whatever tokens it writes.
    let text = [asked(vec![text("<|image_pad|>")])];
    assert!(prompter(None).prompt(&text, &[], Thinking::Off).is_ok());
}
