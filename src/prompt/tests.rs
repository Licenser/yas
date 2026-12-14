use super::{PromptError, Prompter};
use crate::chat::ChatTemplate;
use crate::gguf::Value;
use crate::openai::{Content, Message, Thinking};
use crate::tokenizer::fixture::{metadata, tokenizer};
use crate::tokens::{TokenCount, TokenId};
use proptest::prelude::*;
use std::sync::Arc;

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
        content: Content::Text(text.into()),
    }]
}

#[test]
fn the_templates_markers_become_control_tokens() {
    let prompt = prompter(1000)
        .prompt(&user("Hello there"), Thinking::On)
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
    let refused = prompter(1000).prompt(&user("look: <｜deepseek_image｜>"), Thinking::On);
    assert!(
        matches!(&refused, Err(PromptError::Template(e)) if e.to_string().contains("image")),
        "{refused:?}"
    );
}

#[test]
fn a_prompt_must_leave_room_for_an_answer() {
    let fits = prompter(1000)
        .prompt(&user("Hello there"), Thinking::On)
        .unwrap()
        .tokens;
    let length = u32::try_from(fits.len()).unwrap();
    assert_eq!(
        prompter(length + 1)
            .prompt(&user("Hello there"), Thinking::On)
            .unwrap()
            .tokens,
        fits
    );
    assert!(matches!(
        prompter(length).prompt(&user("Hello there"), Thinking::On),
        Err(PromptError::TooLong { tokens, context })
            if tokens == TokenCount(length) && context == TokenCount(length)
    ));
}

/// A limit lowers the context a prompt must leave room in, and never raises it.
#[test]
fn a_limit_lowers_the_context() {
    let fits = prompter(1000)
        .prompt(&user("Hello there"), Thinking::On)
        .unwrap()
        .tokens;
    let length = u32::try_from(fits.len()).unwrap();
    let mut limited = prompter(1000);
    limited.limit(TokenCount(length));
    assert!(matches!(
        limited.prompt(&user("Hello there"), Thinking::On),
        Err(PromptError::TooLong { context, .. }) if context == TokenCount(length)
    ));
    let mut raised = prompter(length);
    raised.limit(TokenCount(1000));
    assert!(raised.prompt(&user("Hello there"), Thinking::On).is_err());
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
        .prompt(&user("Hello there"), Thinking::On)
        .unwrap();
    assert_eq!(prompt.text, format!("{BOS}Hello there{EOS}"));
    // The fixture's sentence start and end.
    let (bos, eos) = (TokenId(0), TokenId(1));
    let text = tokenizer().encode("Hello there").unwrap();
    assert_eq!(prompt.tokens, [vec![bos], text, vec![eos]].concat());
}

proptest! {
    /// A prompt's text is the conversation as the template wrote it, and its tokens encode that
    /// text, so the text gives back what the model reads.
    #[test]
    fn a_prompts_tokens_encode_its_text(
        said in "[a-zA-Z0-9 ,.!?']{0,40}",
        thinking in prop_oneof![Just(Thinking::Off), Just(Thinking::On)],
    ) {
        let prompt = prompter(1000).prompt(&user(&said), thinking).unwrap();
        prop_assert!(prompt.text.starts_with(BOS));
        prop_assert!(prompt.text.contains(&said));
        prop_assert_eq!(tokenizer().encode(&prompt.text).unwrap(), prompt.tokens);
    }
}
