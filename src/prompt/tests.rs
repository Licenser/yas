use super::{PromptError, Prompter};
use crate::chat::ChatTemplate;
use crate::openai::{Content, Message};
use crate::tokenizer::fixture::tokenizer;
use crate::tokens::{TokenCount, TokenId};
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
    let prompt = prompter(1000).prompt(&user("Hello there")).unwrap();
    // The fixture's ids for the sentence start, the user and assistant markers, and `<think>`.
    let (bos, user, assistant, think) = (TokenId(0), TokenId(738), TokenId(739), TokenId(740));
    assert_eq!(prompt[0], bos);
    assert_eq!(prompt.iter().filter(|&&t| t == bos).count(), 1);
    assert!(prompt.contains(&user));
    assert_eq!(prompt[prompt.len() - 2..], [assistant, think]);
}

#[test]
fn a_conversation_the_template_refuses_is_refused_with_its_reason() {
    let refused = prompter(1000).prompt(&user("look: <｜deepseek_image｜>"));
    assert!(
        matches!(&refused, Err(PromptError::Template(e)) if e.to_string().contains("image")),
        "{refused:?}"
    );
}

#[test]
fn a_prompt_must_leave_room_for_an_answer() {
    let fits = prompter(1000).prompt(&user("Hello there")).unwrap();
    let length = u32::try_from(fits.len()).unwrap();
    assert_eq!(
        prompter(length + 1).prompt(&user("Hello there")).unwrap(),
        fits
    );
    assert!(matches!(
        prompter(length).prompt(&user("Hello there")),
        Err(PromptError::TooLong { tokens, context })
            if tokens == TokenCount(length) && context == TokenCount(length)
    ));
}
