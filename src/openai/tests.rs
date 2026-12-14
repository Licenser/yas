use super::{
    AssistantMessage, ChatCompletion, ChatCompletionChunk, ChatCompletionRequest, Choice,
    ChoiceIndex, ChunkChoice, CompletionId, Content, ContentPart, Delta, ErrorBody, ErrorKind,
    ErrorResponse, FinishReason, Message, Model, ModelId, ModelList, Role, Seed, Stop,
    StreamOptions, Temperature, Thinking, TopP, UnixSeconds, Usage,
};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};

fn written(value: &impl Serialize) -> Value {
    serde_json::to_value(value).unwrap()
}

/// Token counts of one completion; two of them add up without overflowing `u32`.
fn token_count() -> impl Strategy<Value = TokenCount> {
    (0..=u32::MAX / 2).prop_map(TokenCount)
}

/// OpenAI's usage object for a prompt, the tokens kept of it and a completion, the total summed
/// independently of `Usage`.
fn usage_json(prompt: TokenCount, kept: TokenCount, completion: TokenCount) -> Value {
    json!({
        "prompt_tokens": prompt.0,
        "completion_tokens": completion.0,
        "total_tokens": u64::from(prompt.0) + u64::from(completion.0),
        "prompt_tokens_details": {"cached_tokens": kept.0}
    })
}

/// `chat_template_kwargs` as a client may write it, with whether it asks for thinking.
fn template_kwargs() -> impl Strategy<Value = (Option<Value>, Thinking)> {
    prop_oneof![
        Just((None, Thinking::Off)),
        Just((Some(json!(null)), Thinking::Off)),
        Just((Some(json!({})), Thinking::Off)),
        Just((Some(json!({"enable_thinking": null})), Thinking::Off)),
        Just((Some(json!({"enable_thinking": false})), Thinking::Off)),
        Just((Some(json!({"enable_thinking": true})), Thinking::On)),
        Just((
            Some(json!({"enable_thinking": true, "reasoning_effort": "high"})),
            Thinking::On
        )),
    ]
}

/// Message content as OpenAI writes it, with the value it must read as.
fn content() -> impl Strategy<Value = (Value, Content)> {
    prop_oneof![
        any::<String>().prop_map(|text| (json!(text), Content::Text(text))),
        vec(any::<String>(), 0..4).prop_map(|texts| (
            texts
                .iter()
                .map(|text| json!({"type": "text", "text": text}))
                .collect(),
            Content::Parts(
                texts
                    .into_iter()
                    .map(|text| ContentPart::Text { text })
                    .collect()
            ),
        )),
    ]
}

/// A message as OpenAI writes it, with the value it must read as.
fn message() -> impl Strategy<Value = (Value, Message)> {
    prop_oneof![
        (prop_oneof![Just("system"), Just("developer")], content()).prop_map(
            |(role, (json, content))| (
                json!({"role": role, "content": json}),
                Message::System { content }
            )
        ),
        content().prop_map(|(json, content)| (
            json!({"role": "user", "content": json}),
            Message::User { content }
        )),
        option::of(content()).prop_map(|content| match content {
            Some((json, content)) => (
                json!({"role": "assistant", "content": json}),
                Message::Assistant {
                    content: Some(content)
                }
            ),
            None => (
                json!({"role": "assistant", "content": null}),
                Message::Assistant { content: None }
            ),
        }),
    ]
}

fn stop() -> impl Strategy<Value = Stop> {
    prop_oneof![
        any::<String>().prop_map(Stop::One),
        vec(any::<String>(), 0..4).prop_map(Stop::Many),
    ]
}

fn finish_reason() -> impl Strategy<Value = (FinishReason, &'static str)> {
    prop_oneof![
        Just((FinishReason::Stop, "stop")),
        Just((FinishReason::Length, "length")),
    ]
}

/// A sampling field with a value outside its range.
fn out_of_range() -> impl Strategy<Value = (&'static str, f32)> {
    prop_oneof![
        (-1e30_f32..0.0).prop_map(|value| ("temperature", value)),
        (2.0_f32..1e30)
            .prop_filter("above 2", |value| *value > 2.0)
            .prop_map(|value| ("temperature", value)),
        (-1e30_f32..0.0).prop_map(|value| ("top_p", value)),
        (1.0_f32..1e30)
            .prop_filter("above 1", |value| *value > 1.0)
            .prop_map(|value| ("top_p", value)),
    ]
}

proptest! {
    /// Messages are written in the form they were read in, `developer` under its older name.
    #[test]
    fn messages_are_written_as_read((json, message) in message()) {
        let mut expected = json;
        if expected["role"] == "developer" {
            expected["role"] = json!("system");
        }
        prop_assert_eq!(written(&message), expected);
    }

    #[test]
    fn requests_read_as_written(
        messages in vec(message(), 0..6),
        stream in option::of(any::<bool>()),
        include_usage in option::of(any::<bool>()),
        max_tokens in option::of((
            token_count(),
            prop_oneof![Just("max_tokens"), Just("max_completion_tokens")],
        )),
        temperature in option::of(0.0_f32..=2.0),
        top_p in option::of(0.0_f32..=1.0),
        stop in option::of(stop()),
        seed in option::of(any::<i64>()),
        (kwargs, thinking) in template_kwargs(),
    ) {
        let mut body = Map::new();
        body.insert("model".into(), json!("any-model"));
        body.insert("messages".into(), messages.iter().map(|(json, _)| json.clone()).collect());
        if let Some(stream) = stream {
            body.insert("stream".into(), json!(stream));
        }
        if let Some(include_usage) = include_usage {
            body.insert("stream_options".into(), json!({"include_usage": include_usage}));
        }
        if let Some((count, field)) = max_tokens {
            body.insert(field.into(), json!(count.0));
        }
        if let Some(temperature) = temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(stop) = &stop {
            let stop = match stop {
                Stop::One(text) => json!(text),
                Stop::Many(texts) => json!(texts),
            };
            body.insert("stop".into(), stop);
        }
        if let Some(seed) = seed {
            body.insert("seed".into(), json!(seed));
        }
        if let Some(kwargs) = kwargs {
            body.insert("chat_template_kwargs".into(), kwargs);
        }

        let request: ChatCompletionRequest = serde_json::from_value(Value::Object(body)).unwrap();
        prop_assert_eq!(request.thinking(), thinking);
        prop_assert_eq!(
            request.messages,
            messages.into_iter().map(|(_, message)| message).collect::<Vec<_>>()
        );
        prop_assert_eq!(request.stream, stream.unwrap_or(false));
        prop_assert_eq!(
            request.stream_options,
            include_usage.map(|include_usage| StreamOptions { include_usage })
        );
        prop_assert_eq!(request.max_completion_tokens, max_tokens.map(|(count, _)| count));
        prop_assert_eq!(request.temperature, temperature.map(Temperature));
        prop_assert_eq!(request.top_p, top_p.map(TopP));
        prop_assert_eq!(request.stop, stop);
        prop_assert_eq!(request.seed, seed.map(Seed));
    }

    #[test]
    fn sampling_values_out_of_range_are_refused_by_name((field, value) in out_of_range()) {
        let mut body = Map::new();
        body.insert("messages".into(), json!([]));
        body.insert(field.into(), json!(value));
        let err = serde_json::from_value::<ChatCompletionRequest>(Value::Object(body)).unwrap_err();
        prop_assert!(err.to_string().contains(field), "{}", err);
    }

    #[test]
    fn temperature_is_a_value_from_0_to_2(value in proptest::num::f32::ANY) {
        match Temperature::try_from(value) {
            Ok(temperature) => prop_assert!(temperature.get() >= 0.0 && temperature.get() <= 2.0),
            Err(_) => prop_assert!(value.is_nan() || value < 0.0 || value > 2.0),
        }
    }

    #[test]
    fn top_p_is_a_value_from_0_to_1(value in proptest::num::f32::ANY) {
        match TopP::try_from(value) {
            Ok(top_p) => prop_assert!(top_p.get() >= 0.0 && top_p.get() <= 1.0),
            Err(_) => prop_assert!(value.is_nan() || value < 0.0 || value > 1.0),
        }
    }

    #[test]
    fn completions_are_written_the_way_openai_writes_them(
        id in any::<String>(),
        created in any::<u64>(),
        model in any::<String>(),
        content in any::<String>(),
        reasoning in option::of(any::<String>()),
        (finish_reason, finish_name) in finish_reason(),
        prompt in token_count(),
        kept in token_count(),
        completion in token_count(),
    ) {
        let written = written(&ChatCompletion {
            id: CompletionId(id.clone()),
            created: UnixSeconds(created),
            model: ModelId(model.clone()),
            choices: vec![Choice {
                index: ChoiceIndex(0),
                message: AssistantMessage {
                    content: content.clone(),
                    reasoning_content: reasoning.clone(),
                },
                finish_reason,
            }],
            usage: Usage::new(prompt, kept, completion),
        });
        let mut message = json!({"role": "assistant", "content": content});
        if let Some(reasoning) = reasoning {
            message["reasoning_content"] = json!(reasoning);
        }
        prop_assert_eq!(written, json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_name
            }],
            "usage": usage_json(prompt, kept, completion)
        }));
    }

    #[test]
    fn chunks_are_written_the_way_openai_writes_them(
        id in any::<String>(),
        created in any::<u64>(),
        model in any::<String>(),
        first in any::<bool>(),
        content in option::of(any::<String>()),
        reasoning in option::of(any::<String>()),
        finish in option::of(finish_reason()),
        usage in option::of((token_count(), token_count(), token_count())),
    ) {
        let chunk = ChatCompletionChunk {
            id: CompletionId(id.clone()),
            created: UnixSeconds(created),
            model: ModelId(model.clone()),
            choices: vec![ChunkChoice {
                index: ChoiceIndex(0),
                delta: Delta {
                    role: first.then_some(Role::Assistant),
                    content: content.clone(),
                    reasoning_content: reasoning.clone(),
                },
                finish_reason: finish.map(|(reason, _)| reason),
            }],
            usage: usage.map(|(prompt, kept, completion)| Usage::new(prompt, kept, completion)),
        };

        let mut delta = Map::new();
        if first {
            delta.insert("role".into(), json!("assistant"));
        }
        if let Some(content) = content {
            delta.insert("content".into(), json!(content));
        }
        if let Some(reasoning) = reasoning {
            delta.insert("reasoning_content".into(), json!(reasoning));
        }
        let mut expected = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish.map(|(_, name)| name)
            }]
        });
        if let Some((prompt, kept, completion)) = usage {
            expected["usage"] = usage_json(prompt, kept, completion);
        }
        prop_assert_eq!(written(&chunk), expected);
    }

    #[test]
    fn model_lists_are_written_the_way_openai_writes_them(
        models in vec((any::<String>(), any::<u64>(), any::<String>()), 0..4),
    ) {
        let list = ModelList {
            data: models
                .iter()
                .map(|(id, created, owned_by)| Model {
                    id: ModelId(id.clone()),
                    created: UnixSeconds(*created),
                    owned_by: owned_by.clone(),
                })
                .collect(),
        };
        let data: Vec<Value> = models
            .iter()
            .map(|(id, created, owned_by)| {
                json!({"id": id, "object": "model", "created": created, "owned_by": owned_by})
            })
            .collect();
        prop_assert_eq!(written(&list), json!({"object": "list", "data": data}));
    }

    #[test]
    fn errors_are_written_the_way_openai_writes_them(
        message in any::<String>(),
        (kind, kind_name) in prop_oneof![
            Just((ErrorKind::InvalidRequestError, "invalid_request_error")),
            Just((ErrorKind::ServerError, "server_error")),
        ],
        param in option::of(prop_oneof![Just("temperature"), Just("messages")]),
        code in option::of(Just("invalid_api_key")),
    ) {
        let error = ErrorResponse {
            error: ErrorBody { message: message.clone(), kind, param, code },
        };
        prop_assert_eq!(
            written(&error),
            json!({"error": {"message": message, "type": kind_name, "param": param, "code": code}})
        );
    }
}
