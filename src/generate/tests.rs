use super::{Answered, Full, Pace, answer};
use crate::chat::ChatTemplate;
use crate::engine::{Engine, Event, QueueDepth};
use crate::grammar::Grammar;
use crate::logits::Logits;
use crate::openai::{
    ChatCompletionRequest, FinishReason, FunctionCall, ModelId, Timings, TokenLogprob,
};
use crate::payoff::Phase;
use crate::prompt::Prompter;
use crate::sampler::Recommended;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::{TOKENIZER, VOCABULARY, tokenizer};
use crate::tokens::{TokenCount, TokenId};
use crate::tools::fixture::CALLS;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

/// Each message's text and calls in turn, after the sentence start, and the mark that opens the
/// answer's reasoning when it is asked to think.
const TEMPLATE: [&str; 3] = [
    "{{ bos_token }}{% for m in messages %}{{ m.content or '' }}",
    CALLS,
    "{% endfor %}{% if add_generation_prompt and enable_thinking %}<think>{% endif %}",
];

/// The fixture's tokenizer, shared by every prompter.
static SHARED: LazyLock<Arc<Tokenizer>> = LazyLock::new(|| Arc::new(tokenizer()));

/// The fixture's end of sentence.
const EOS: u32 = 1;

/// What the engine sent for one job, its timings apart as they differ from run to run, what the
/// model was fed and in which phase, call by call, and what the answer came to.
struct Run {
    events: Vec<Event>,
    timings: Option<Timings>,
    fed: Vec<Vec<TokenId>>,
    phases: Vec<Phase>,
    answered: Answered,
}

impl Run {
    fn text(&self) -> String {
        let texts = self.events.iter().filter_map(|event| match event {
            Event::Text(text) | Event::Scored(text, _) => Some(text.as_str()),
            Event::Reasoning(_)
            | Event::Call(_)
            | Event::Finish { .. }
            | Event::TooLong { .. }
            | Event::Stuck(_) => None,
        });
        texts.collect()
    }

    /// The pieces of the text, each with the scores of the tokens told with it.
    fn scored(&self) -> Vec<(&str, &[TokenLogprob])> {
        let scored = self.events.iter().filter_map(|event| match event {
            Event::Scored(text, tokens) => Some((text.as_str(), tokens.as_slice())),
            Event::Reasoning(_)
            | Event::Text(_)
            | Event::Call(_)
            | Event::Finish { .. }
            | Event::TooLong { .. }
            | Event::Stuck(_) => None,
        });
        scored.collect()
    }

    /// The bytes of the tokens told with the text.
    fn told(&self) -> Vec<u8> {
        let tokens = self.scored().into_iter().flat_map(|(_, tokens)| tokens);
        let bytes = tokens.flat_map(|scored| scored.token.bytes.as_deref().unwrap());
        bytes.copied().collect()
    }

    fn reasoning(&self) -> String {
        let texts = self.events.iter().filter_map(|event| match event {
            Event::Reasoning(text) => Some(text.as_str()),
            Event::Text(_)
            | Event::Scored(..)
            | Event::Call(_)
            | Event::Finish { .. }
            | Event::TooLong { .. }
            | Event::Stuck(_) => None,
        });
        texts.collect()
    }

    fn calls(&self) -> Vec<&FunctionCall> {
        let calls = self.events.iter().filter_map(|event| match event {
            Event::Call(call) => Some(call),
            Event::Reasoning(_)
            | Event::Text(_)
            | Event::Scored(..)
            | Event::Finish { .. }
            | Event::TooLong { .. }
            | Event::Stuck(_) => None,
        });
        calls.collect()
    }

    fn finish(&self) -> Option<(FinishReason, TokenCount, TokenCount)> {
        match self.events.last()? {
            Event::Finish {
                reason,
                prompt,
                completion,
                ..
            } => Some((*reason, *prompt, *completion)),
            Event::Reasoning(_)
            | Event::Text(_)
            | Event::Scored(..)
            | Event::Call(_)
            | Event::TooLong { .. }
            | Event::Stuck(_) => None,
        }
    }

    /// Takes the count of kept tokens out of the finish.
    fn take_kept(&mut self) -> Option<TokenCount> {
        match self.events.last_mut()? {
            Event::Finish { kept, .. } => Some(std::mem::take(kept)),
            Event::Reasoning(_)
            | Event::Text(_)
            | Event::Scored(..)
            | Event::Call(_)
            | Event::TooLong { .. }
            | Event::Stuck(_) => None,
        }
    }
}

/// Answers `request`, a user's `Hi` with `extra` fields, by a model that reads `context` tokens
/// and greedily answers `script`, then the end of sentence; `listening` says whether the client
/// waits for the answer.
fn run(extra: &Value, script: &[u32], context: u32, listening: bool) -> Run {
    run_after(0, extra, script, context, listening)
}

/// Answers as `run` does, by a model that has read the prompt's first `read` tokens.
fn run_after(read: usize, extra: &Value, script: &[u32], context: u32, listening: bool) -> Run {
    run_until(usize::MAX, read, extra, script, context, listening)
}

/// Where the GPUs of [`run_until`] are full.
const FULL: Full = Full(TokenCount(3));

/// Answers as `run_after` does, by a model on GPUs that are [`FULL`] after `calls` calls.
fn run_until(
    calls: usize,
    read: usize,
    extra: &Value,
    script: &[u32],
    context: u32,
    listening: bool,
) -> Run {
    let template = ChatTemplate::new(TEMPLATE.concat(), "<｜begin▁of▁sentence｜>", "").unwrap();
    let prompter = Prompter::new(template, Arc::clone(&SHARED), TokenCount(context));
    let (engine, jobs) = Engine::new(
        ModelId("test".into()),
        prompter,
        Recommended::default(),
        QueueDepth(1),
    );
    let mut request = json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": 0});
    request
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let request: ChatCompletionRequest = serde_json::from_value(request).unwrap();
    let mut events = engine.submit(request).unwrap().events;
    if !listening {
        events.close();
    }
    let (mut fed, mut phases) = (Vec::new(), Vec::new());
    // One logit beyond the vocabulary, so the model can give a token the tokenizer does not know.
    let vocab = VOCABULARY.tokens.len() + 1;
    let model = |tokens: &[TokenId], phase, _, _: Option<&mut Grammar>| {
        if fed.len() == calls {
            return Err(FULL);
        }
        let mut logits = vec![0.0; vocab];
        logits[script.get(fed.len()).map_or(EOS, |&t| t) as usize] = 1.0;
        fed.push(tokens.to_vec());
        phases.push(phase);
        Ok(Logits::All(logits))
    };
    let answered = answer(
        jobs.recv().unwrap(),
        count(read),
        &TOKENIZER,
        TokenCount(context),
        model,
    );
    let (mut sent, mut told) = (Vec::new(), None);
    while let Ok(mut event) = events.try_recv() {
        if let Event::Finish { timings, .. } = &mut event {
            told = Some(std::mem::take(timings));
        }
        sent.push(event);
    }
    Run {
        events: sent,
        timings: told,
        fed,
        phases,
        answered,
    }
}

/// The fixture's tokens for `text`.
fn ids(text: &str) -> Vec<u32> {
    TOKENIZER
        .encode(text)
        .unwrap()
        .into_iter()
        .map(|t| t.0)
        .collect()
}

/// The text of `tokens` as the answer gives it, an unfinished character at the end as U+FFFD.
fn decoded(tokens: &[u32]) -> String {
    let mut decoder = TOKENIZER.decoder();
    let mut text: String = (tokens.iter())
        .map(|&t| decoder.push(TokenId(t)).unwrap())
        .collect();
    text.push_str(&decoder.finish());
    text
}

/// The fixture's one token for `</think>`, which ends an answer's reasoning.
fn reasoning_end() -> u32 {
    let end = ids("</think>");
    assert_eq!(end.len(), 1);
    end[0]
}

fn prompt() -> Vec<TokenId> {
    TOKENIZER.encode("<｜begin▁of▁sentence｜>Hi").unwrap()
}

/// The prompt of an answer that is asked to think, which opens its reasoning.
fn thinking_prompt() -> Vec<TokenId> {
    [prompt(), TOKENIZER.encode("<think>").unwrap()].concat()
}

fn count(n: usize) -> TokenCount {
    TokenCount(u32::try_from(n).unwrap())
}

#[test]
fn the_prompt_is_read_once_then_each_answered_token() {
    let script = ids("Hello world");
    let run = run(&json!({"max_tokens": script.len()}), &script, 100, true);
    assert_eq!(run.text(), "Hello world");
    let mut expected = vec![prompt()];
    let answered = script.iter().map(|&t| vec![TokenId(t)]);
    expected.extend(answered.take(script.len() - 1));
    assert_eq!(run.fed, expected);
    let finish = (
        FinishReason::Length,
        count(prompt().len()),
        count(script.len()),
    );
    assert_eq!(run.finish(), Some(finish));
}

#[test]
fn the_end_of_sentence_ends_the_answer() {
    let mut script = ids("Hello");
    script.extend([EOS, 5, 6]);
    let run = run(&json!({}), &script, 100, true);
    assert_eq!(run.text(), "Hello");
    assert_eq!(run.fed.len(), script.len() - 2);
    let finish = (
        FinishReason::Stop,
        count(prompt().len()),
        count(script.len() - 2),
    );
    assert_eq!(run.finish(), Some(finish));
}

#[test]
fn a_stop_sequence_ends_the_answer_before_it() {
    let script = ids("Hello world, and more");
    for stop in [json!("o w"), json!(["zz", "o w"])] {
        let run = run(&json!({ "stop": stop }), &script, 100, true);
        assert_eq!(run.text(), "Hell", "{stop}");
        let (reason, _, completion) = run.finish().unwrap();
        assert_eq!(reason, FinishReason::Stop);
        assert_eq!(run.fed.len(), completion.0 as usize);
        assert!(completion.0 < u32::try_from(script.len()).unwrap());
    }
}

#[test]
fn stop_sequences_end_the_answer_and_pass_over_its_reasoning() {
    let mut script = ids("Hello world");
    script.push(reasoning_end());
    script.extend(ids("Hello world, and more"));
    let thinking = json!({"stop": "o w", "chat_template_kwargs": {"enable_thinking": true}});
    let run = run(&thinking, &script, 100, true);
    assert_eq!(run.reasoning(), "Hello world");
    assert_eq!(run.text(), "Hell");
    assert_eq!(run.finish().unwrap().0, FinishReason::Stop);
}

/// A call of `ls` as DeepSeek-V4.1 writes it, the syntax of the fixture's vocabulary.
const CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ls\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">/tmp</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n</｜DSML｜ calls>";

/// Fields that offer the tool `ls`, and `extra`.
fn offering(extra: &Value) -> Value {
    let mut fields = json!({"tools": [{"type": "function", "function": {"name": "ls"}}]});
    let extra = extra.as_object().unwrap().clone();
    fields.as_object_mut().unwrap().extend(extra);
    fields
}

#[test]
fn a_call_of_an_offered_tool_leaves_the_text_and_ends_the_answer_for_it() {
    let script = ids(&format!("I look.\n\n{CALL}"));
    let offered = run(&offering(&json!({})), &script, 1000, true);
    assert_eq!(offered.text(), "I look.");
    let calls = offered.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ls");
    assert_eq!(json!(calls[0].arguments), json!({"path": "/tmp"}));
    assert_eq!(offered.finish().unwrap().0, FinishReason::ToolCalls);

    for extra in [json!({}), offering(&json!({"tool_choice": "none"}))] {
        let unoffered = run(&extra, &script, 1000, true);
        assert_eq!(unoffered.text(), format!("I look.\n\n{CALL}"));
        assert_eq!(unoffered.calls().len(), 0);
        assert_eq!(unoffered.finish().unwrap().0, FinishReason::Stop);
    }
}

/// Fields that demand an object whose `colour` is red or blue, and those of `extra`.
fn demanding(extra: &Value) -> Value {
    let schema = json!({
        "type": "object",
        "properties": {"colour": {"enum": ["red", "blue"]}},
        "required": ["colour"],
        "additionalProperties": false,
    });
    let format = json!({"type": "json_schema", "json_schema": {"name": "paint", "schema": schema}});
    let mut fields = extra.clone();
    fields["response_format"] = format;
    fields
}

/// Whether `run` answered what [`demanding`] demands, and ended with it.
fn painted(run: &Run) -> bool {
    let (reason, _, completion) = run.finish().unwrap();
    let answer: Value = serde_json::from_str(&run.text()).unwrap();
    // The last token closes the object, so the model is not asked for one after it.
    reason == FinishReason::Stop
        && run.fed.len() == completion.0 as usize
        && [json!({"colour": "red"}), json!({"colour": "blue"})].contains(&answer)
}

/// Whatever the model would say, its answer is a value of the schema the request demands. Its reasoning is free,
/// whether the prompt or the answer opens it, and leads to the answer even where the model would end in it.
#[test]
fn an_answer_has_the_form_its_request_demands() {
    let said = ids("Sure, here it is");
    assert!(painted(&run(&demanding(&json!({})), &said, 100, true)));
    let thinking = demanding(&json!({"chat_template_kwargs": {"enable_thinking": true}}));
    for end in [reasoning_end(), EOS] {
        let script = [ids("Hello world"), vec![end], said.clone()].concat();
        let thought = run(&thinking, &script, 100, true);
        assert_eq!(thought.reasoning(), "Hello world");
        assert!(painted(&thought), "{}", thought.text());
        let script = [ids("<think>"), script].concat();
        let thought = run(&demanding(&json!({})), &script, 100, true);
        assert_eq!(thought.reasoning(), "Hello world");
        assert!(painted(&thought), "{}", thought.text());
    }
}

#[test]
fn an_answer_in_a_demanded_form_is_cut_at_its_limit() {
    let cut = run(&demanding(&json!({"max_tokens": 3})), &[], 100, true);
    let (reason, _, completion) = cut.finish().unwrap();
    assert_eq!((reason, completion), (FinishReason::Length, TokenCount(3)));
    assert!(cut.text().starts_with('{') && !cut.text().ends_with('}'));
}

/// A model that is offered tools may call them in place of the answer demanded, and say nothing else.
#[test]
fn a_tool_may_be_called_in_place_of_the_form_demanded() {
    let fields = demanding(&offering(&json!({})));
    let called = run(&fields, &ids(CALL), 1000, true);
    assert_eq!(called.calls().len(), 1);
    assert_eq!(called.text(), "");
    assert_eq!(called.finish().unwrap().0, FinishReason::ToolCalls);
    assert!(painted(&run(&fields, &ids("{"), 1000, true)));
}

/// The tools `ls` and `rm`, whose only argument is the path `/a` or `/b`, `strict` or not, and `extra`.
fn offering_paths(strict: bool, extra: &Value) -> Value {
    let tool = |name| {
        let parameters = json!({
            "type": "object",
            "properties": {"path": {"enum": ["/a", "/b"]}},
            "required": ["path"],
            "additionalProperties": false,
        });
        let function = json!({"name": name, "parameters": parameters, "strict": strict});
        json!({"type": "function", "function": function})
    };
    let mut fields = extra.clone();
    fields["tools"] = json!([tool("ls"), tool("rm")]);
    fields
}

/// Whether `call` is one of a tool of [`offering_paths`] with the argument it takes.
fn is_of_paths(call: &FunctionCall) -> bool {
    let arguments = [json!({"path": "/a"}), json!({"path": "/b"})];
    ["ls", "rm"].contains(&call.name.as_str()) && arguments.contains(&json!(call.arguments))
}

/// Whatever the model would say, it calls a tool where the request demands a call, the one that the request names
/// where it names one.
#[test]
fn a_demanded_call_is_made() {
    let named = |name| json!({"type": "function", "function": {"name": name}});
    for (choice, called) in [
        (json!("required"), ["ls", "rm"].as_slice()),
        (named("ls"), &["ls"]),
        (named("rm"), &["rm"]),
    ] {
        let forced = json!({"tool_choice": choice});
        let thinking =
            json!({"tool_choice": choice, "chat_template_kwargs": {"enable_thinking": true}});
        for (extra, script) in [
            (&forced, ids("I would rather not.")),
            (
                &thinking,
                [ids("Hello world"), vec![reasoning_end()], ids("No.")].concat(),
            ),
        ] {
            let run = run(&offering_paths(true, extra), &script, 1000, true);
            let calls = run.calls();
            assert_eq!(run.text(), "");
            assert_eq!(calls.len(), 1, "{choice}");
            assert!(is_of_paths(calls[0]) && called.contains(&calls[0].name.as_str()));
            assert_eq!(run.finish().unwrap().0, FinishReason::ToolCalls);
        }
    }
}

/// A strict tool's calls follow its schema whatever the model would write in them, and the text around them is
/// free. The same tool takes any arguments where it is not strict.
#[test]
fn a_strict_tool_is_called_by_its_schema() {
    let (other, _) = CALL.split_once("</｜DSML｜ parameter>").unwrap();
    let script = ids(&format!("I look.\n\n{other}"));
    let strict = run(&offering_paths(true, &json!({})), &script, 1000, true);
    assert_eq!(strict.text(), "I look.");
    assert_eq!(strict.calls().len(), 1);
    assert!(is_of_paths(strict.calls()[0]));
    assert_eq!(strict.finish().unwrap().0, FinishReason::ToolCalls);
    let free = run(&offering_paths(false, &json!({})), &ids(CALL), 1000, true);
    assert_eq!(json!(free.calls()[0].arguments), json!({"path": "/tmp"}));
    let script = ids("Hello world");
    let text = run(&offering_paths(true, &json!({})), &script, 1000, true);
    assert_eq!(text.text(), "Hello world");
    assert_eq!(text.finish().unwrap().0, FinishReason::Stop);
}

/// A request that demands plain text is answered as one that demands nothing.
#[test]
fn plain_text_is_no_demand() {
    let script = ids("Hello world");
    let asked = json!({"response_format": {"type": "text"}});
    let run = run(&asked, &script, 100, true);
    assert_eq!(run.text(), "Hello world");
}

/// A call in the model's reasoning is a thought about one.
#[test]
fn a_call_in_the_reasoning_is_reasoning() {
    let script = [ids(CALL), vec![reasoning_end()], ids("Done")].concat();
    let thinking = json!({"chat_template_kwargs": {"enable_thinking": true}});
    let run = run(&offering(&thinking), &script, 1000, true);
    assert_eq!(run.reasoning(), CALL);
    assert_eq!(run.text(), "Done");
    assert_eq!(run.finish().unwrap().0, FinishReason::Stop);
}

/// A stop sequence ends the text, and a call's arguments may hold it.
#[test]
fn stop_sequences_pass_over_calls() {
    let script = ids(&format!("{CALL}\nso /tmp it is"));
    let run = run(&offering(&json!({"stop": "/tmp"})), &script, 1000, true);
    assert_eq!(run.calls().len(), 1);
    assert_eq!(run.text(), "\nso ");
    assert_eq!(run.finish().unwrap().0, FinishReason::ToolCalls);
}

#[test]
fn a_call_cut_by_the_token_limit_is_text() {
    let script = ids(CALL);
    let limit = script.len() / 2;
    let run = run(
        &offering(&json!({"max_tokens": limit})),
        &script,
        1000,
        true,
    );
    assert_eq!(run.text(), decoded(&script[..limit]));
    assert_eq!(run.finish().unwrap().0, FinishReason::Length);
}

#[test]
fn a_client_that_has_gone_gets_no_more_of_a_call() {
    let run = run(&offering(&json!({})), &ids(CALL), 1000, false);
    assert_eq!(run.fed, [prompt()]);
}

#[test]
fn without_settings_tokens_are_drawn_from_the_whole_distribution() {
    // At temperature 1 and top-p 1 the scripted token weighs e against the others' one each.
    let text = "Hello world, and so on";
    let script = ids(text);
    let settings = json!({"temperature": null, "seed": 7, "max_tokens": script.len()});
    assert_ne!(run(&settings, &script, 100, true).text(), text);
}

/// What a request asks of the sampler decides the tokens fed after the prompt, where the model's
/// likeliest is token 3 each time and its others are equal.
#[test]
fn a_requests_settings_reach_the_sampler() {
    for (asked, picks) in [
        (json!({}), [3, 3]),
        (json!({"temperature": 1, "top_k": 1}), [3, 3]),
        (json!({"temperature": 1, "min_p": 0.9}), [3, 3]),
        (json!({"presence_penalty": 2}), [3, 0]),
        (json!({"frequency_penalty": 2}), [3, 0]),
        (json!({"logit_bias": {"5": 2}}), [5, 5]),
        (
            json!({"repetition_penalty": 4, "logit_bias": {"5": 0.5}}),
            [3, 5],
        ),
    ] {
        let mut extra = json!({"max_tokens": 3, "seed": 1});
        let asked = asked.as_object().unwrap().clone();
        extra.as_object_mut().unwrap().extend(asked);
        let run = run(&extra, &[3; 3], 100, true);
        assert_eq!(
            run.fed[1..],
            picks.map(|token| vec![TokenId(token)]),
            "{extra}"
        );
    }
}

/// The scores are of the model's own logits: a bias that decides every pick leaves the token the
/// model holds likeliest, whose logit is 1 against the others' 0, the first in its place.
#[test]
fn scores_are_the_models_whatever_the_request_weighs() {
    let asked = json!({
        "logprobs": true, "top_logprobs": 2, "logit_bias": {"67": 100}, "max_tokens": 2
    });
    let run = run(&asked, &ids("bb"), 100, true);
    assert_eq!(run.text(), "aa");
    let others = f64::from(u32::try_from(VOCABULARY.tokens.len()).unwrap());
    let total = (1.0_f64.exp() + others).ln();
    let close = |logprob: f32, want: f64| (f64::from(logprob) - want).abs() < 1e-5;
    let tokens: Vec<&TokenLogprob> = run.scored().into_iter().flat_map(|(_, t)| t).collect();
    assert_eq!(tokens.len(), 2);
    for scored in tokens {
        assert_eq!(scored.token.token, "a");
        assert!(close(scored.token.logprob, -total), "{scored:?}");
        assert_eq!(scored.top_logprobs.len(), 2);
        assert_eq!(scored.top_logprobs[0].token, "b");
        assert!(
            close(scored.top_logprobs[0].logprob, 1.0 - total),
            "{scored:?}"
        );
    }
}

/// An effort has the model think, and its answer's reasoning is told apart from the text.
#[test]
fn an_effort_asks_for_reasoning() {
    let script = [ids("Hello"), vec![reasoning_end()], ids("world")].concat();
    for (effort, reasoning, text) in [
        ("high", "Hello", "world"),
        ("none", "", "Hello</think>world"),
    ] {
        let run = run(&json!({"reasoning_effort": effort}), &script, 100, true);
        assert_eq!(run.reasoning(), reasoning, "{effort}");
        assert_eq!(run.text(), text, "{effort}");
    }
}

/// A character the limit cuts is told as U+FFFD, and the answer's text begins after it.
#[test]
fn a_limit_within_a_character_leaves_the_reasoning_valid_text() {
    let character = ids("龦");
    let script = [ids("Hello"), character.clone(), ids("world")].concat();
    let most = ids("Hello").len() + character.len() - 1;
    let asked = json!({"reasoning_effort": "high", "reasoning_budget_tokens": most});
    let run = run(&asked, &script, 100, true);
    assert_eq!(run.reasoning(), "Hello\u{FFFD}");
    assert_eq!(run.text(), "world");
}

/// The penalties weigh the `</think>` of a limit as one the model picked: where it would pick that
/// again, another token is likelier.
#[test]
fn the_end_a_limit_puts_in_is_penalized() {
    let end = reasoning_end();
    let asked = json!({
        "reasoning_effort": "high",
        "reasoning_budget_tokens": 1,
        "presence_penalty": 2,
        "max_tokens": 4,
    });
    let run = run(&asked, &[3, 3, end, 3], 100, true);
    assert_eq!(run.fed[1..], [3, end, 0].map(|token| vec![TokenId(token)]));
}

/// The tokens told are those of the text: none of the reasoning's, nor the one that ends it.
#[test]
fn reasoning_is_not_scored() {
    let script = [ids("Hello"), vec![reasoning_end()], ids("world")].concat();
    let asked = json!({"logprobs": true, "chat_template_kwargs": {"enable_thinking": true}});
    let run = run(&asked, &script, 100, true);
    assert_eq!(run.reasoning(), "Hello");
    assert_eq!(run.text(), "world");
    assert_eq!(run.told(), b"world");
}

/// A token is told when any of its text is the answer's: `.\n` begins the white space in front of
/// the call, and token 355, `> `, ends the call and begins the text after it.
#[test]
fn the_tokens_of_a_call_are_not_told() {
    let before = format!("I look.\n\n{}", CALL.strip_suffix('>').unwrap());
    let script = [ids(&before), vec![355], ids("done")].concat();
    let run = run(&offering(&json!({"logprobs": true})), &script, 1000, true);
    assert_eq!(run.calls().len(), 1);
    assert_eq!(run.text(), "I look. done");
    assert_eq!(String::from_utf8(run.told()).unwrap(), "I look.\n> done");
}

#[test]
fn the_answer_ends_where_the_context_does() {
    let script = ids("Hello world, and so on and on and on");
    let context = prompt().len() + 4;
    let run = run(&json!({"max_tokens": 50}), &script, count(context).0, true);
    let finish = (FinishReason::Length, count(prompt().len()), TokenCount(4));
    assert_eq!(run.finish(), Some(finish));
}

#[test]
fn text_held_back_at_the_end_is_let_through() {
    // `lo!` may begin where the answer ends, and `龦` is cut short of its last token.
    let mut script = ids("Hello");
    let character = ids("龦");
    script.extend(&character[..character.len() - 1]);
    let limited = run(
        &json!({"stop": "lo!", "max_tokens": script.len()}),
        &script,
        100,
        true,
    );
    assert_eq!(limited.text(), "Hello\u{FFFD}");
    let ended = run(
        &json!({"stop": "lo!"}),
        &[ids("Hello"), vec![EOS]].concat(),
        100,
        true,
    );
    assert_eq!(ended.text(), "Hello");
}

#[test]
fn a_client_that_has_gone_gets_no_more_tokens() {
    let script = ids("Hello world");
    let run = run(&json!({}), &script, 100, false);
    assert_eq!(run.fed, [prompt()]);
}

#[test]
fn a_token_the_tokenizer_does_not_know_ends_the_job_unfinished() {
    let outside = u32::try_from(VOCABULARY.tokens.len()).unwrap();
    let run = run(&json!({}), &[ids("He"), vec![outside]].concat(), 100, true);
    assert_eq!(run.text(), "He");
    assert_eq!(run.finish(), None);
}

#[test]
fn a_prompt_that_full_gpus_cannot_read_is_too_long() {
    let run = run_until(0, 0, &json!({}), &ids("Hello"), 100, true);
    let too_long = Event::TooLong {
        prompt: count(prompt().len()),
        context: FULL.0,
    };
    assert_eq!(run.events, [too_long]);
    assert_eq!(run.answered.finish, None);
}

/// Wherever the GPUs are full within an answer, it ends there with all its text, as at the end of the context.
#[test]
fn an_answer_ends_where_the_gpus_are_full() {
    let script = ids("Hello world, how are you?");
    for calls in 1..script.len() {
        let run = run_until(calls, 0, &json!({}), &script, 100, true);
        assert_eq!(run.text(), decoded(&script[..calls]));
        let finish = (FinishReason::Length, count(prompt().len()), count(calls));
        assert_eq!(run.finish(), Some(finish));
    }
}

/// Where the prompt opens no reasoning the answer may: from its first token on.
#[test]
fn an_answer_may_open_its_reasoning_itself() {
    let begin = ids("<think>");
    assert_eq!(begin.len(), 1);
    let thought = [ids("Hello"), vec![reasoning_end()], ids("world")].concat();
    let budget = json!({"reasoning_budget_tokens": 1});
    let opened = [&begin[..], &thought].concat();
    let run_of = |extra: &Value, script: &[u32]| {
        let run = run(extra, script, 100, true);
        (run.reasoning(), run.text())
    };
    let parts = |reasoning: &str, text: &str| (reasoning.to_owned(), text.to_owned());
    assert_eq!(run_of(&json!({}), &opened), parts("Hello", "world"));
    let (first, _) = run_of(&budget, &opened);
    assert_eq!(first, decoded(&ids("Hello")[..1]));
    let later = [ids("a"), opened].concat();
    let text = parts("", "a<think>Hello</think>world");
    assert_eq!(run_of(&json!({}), &later), text);
}

proptest! {
    /// Without stop sequences the answer is the text of every token before the end of sentence,
    /// cut at the token limit; each sampled token is counted and took one call of the model.
    #[test]
    fn the_answer_is_the_text_of_its_tokens(
        script in vec(prop_oneof![9 => 2..738_u32, 1 => Just(EOS)], 1..24),
        limit in 0..30_usize,
    ) {
        let run = run(&json!({"max_tokens": limit}), &script, 1000, true);
        let eos = script.iter().position(|&t| t == EOS).unwrap_or(script.len());
        let sampled = (eos + 1).min(limit);
        let ended = sampled == eos + 1;
        let words: Vec<TokenId> = script[..sampled.min(eos)].iter().copied().map(TokenId).collect();
        let mut decoder = TOKENIZER.decoder();
        let mut text: String = words.iter().map(|&t| decoder.push(t).unwrap()).collect();
        text.push_str(&decoder.finish());
        prop_assert_eq!(run.text(), text);
        let reason = if ended { FinishReason::Stop } else { FinishReason::Length };
        prop_assert_eq!(run.finish(), Some((reason, count(prompt().len()), count(sampled))));
        prop_assert_eq!(run.fed.len(), sampled);
    }

    /// With thinking on, the tokens before `</think>` are the answer's reasoning and those after
    /// it its text, whatever token ends it, and the model is told so as it reads them; with
    /// thinking off `</think>` is text like any other.
    #[test]
    fn a_thinking_answer_gives_its_reasoning_apart_from_its_text(
        thought in vec(2..738_u32, 0..8),
        said in vec(2..738_u32, 0..8),
        limit in 0..20_usize,
    ) {
        let end = reasoning_end();
        let script = [thought, vec![end], said, vec![EOS]].concat();
        let asked = json!({"max_tokens": limit, "chat_template_kwargs": {"enable_thinking": true}});
        let thinking = run(&asked, &script, 1000, true);
        let sampled = &script[..limit.min(script.len())];
        let words: Vec<u32> = sampled.iter().copied().take_while(|&t| t != EOS).collect();
        let (reasoning, text) = match words.iter().position(|&t| t == end) {
            Some(at) => (&words[..at], &words[at + 1..]),
            None => (&words[..], &[][..]),
        };
        prop_assert_eq!(thinking.reasoning(), decoded(reasoning));
        prop_assert_eq!(thinking.text(), decoded(text));
        for (sampled, phase) in thinking.phases.iter().enumerate() {
            let ended = script[..sampled].contains(&end);
            prop_assert_eq!(*phase, if ended { Phase::Answer } else { Phase::Thinking });
        }
        let reason = if sampled.len() == script.len() { FinishReason::Stop } else { FinishReason::Length };
        let prompted = count(thinking_prompt().len());
        prop_assert_eq!(thinking.finish(), Some((reason, prompted, count(sampled.len()))));

        let plain = run(&json!({"max_tokens": limit}), &script, 1000, true);
        prop_assert_eq!(plain.reasoning(), "");
        prop_assert_eq!(plain.text(), decoded(&words));
        prop_assert!(plain.phases.iter().all(|phase| *phase == Phase::Answer));
    }

    /// A limit puts `</think>` where the reasoning would go on past it, or the answer end in it:
    /// what is sent, fed and counted is what a model that picks it there gets. A reasoning that
    /// ends by itself within the limit is left as it is, and so is an answer without one.
    #[test]
    fn a_limit_ends_the_reasoning_where_it_is_reached(
        thought in vec(prop_oneof![9 => 2..738_u32, 1 => Just(EOS)], 0..8),
        said in vec(2..738_u32, 0..8),
        most in 1..10_usize,
        limit in 0..20_usize,
    ) {
        let end = reasoning_end();
        let script = [thought, vec![end], said, vec![EOS]].concat();
        let ends = script.iter().position(|token| [end, EOS].contains(token)).unwrap();
        let mut ending = script.clone();
        if most <= ends {
            ending[most] = end;
        }
        let thinking = json!({"enable_thinking": true});
        let mut asked = json!({"max_tokens": limit, "chat_template_kwargs": thinking});
        let natural = run(&asked, &ending, 1000, true);
        asked["reasoning_budget_tokens"] = json!(most);
        let limited = run(&asked, &script, 1000, true);
        prop_assert_eq!(limited.events, natural.events);
        prop_assert_eq!(limited.fed, natural.fed);

        let plain = run(&json!({"max_tokens": limit}), &script, 1000, true);
        let unused = json!({"max_tokens": limit, "reasoning_budget_tokens": most});
        prop_assert_eq!(run(&unused, &script, 1000, true).events, plain.events);
    }

    /// Log probabilities change nothing else about an answer, and each piece of it comes with the
    /// tokens whose text begins in it: those cut off by a stop sequence are not told.
    #[test]
    fn each_token_is_told_with_the_first_of_its_text(
        script in vec(2..738_u32, 1..24),
        stop in option::of((any::<prop::sample::Index>(), 1..4_usize)),
        limit in 1..30_usize,
    ) {
        let stop = stop.map(|(at, length)| {
            let at = at.index(script.len());
            decoded(&script[at..script.len().min(at + length)])
        });
        let mut asked = json!({"max_tokens": limit, "stop": stop});
        let plain = run(&asked, &script, 1000, true);
        asked["logprobs"] = json!(true);
        let scored = run(&asked, &script, 1000, true);
        prop_assert_eq!(scored.text(), plain.text());
        prop_assert_eq!(scored.finish(), plain.finish());
        prop_assert_eq!(&scored.fed, &plain.fed);

        // Where each token's text begins in the answer's, which a control token has no part in.
        let mut decoder = TOKENIZER.decoder();
        let (mut begins, mut length) = (Vec::new(), 0);
        for token in script.iter().copied().map(TokenId).take(limit) {
            if !TOKENIZER.is_control(token) {
                begins.push((length, TOKENIZER.bytes(token).unwrap()));
            }
            length += decoder.push(token).unwrap().len();
        }
        let (mut sent, mut told) = (0, Vec::new());
        for (text, tokens) in scored.scored() {
            sent += text.len();
            told.extend(tokens.iter().map(|scored| scored.token.bytes.as_deref().unwrap()));
            let begun = begins.iter().take_while(|(at, _)| *at < sent);
            let begun: Vec<&[u8]> = begun.map(|&(_, bytes)| bytes).collect();
            prop_assert_eq!(&told, &begun);
        }
    }

    /// The prompt tokens the model has read stay out of its first call and are counted as kept;
    /// the answer, its other counts and its limit are those of the whole prompt.
    #[test]
    fn an_answer_starts_after_the_prompt_tokens_the_model_has_read(
        read in any::<prop::sample::Index>(),
        script in vec(2..738_u32, 1..8),
        room in 1..6_usize,
        limit in 0..8_usize,
    ) {
        let text = "Hello world, and so on";
        let prompted = 1 + ids(text).len();
        let extra = json!({"messages": [{"role": "user", "content": text}], "max_tokens": limit});
        let context = count(prompted + room).0;
        let whole = run(&extra, &script, context, true);
        let read = read.index(prompted);
        let mut rest = run_after(read, &extra, &script, context, true);
        prop_assert_eq!(rest.take_kept(), Some(count(read)));
        prop_assert_eq!(rest.events, whole.events);
        let mut fed = whole.fed;
        if let Some(first) = fed.first_mut() {
            first.drain(..read);
        }
        prop_assert_eq!(rest.fed, fed);
    }
}

/// An answer cut short, its client gone or a token unknown to the tokenizer, comes to no finish,
/// and to the pace of the calls made for it.
#[test]
fn an_answer_cut_short_comes_to_no_finish() {
    let gone = run(&json!({}), &ids("Hello world"), 100, false);
    let outside = u32::try_from(VOCABULARY.tokens.len()).unwrap();
    let unknown = run(&json!({}), &[ids("He"), vec![outside]].concat(), 100, true);
    for (run, decoded) in [(gone, None), (unknown, Some(count(ids("He").len())))] {
        let Answered {
            prompt: prompted,
            pace,
            finish,
            ..
        } = run.answered;
        assert_eq!((prompted, finish), (count(prompt().len()), None));
        assert_eq!(pace.prefill.map(|span| span.tokens), Some(prompted));
        assert_eq!(pace.decode.map(|span| span.tokens), decoded);
    }
}

proptest! {
    /// What an answer comes to tells its prompt's tokens and those the model held, the first
    /// call's tokens as prefill and each later call's as decode, and the finish its client got.
    #[test]
    fn what_an_answer_comes_to_tells_its_calls_and_its_finish(
        read in any::<prop::sample::Index>(),
        script in vec(prop_oneof![9 => 2..738_u32, 1 => Just(EOS)], 1..12),
        limit in 0..14_usize,
    ) {
        let prompted = prompt().len();
        let read = read.index(prompted + 1);
        let run = run_after(read, &json!({"max_tokens": limit}), &script, 1000, true);
        let calls = run.fed.len();
        let Answered {
            prompt,
            pace,
            finish,
            ..
        } = &run.answered;
        prop_assert_eq!((*prompt, pace.kept), (count(prompted), count(read)));
        let prefill = (calls > 0).then(|| count(prompted - read));
        prop_assert_eq!(pace.prefill.as_ref().map(|span| span.tokens), prefill);
        let decode = (calls > 1).then(|| count(calls - 1));
        prop_assert_eq!(pace.decode.as_ref().map(|span| span.tokens), decode);
        let sent = run.finish().map(|(reason, _, completion)| (reason, completion));
        prop_assert_eq!((*finish, sent.is_some()), (sent, true));
        prop_assert_eq!(run.timings, Some(pace.timings()));
    }
}

/// A span's time runs from its first call's start to its last call's end.
#[test]
fn a_spans_time_runs_from_its_first_call_to_its_last() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mut pace = Pace::default();
    pace.record(count(500), at(0), at(250));
    pace.record(count(1), at(300), at(400));
    pace.record(count(1), at(500), at(750));
    let times = [pace.prefill, pace.decode].map(|span| span.unwrap().time());
    assert_eq!(times, [250, 500].map(Duration::from_millis));
}

/// What passes from one call to the next is the time to sample a token, told once there are a few.
#[test]
fn the_time_between_calls_is_that_to_sample_a_token() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mut pace = Pace::default();
    pace.record(count(500), at(0), at(250));
    pace.record(count(1), at(252), at(400));
    pace.record(count(1), at(409), at(500));
    assert_eq!(pace.sampling.typical(), None);
    pace.record(count(1), at(503), at(700));
    let typical = pace.sampling.typical().unwrap();
    assert!((typical - 3e-3).abs() < 1e-9, "{typical}");
}

/// The first call reads the prompt; the rest decode, timed from the prompt's end to the last one's,
/// so the work between calls counts too.
#[test]
fn the_prompts_call_is_prefill_and_the_rest_decode() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mut pace = Pace::default();
    pace.record(count(500), at(0), at(250));
    assert_eq!(pace.to_string(), "prefill: 500 tokens at 2000.0 tok/s");
    pace.record(count(1), at(300), at(400));
    pace.record(count(1), at(500), at(750));
    assert_eq!(
        pace.to_string(),
        "prefill: 500 tokens at 2000.0 tok/s; decode: 2 tokens at 4.0 tok/s"
    );
}

/// The tokens the model held are told first, and only a prefill that read tokens has a speed.
#[test]
fn the_kept_tokens_are_told_and_a_prefill_only_when_it_read_tokens() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let kept = |tokens| Pace {
        kept: count(tokens),
        ..Pace::default()
    };
    let mut pace = kept(300);
    pace.record(count(12), at(0), at(250));
    pace.record(count(1), at(300), at(500));
    pace.record(count(1), at(500), at(750));
    assert_eq!(
        pace.to_string(),
        "kept: 300 tokens; prefill: 12 tokens at 48.0 tok/s; decode: 2 tokens at 4.0 tok/s"
    );
    let mut pace = kept(500);
    pace.record(count(0), at(0), at(10));
    assert_eq!(pace.to_string(), "kept: 500 tokens");
    pace.record(count(1), at(100), at(260));
    pace.record(count(1), at(300), at(510));
    assert_eq!(
        pace.to_string(),
        "kept: 500 tokens; decode: 2 tokens at 4.0 tok/s"
    );
}
