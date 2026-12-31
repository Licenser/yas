use super::{ApiKey, LONGEST_WARNED, Load, MOST_WARNED, Models, Refusal, Warned, router};
use crate::catalog::{Catalogs, Sources};
use crate::chat::ChatTemplate;
use crate::download::Hub;
use crate::downloads::Downloads;
use crate::engine::{Engine, Event, Job, Queue, QueueDepth};
use crate::experts::Lanes;
use crate::gpu::{Bytes, Ordinal};
use crate::grammar::GrammarError;
use crate::installed::{AskedLora, Entry, Installed, LoraEntry};
use crate::lora::Source;
use crate::markdown::to_html;
use crate::model_files::{Metadata, Value as Stated};
use crate::openai::{
    Arguments, ChatCompletionRequest, Content, FinishReason, FunctionCall, Logprob, Message,
    ModelId, Temperature, Timings, TokenLogprob, TopK, TopP,
};
use crate::progress::{LoadProgress, Phase};
use crate::prompt::pictures::tests::sight;
use crate::prompt::{Prompt, Prompter};
use crate::sampler::Recommended;
use crate::server::runtime;
use crate::stats::fixture::placement;
use crate::stats::scale::NAMES;
use crate::stats::{Measured, Stretch, Wanted};
use crate::tokenizer::fixture::{TOKENIZER, tokenizer};
use crate::tokens::{TokenCount, TokenId};
use crate::tools::fixture::CALLS;
use axum::Router;
use axum::body::{Body, BodyDataStream, to_bytes};
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;
use tokio::time::Instant;
use tower::ServiceExt;

const MODEL: &str = "test-model";

/// The effort asked for, the name of each tool, and each message's text and calls in turn, after
/// the sentence start.
const TEMPLATE: [&str; 3] = [
    "{{ bos_token }}\
    {% if reasoning_effort is defined %}({{ reasoning_effort }}){% endif %}\
    {% if response_format is defined %}{{ response_format.json_schema.schema | tojson }}{% endif %}\
    {% for t in tools or [] %}[{{ t.function.name }}]{% endfor %}\
    {% for m in messages %}{{ m.content or '' }}",
    CALLS,
    "{% endfor %}",
];

/// An engine handle for a model that reads `context` tokens.
fn handle(context: u32, depth: usize) -> (Engine, Queue<Job>) {
    recommending(Recommended::default(), context, depth)
}

/// An engine handle for a model that reads `context` tokens and comes with `recommended` sampling.
fn recommending(recommended: Recommended, context: u32, depth: usize) -> (Engine, Queue<Job>) {
    prompted(prompter(context), recommended, depth)
}

/// What writes the prompts of a model that reads `context` tokens and is shown no pictures.
fn prompter(context: u32) -> Prompter {
    let template = ChatTemplate::new(TEMPLATE.concat(), "<｜begin▁of▁sentence｜>", "").unwrap();
    Prompter::new(template, Arc::new(tokenizer()), TokenCount(context))
}

/// An engine handle for the model that `prompter` writes the prompts of.
fn prompted(prompter: Prompter, recommended: Recommended, depth: usize) -> (Engine, Queue<Job>) {
    let depth = QueueDepth(depth);
    Engine::new(ModelId(MODEL.into()), prompter, recommended, depth)
}

/// The finish of an answer to `prompt` tokens, `kept` of them held by the model, that took a
/// second for the others and one for the answer.
fn finish(reason: FinishReason, prompt: u32, kept: u32, completion: u32) -> Event {
    Event::Finish {
        reason,
        prompt: TokenCount(prompt),
        kept: TokenCount(kept),
        completion: TokenCount(completion),
        timings: Timings::new(
            second(prompt.saturating_sub(kept)),
            second(completion.saturating_sub(1)),
        ),
    }
}

/// A second over `tokens`.
fn second(tokens: u32) -> Stretch {
    Stretch {
        tokens: TokenCount(tokens),
        time: Duration::from_secs(1),
    }
}

/// An engine thread that answers every job with `events`, and hands each request, its prompt's
/// text and its tokens on to the test.
fn engine(
    events: Vec<Event>,
) -> (
    Engine,
    mpsc::Receiver<(ChatCompletionRequest, String, Vec<TokenId>)>,
) {
    let (engine, jobs) = handle(1000, 8);
    let (seen, requests) = mpsc::channel();
    thread::spawn(move || {
        while let Some(Job {
            request,
            prompt: Prompt { text, tokens, .. },
            reply,
            ..
        }) = jobs.recv()
        {
            seen.send((request, text, tokens)).unwrap();
            for event in &events {
                if !reply.send(event.clone()) {
                    break;
                }
            }
        }
    });
    (engine, requests)
}

/// The API's routes, answered by the model of `load`, with no other installed.
fn app(load: Arc<Load>) -> Router {
    router(load, Models::new(None).0, None)
}

/// A load that has handed the API `engine`.
fn loaded(engine: Engine) -> Arc<Load> {
    let load = Arc::new(Load::default());
    load.begin(None, Vec::new(), Arc::default(), None);
    load.ready(engine);
    load
}

fn chat(extra: &Value) -> Request<Body> {
    post(&asking(extra).to_string())
}

/// A request for an answer that sets the fields of `extra` too.
fn asking(extra: &Value) -> Value {
    let mut body = json!({"model": "any", "messages": [{"role": "user", "content": "Hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

/// The fields of `extra`, and that the answer is streamed.
fn asking_streamed(extra: &Value) -> Value {
    let mut fields = extra.clone();
    fields["stream"] = json!(true);
    fields
}

fn post(body: &str) -> Request<Body> {
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

fn markdown(body: &str) -> Request<Body> {
    Request::post("/api/markdown")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

fn stats() -> Request<Body> {
    Request::get("/api/stats").body(Body::empty()).unwrap()
}

fn loading() -> Request<Body> {
    Request::get("/api/loading").body(Body::empty()).unwrap()
}

/// A request for the experts, with `query` after the path.
fn experts(query: &str) -> Request<Body> {
    let path = format!("/api/experts{query}");
    Request::get(path).body(Body::empty()).unwrap()
}

/// A request for GLADOS's work, with `query` after the path.
fn glados() -> Request<Body> {
    Request::get("/api/glados").body(Body::empty()).unwrap()
}

async fn call(app: Router, request: Request<Body>) -> (StatusCode, String) {
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

/// The `data` of each server-sent event, in order.
fn sse_data(body: &str) -> Vec<&str> {
    body.split("\n\n")
        .filter(|event| !event.is_empty())
        .map(|event| event.strip_prefix("data: ").unwrap())
        .collect()
}

fn json_of(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[tokio::test]
async fn models_lists_the_loaded_model() {
    let (mut engine, _jobs) = handle(1000, 1);
    engine.limit(TokenCount(600));
    let models = Request::get("/v1/models").body(Body::empty()).unwrap();
    let (status, body) = call(app(loaded(engine)), models).await;
    assert_eq!(status, StatusCode::OK);
    let list = json_of(&body);
    assert_eq!(list["data"].as_array().unwrap().len(), 1);
    assert_eq!(list["data"][0]["id"], MODEL);
    assert_eq!(list["data"][0]["owned_by"], "yas");
    assert_eq!(list["data"][0]["max_model_len"], 600);
    let efforts = json!(["minimal", "low", "medium", "high", "xhigh", "max"]);
    assert_eq!(list["data"][0]["reasoning_efforts"], efforts);
    let thinking = &list["data"][0]["thinking"];
    assert_eq!(thinking["levels"].as_array().unwrap().len(), 6);
    assert_eq!(thinking["levels"][0]["effort"], "minimal");
    assert_eq!(thinking["default"], json!(null));
}

/// The list tells whether the loaded model can be shown pictures, by which the page offers to attach some.
#[tokio::test]
async fn models_tells_whether_the_loaded_model_sees_pictures() {
    for sight in [None, Some(sight().0)] {
        let sees = sight.is_some();
        let prompter = prompter(1000).with_sight(sight);
        let (engine, _jobs) = prompted(prompter, Recommended::default(), 1);
        let models = Request::get("/v1/models").body(Body::empty()).unwrap();
        let (_, body) = call(app(loaded(engine)), models).await;
        assert_eq!(json_of(&body)["data"][0]["pictures"], sees);
    }
}

#[tokio::test]
async fn models_is_empty_without_a_model() {
    let models = Request::get("/v1/models").body(Body::empty()).unwrap();
    let (status, body) = call(app(Arc::default()), models).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json_of(&body)["data"], json!([]));
}

/// The list holds the loaded model first, then the others installed, each once; a switch reaches the server by an
/// installed name alone, and its client hears why it does not begin.
#[tokio::test]
async fn clients_switch_between_the_installed_models() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().join("models"));
    for name in ["another", MODEL] {
        let entry = Entry {
            model: "m.gguf".into(),
            ..Entry::default()
        };
        installed.add(&name.parse().unwrap(), entry).unwrap();
    }
    let (engine, _jobs) = handle(1000, 1);
    let (models, mut switches) = Models::new(Some(installed));
    let app = router(loaded(engine), models, None);
    let list = Request::get("/v1/models").body(Body::empty()).unwrap();
    let list = json_of(&call(app.clone(), list).await.1);
    let shown = |at: usize| {
        (
            list["data"][at]["id"].clone(),
            list["data"][at]["loaded"].clone(),
        )
    };
    assert_eq!(list["data"].as_array().unwrap().len(), 2);
    assert_eq!(shown(0), (json!(MODEL), json!(true)));
    assert_eq!(shown(1), (json!("another"), json!(false)));

    let asked = |name: &str| {
        let body = json!({"model": name}).to_string();
        Request::post("/api/model").body(Body::from(body)).unwrap()
    };
    assert_eq!(
        call(app.clone(), asked("absent")).await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        call(app.clone(), asked("../m")).await.0,
        StatusCode::BAD_REQUEST
    );
    let replies = [
        (Ok(()), StatusCode::OK),
        (Err(Refusal::Busy), StatusCode::CONFLICT),
        (Err(Refusal::Unfit("torn".into())), StatusCode::BAD_REQUEST),
    ];
    for (reply, status) in replies {
        let answers = async {
            let switch = switches.recv().await.unwrap();
            assert_eq!(switch.name.to_string(), "another");
            switch.answer(reply);
        };
        let (told, ()) = tokio::join!(call(app.clone(), asked("another")), answers);
        assert_eq!(told.0, status);
    }
    drop(switches);
    let ending = call(app, asked("another")).await.0;
    assert_eq!(ending, StatusCode::SERVICE_UNAVAILABLE);
}

/// Clients see the catalog with how each offer stands, and what they order by a row's own id and action is taken.
#[tokio::test]
async fn clients_order_from_the_catalog() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().join("installed"));
    let hub = Hub::of_user(Some(dir.path().join("hub"))).unwrap();
    let catalogs = Catalogs::built_in().unwrap();
    let id = catalogs.offers()[0].1[0].name.to_string();
    let sources = Sources::new(vec!["yas=catalog.toml".parse().unwrap()]).unwrap();
    let downloads = Downloads::new(catalogs, sources, installed.clone(), hub);
    let models = Models::new(Some(installed)).0;
    let app = router(Arc::default(), models.with(Some(Arc::new(downloads))), None);
    let shown = || Request::get("/api/catalog").body(Body::empty()).unwrap();
    let order = |id: &str, action: &str| {
        let body = json!({"id": id, "action": action}).to_string();
        Request::post("/api/catalog")
            .body(Body::from(body))
            .unwrap()
    };
    let (status, body) = call(app.clone(), shown()).await;
    assert_eq!(status, StatusCode::OK);
    let first = &json_of(&body)["families"][0]["offers"][0];
    assert_eq!(first["id"], json!(id));
    // Whether the disk has room for it depends on the machine.
    if first["action"] == json!("download") {
        let (status, body) = call(app.clone(), order(&id, "download")).await;
        assert_eq!(status, StatusCode::OK);
        let first = &json_of(&body)["families"][0]["offers"][0];
        assert_eq!(
            (&first["told"], &first["action"]),
            (&json!("waiting"), &json!("stop"))
        );
    }
    for (id, action, status) in [
        (id.as_str(), "stop", StatusCode::OK),
        ("m.absent", "download", StatusCode::NOT_FOUND),
        (id.as_str(), "burn", StatusCode::BAD_REQUEST),
        ("../m", "download", StatusCode::BAD_REQUEST),
    ] {
        assert_eq!(
            call(app.clone(), order(id, action)).await.0,
            status,
            "{id} {action}"
        );
    }
    let homeless = router(Arc::default(), Models::new(None).0, None);
    assert_eq!(
        call(homeless, shown()).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

/// The LoRA file at `path`, applied at `scale`.
fn source(path: &str, scale: f32) -> Source {
    Source {
        path: path.into(),
        scale,
    }
}

/// `MODEL` and another model that has a LoRA of its own, and the LoRAs for them, installed in a folder.
fn with_loras() -> (tempfile::TempDir, Installed) {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    for (name, lora) in [
        ("another", vec![source("/given.gguf", 1.0)]),
        (MODEL, vec![]),
    ] {
        let entry = Entry {
            model: "m.gguf".into(),
            lora,
            ..Entry::default()
        };
        installed.add(&name.parse().unwrap(), entry).unwrap();
    }
    for (name, scale, model) in [
        ("on", 1.0, MODEL),
        ("off", 0.5, MODEL),
        ("given", 1.0, "another"),
    ] {
        let entry = LoraEntry {
            lora: format!("/{name}.gguf").into(),
            scale,
            family: model.parse().unwrap(),
        };
        installed.add_lora(&name.parse().unwrap(), entry).unwrap();
    }
    let twin = LoraEntry {
        lora: "/on.gguf".into(),
        scale: 2.0,
        family: MODEL.parse().unwrap(),
    };
    installed
        .add_lora(&"on-twice".parse().unwrap(), twin)
        .unwrap();
    (dir, installed)
}

/// Each model is listed with the LoRAs for it and those it answers with, or will once loaded, however they were given,
/// a file of two names once.
#[tokio::test]
async fn models_are_listed_with_their_loras() {
    let (_dir, installed) = with_loras();
    let load = Arc::new(Load::default());
    let on = [source("/on.gguf", 2.0), source("/given.gguf", 1.0)];
    load.begin(
        Some(MODEL.parse().unwrap()),
        on.to_vec(),
        Arc::default(),
        None,
    );
    load.ready(handle(1000, 1).0);
    let (models, _switches) = Models::new(Some(installed));
    let app = router(Arc::clone(&load), models, None);
    let list = Request::get("/v1/models").body(Body::empty()).unwrap();
    let list = json_of(&call(app.clone(), list).await.1);
    assert_eq!(
        list["data"][0]["loras"],
        json!([
            {"id": "given", "active": true, "scale": 1.0},
            {"id": "off", "active": false, "scale": 0.5},
            {"id": "on", "active": false, "scale": 1.0},
            {"id": "on-twice", "active": true, "scale": 2.0},
        ])
    );
    assert_eq!(
        list["data"][1]["loras"],
        json!([{"id": "given", "active": true, "scale": 1.0}])
    );

    let families = [0, 1].map(|at: usize| list["data"][at]["family"].clone());
    assert_eq!(families, [json!(MODEL), json!("another")]);

    let off = vec![source("/off.gguf", 3.0)];
    load.begin(Some(MODEL.parse().unwrap()), off, Arc::default(), None);
    let list = Request::get("/v1/models").body(Body::empty()).unwrap();
    let list = json_of(&call(app.clone(), list).await.1);
    let models = list["data"].as_array().unwrap();
    let loading = models.iter().find(|model| model["id"] == MODEL).unwrap();
    assert_eq!(
        loading["loras"][0],
        json!({"id": "off", "active": true, "scale": 3.0})
    );
}

/// A switch carries installed LoRAs alone, never a file, each with a scale of its own or none.
#[tokio::test]
async fn clients_choose_the_loras_of_a_model() {
    let (_dir, installed) = with_loras();
    let (models, mut switches) = Models::new(Some(installed));
    let app = router(loaded(handle(1000, 1).0), models, None);
    let asked = |loras: Value| {
        let body = json!({"model": MODEL, "loras": loras}).to_string();
        Request::post("/api/model").body(Body::from(body)).unwrap()
    };
    for (loras, status) in [
        (json!([{"id": "absent"}]), StatusCode::NOT_FOUND),
        (
            json!([{"id": "on"}, {"id": "/on.gguf"}]),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!([{"id": "on", "scale": 1e300}]),
            StatusCode::BAD_REQUEST,
        ),
        (json!(["on"]), StatusCode::BAD_REQUEST),
    ] {
        assert_eq!(call(app.clone(), asked(loras)).await.0, status);
    }
    let on = |id: &str, scale| AskedLora {
        id: id.parse().unwrap(),
        scale,
    };
    let both = json!([{"id": "on"}, {"id": "off", "scale": 0.5}]);
    for (loras, want) in [
        (both, Some(vec![on("on", None), on("off", Some(0.5))])),
        (json!([]), Some(vec![])),
        (Value::Null, None),
    ] {
        let answers = async {
            let switch = switches.recv().await.unwrap();
            assert_eq!(switch.loras, want);
            switch.answer(Ok(()));
        };
        let (told, ()) = tokio::join!(call(app.clone(), asked(loras)), answers);
        assert_eq!(told.0, StatusCode::OK);
    }
}

/// Why a model asked for does not answer is told beside the one loaded in its place, and until the next load, which
/// names its model; a
/// load that fails for good leaves no model.
#[tokio::test]
async fn a_failed_load_is_told_of() {
    let (engine, _jobs) = handle(1000, 1);
    let load = Arc::new(Load::default());
    let app = app(Arc::clone(&load));
    load.begin(None, Vec::new(), Arc::default(), Some("torn".into()));
    load.ready(engine);
    let shown = json_of(&call(app.clone(), loading()).await.1);
    assert_eq!(
        (&shown["phase"], &shown["failure"]),
        (&json!("ready"), &json!("torn"))
    );
    load.begin(
        Some("next".parse().unwrap()),
        Vec::new(),
        Arc::default(),
        None,
    );
    let shown = json_of(&call(app.clone(), loading()).await.1);
    assert_eq!(
        (&shown["model"], &shown["failure"]),
        (&json!("next"), &Value::Null)
    );
    load.failed("worn".into());
    let shown = json_of(&call(app.clone(), loading()).await.1);
    assert_eq!(
        (&shown["phase"], &shown["failure"]),
        (&json!("failed"), &json!("worn"))
    );
    let (_, error) = call(app, chat(&json!({}))).await;
    assert_eq!(json_of(&error)["error"]["message"], "no model is loaded");
}

#[tokio::test]
async fn completion_joins_the_engines_text() {
    let (engine, requests) = engine(vec![
        Event::Text("Hel".into()),
        Event::Text("lo".into()),
        finish(FinishReason::Length, 3, 1, 2),
    ]);
    let (status, body) = call(app(loaded(engine)), chat(&json!({"max_tokens": 2}))).await;
    assert_eq!(status, StatusCode::OK);
    let completion = json_of(&body);
    assert_eq!(completion["model"], MODEL);
    assert_eq!(
        completion["choices"],
        json!([{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "length"}])
    );
    assert_eq!(
        completion["usage"],
        json!({
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 1}
        })
    );
    assert_eq!(
        completion["timings"],
        json!({
            "prompt_n": 2, "prompt_ms": 1000.0, "prompt_per_second": 2.0,
            "predicted_n": 1, "predicted_ms": 1000.0, "predicted_per_second": 1.0
        })
    );

    let (request, text, prompt) = requests.recv().unwrap();
    assert_eq!(text, "<｜begin▁of▁sentence｜>Hi");
    assert_eq!(prompt, TOKENIZER.encode(&text).unwrap());
    assert_eq!(
        *request.messages,
        [Message::User {
            name: None,
            content: Content::Text("Hi".into())
        }]
    );
    assert_eq!(request.max_completion_tokens, Some(TokenCount(2)));
}

#[tokio::test]
async fn the_tools_a_request_offers_reach_the_prompt_unless_it_chooses_none() {
    let (engine, requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let app = app(loaded(engine));
    let tools = json!([{"type": "function", "function": {"name": "ls"}}]);
    let named = json!({"type": "function", "function": {"name": "ls"}});
    for (choice, expected) in [
        (json!("auto"), "[ls]Hi"),
        (json!("required"), "[ls]Hi"),
        (named, "[ls]Hi"),
        (json!("none"), "Hi"),
    ] {
        let request = chat(&json!({"tools": tools, "tool_choice": choice}));
        let (status, _) = call(app.clone(), request).await;
        assert_eq!(status, StatusCode::OK);
        let (_, text, _) = requests.recv().unwrap();
        assert_eq!(
            text,
            format!("<｜begin▁of▁sentence｜>{expected}"),
            "{choice}"
        );
    }
}

#[tokio::test]
async fn the_effort_a_request_asks_for_reaches_the_prompt() {
    let (engine, requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let request = chat(&json!({"reasoning_effort": "low"}));
    let (status, _) = call(app(loaded(engine)), request).await;
    assert_eq!(status, StatusCode::OK);
    let (_, text, _) = requests.recv().unwrap();
    assert_eq!(text, "<｜begin▁of▁sentence｜>(low)Hi");
}

#[tokio::test]
async fn completions_get_distinct_ids() {
    let (engine, _requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let app = app(loaded(engine));
    let (_, first) = call(app.clone(), chat(&json!({}))).await;
    let (_, second) = call(app, chat(&json!({}))).await;
    let (first, second) = (json_of(&first), json_of(&second));
    assert!(first["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_ne!(first["id"], second["id"]);
}

#[tokio::test]
async fn stream_sends_role_text_finish_and_usage_then_done() {
    let (engine, _requests) = engine(vec![
        Event::Text("Hel".into()),
        Event::Text("lo".into()),
        finish(FinishReason::Stop, 3, 1, 2),
    ]);
    let request = chat(&json!({"stream": true, "stream_options": {"include_usage": true}}));
    let (status, body) = call(app(loaded(engine)), request).await;
    assert_eq!(status, StatusCode::OK);

    let data = sse_data(&body);
    assert_eq!(data.last(), Some(&"[DONE]"));
    let chunks: Vec<Value> = data[..data.len() - 1].iter().map(|d| json_of(d)).collect();
    let choices: Vec<&Value> = chunks.iter().map(|chunk| &chunk["choices"]).collect();
    assert_eq!(
        choices,
        [
            &json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]),
            &json!([{"index": 0, "delta": {"content": "Hel"}, "finish_reason": null}]),
            &json!([{"index": 0, "delta": {"content": "lo"}, "finish_reason": null}]),
            &json!([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
            &json!([]),
        ]
    );
    assert_eq!(
        chunks[4]["usage"],
        json!({
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 1}
        })
    );
    assert!(
        chunks
            .iter()
            .all(|chunk| chunk["id"] == chunks[0]["id"] && chunk["model"] == MODEL)
    );
}

/// Each piece's log probabilities come in its chunk, and all of them in a plain answer, one
/// without text included.
#[tokio::test]
async fn log_probabilities_come_with_their_text() {
    let scored = |token: &str, logprob| TokenLogprob {
        token: Logprob {
            token: token.into(),
            logprob,
            bytes: Some(token.into()),
        },
        top_logprobs: vec![],
    };
    let (answering, _requests) = engine(vec![
        Event::Scored("Hel".into(), vec![scored("Hello", -0.5)]),
        Event::Scored("lo!".into(), vec![scored("!", -1.5)]),
        finish(FinishReason::Stop, 3, 1, 2),
    ]);
    let scoring = app(loaded(answering));
    let hello = json!({"token": "Hello", "logprob": -0.5, "bytes": b"Hello", "top_logprobs": []});
    let mark = json!({"token": "!", "logprob": -1.5, "bytes": b"!", "top_logprobs": []});

    let (_, plain) = call(scoring.clone(), chat(&json!({"logprobs": true}))).await;
    let choice = json_of(&plain)["choices"][0].clone();
    assert_eq!(choice["message"]["content"], "Hello!");
    assert_eq!(choice["logprobs"], json!({"content": [hello, mark]}));

    let request = chat(&json!({"logprobs": true, "stream": true}));
    let (_, streamed) = call(scoring, request).await;
    let data = sse_data(&streamed);
    let choices: Vec<Value> = (data[1..data.len() - 1].iter())
        .map(|data| json_of(data)["choices"][0].clone())
        .collect();
    assert_eq!(
        choices,
        [
            json!({"index": 0, "delta": {"content": "Hel"}, "logprobs": {"content": [hello]}, "finish_reason": null}),
            json!({"index": 0, "delta": {"content": "lo!"}, "logprobs": {"content": [mark]}, "finish_reason": null}),
            json!({"index": 0, "delta": {}, "finish_reason": "stop"}),
        ]
    );

    let (silent, _requests) = engine(vec![finish(FinishReason::Stop, 3, 1, 0)]);
    let request = chat(&json!({"logprobs": true}));
    let (_, plain) = call(app(loaded(silent)), request).await;
    assert_eq!(
        json_of(&plain)["choices"][0]["logprobs"],
        json!({"content": []})
    );
}

/// A request for none of the likeliest tokens is answered without log probabilities.
#[tokio::test]
async fn no_top_logprobs_need_no_logprobs() {
    let (engine, _requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let request = chat(&json!({"top_logprobs": 0}));
    let (status, body) = call(app(loaded(engine)), request).await;
    assert_eq!(status, StatusCode::OK);
    assert!(json_of(&body)["choices"][0].get("logprobs").is_none());
}

/// A call of `ls` in an answer, as the engine reads it.
fn ls(path: &str) -> Event {
    let arguments = json!({"path": path, "all": true});
    Event::Call(FunctionCall {
        name: "ls".into(),
        arguments: Arguments(arguments.as_object().unwrap().clone()),
    })
}

/// Takes the id out of a call, which is another for every call.
fn take_id(call: &mut Value) -> String {
    let id = call.as_object_mut().unwrap().remove("id").unwrap();
    id.as_str().unwrap().to_owned()
}

#[tokio::test]
async fn a_completion_gives_the_calls_of_the_answer() {
    let (engine, _requests) = engine(vec![
        ls("a"),
        ls("b"),
        finish(FinishReason::ToolCalls, 3, 1, 2),
    ]);
    let (_, body) = call(app(loaded(engine)), chat(&json!({}))).await;
    let mut choice = json_of(&body)["choices"][0].clone();
    assert_eq!(choice["finish_reason"], "tool_calls");
    let calls = choice["message"]["tool_calls"].as_array_mut().unwrap();
    let ids: Vec<String> = calls.iter_mut().map(take_id).collect();
    assert_ne!(ids[0], ids[1]);
    let function = |arguments: &str| json!({"name": "ls", "arguments": arguments});
    assert_eq!(
        choice["message"],
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"type": "function", "function": function(r#"{"path":"a","all":true}"#)},
            {"type": "function", "function": function(r#"{"path":"b","all":true}"#)},
        ]})
    );
}

#[tokio::test]
async fn a_stream_gives_each_call_whole_with_its_place() {
    let (engine, _requests) = engine(vec![
        Event::Text("I look.".into()),
        ls("a"),
        ls("b"),
        finish(FinishReason::ToolCalls, 3, 1, 2),
    ]);
    let request = chat(&json!({"stream": true}));
    let (_, body) = call(app(loaded(engine)), request).await;
    let data = sse_data(&body);
    let mut choices: Vec<Value> = (data[1..data.len() - 1].iter())
        .map(|data| json_of(data)["choices"][0].clone())
        .collect();
    let ids: Vec<String> = (choices[1..3].iter_mut())
        .map(|choice| take_id(&mut choice["delta"]["tool_calls"][0]))
        .collect();
    assert_ne!(ids[0], ids[1]);
    let made = |index: u32, arguments: &str| {
        let function = json!({"name": "ls", "arguments": arguments});
        json!({"tool_calls": [{"index": index, "type": "function", "function": function}]})
    };
    assert_eq!(
        choices,
        [
            json!({"index": 0, "delta": {"content": "I look."}, "finish_reason": null}),
            json!({"index": 0, "delta": made(0, r#"{"path":"a","all":true}"#), "finish_reason": null}),
            json!({"index": 0, "delta": made(1, r#"{"path":"b","all":true}"#), "finish_reason": null}),
            json!({"index": 0, "delta": {}, "finish_reason": "tool_calls"}),
        ]
    );
}

/// The message a completion gives reads as a message of the next request, its calls as they were.
#[tokio::test]
async fn an_answer_with_calls_reads_back_in_the_next_request() {
    let (engine, _requests) = engine(vec![ls("a"), finish(FinishReason::ToolCalls, 3, 1, 2)]);
    let (_, body) = call(app(loaded(engine)), chat(&json!({}))).await;
    let message = json_of(&body)["choices"][0]["message"].clone();
    let Message::Assistant { tool_calls, .. } = serde_json::from_value(message).unwrap() else {
        panic!("the assistant's message");
    };
    let calls = tool_calls.unwrap().into_iter();
    let read: Vec<Event> = calls.map(|call| Event::Call(call.function)).collect();
    assert_eq!(read, [ls("a")]);
}

#[tokio::test]
async fn bad_requests_are_refused_with_the_reason() {
    for (body, reason) in [
        ("{", "EOF"),
        (r#"{"model": "any"}"#, "messages"),
        (r#"{"messages": []}"#, "messages"),
        (
            r#"{"messages": [{"role": "user", "content": "Hi"}], "temperature": 2.5}"#,
            "temperature",
        ),
    ] {
        let (status, error) = call(app(Arc::default()), post(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let error = json_of(&error);
        assert_eq!(error["error"]["type"], "invalid_request_error", "{body}");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(message.contains(reason), "{body}: {message}");
    }
}

/// A picture makes a request larger than those of text get, and one for a model that sees none is refused for that.
#[tokio::test]
async fn a_request_holds_pictures_of_many_bytes() {
    let image = json!({"url": format!("data:image/png;base64,{}", "A".repeat(3 << 20))});
    let parts = json!([{"type": "image_url", "image_url": image}]);
    let messages = json!([{"role": "user", "content": parts}]);
    let (engine, _jobs) = handle(1000, 1);
    let asked = chat(&json!({"messages": messages}));
    let (status, error) = call(app(loaded(engine)), asked).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let error = json_of(&error);
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("image encoder"), "{message}");
}

/// What of a request has no effect comes beside the answer, in a stream's first chunk alone; a
/// request that has its effect whole gets the answer by itself.
#[tokio::test]
async fn fields_without_an_effect_are_told_beside_the_answer() {
    let (engine, _requests) = engine(vec![
        Event::Text("Hi".into()),
        finish(FinishReason::Stop, 1, 0, 1),
    ]);
    let app = app(loaded(engine));
    let mut asked = json!({"top_logprobs": 2, "n": 3});
    let warnings = json!([
        {"param": "n", "message": "yas does not read this field"},
        {"param": "top_logprobs", "message": "it needs `logprobs` to be true"},
    ]);
    let (status, body) = call(app.clone(), chat(&asked)).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_of(&body);
    assert_eq!(body["warnings"], warnings);
    assert_eq!(body["choices"][0]["message"]["content"], "Hi");
    asked["stream"] = json!(true);
    let (_, stream) = call(app.clone(), chat(&asked)).await;
    let chunks = stream
        .split("\n\n")
        .filter_map(|event| event.strip_prefix("data: "));
    let chunks: Vec<Value> = chunks
        .take_while(|data| *data != "[DONE]")
        .map(json_of)
        .collect();
    assert_eq!(chunks[0]["warnings"], warnings);
    assert!(
        chunks[1..]
            .iter()
            .all(|chunk| chunk.get("warnings").is_none())
    );
    let (_, plain) = call(app, chat(&json!({}))).await;
    assert!(json_of(&plain).get("warnings").is_none());
}

/// The lines that requests of `bodies` add to the log of one run.
fn logged(bodies: &[Value]) -> Vec<String> {
    let warned = Warned::default();
    let unread = |body: &Value| {
        let request: ChatCompletionRequest = serde_json::from_value(asking(body)).unwrap();
        request.unread()
    };
    (bodies.iter())
        .flat_map(|body| warned.lines(unread(body)))
        .collect()
}

/// The log names a field yas does not read once, however often it comes, and holds nothing of
/// what a request says.
#[test]
fn the_log_names_each_unread_field_once_and_no_value() {
    let asked = json!({
        "user": "secret", "top_a": 0.12345, "stop": "secret",
        "chat_template_kwargs": {"tone": "secret"},
        "messages": [{"role": "user", "content": "secret"}],
    });
    let lines = logged(&[asked.clone(), asked, json!({"user": "another"})]);
    assert_eq!(lines.len(), 3, "{lines:?}");
    let log = lines.join("\n");
    for name in ["user", "top_a", "chat_template_kwargs.tone"] {
        let named = log.matches(&format!("{name:?}")).count();
        assert_eq!(named, 1, "{name}: {log}");
    }
    for said in ["secret", "another", "0.12345"] {
        assert!(!log.contains(said), "{said}: {log}");
    }
}

/// Names that clients make up fill neither the log nor the memory, and stay on their line.
#[test]
fn the_log_names_a_bounded_number_of_unread_fields() {
    let fields =
        |names: Vec<String>| -> Value { names.into_iter().map(|name| (name, 1)).collect() };
    let overlong = fields(vec!["x".repeat(LONGEST_WARNED + 1), "two\nlines".into()]);
    let many = fields((0..2 * MOST_WARNED).map(|i| format!("field{i}")).collect());
    let lines = logged(&[overlong, many]);
    assert_eq!(lines.len(), MOST_WARNED);
    assert!(lines[0].contains(r#""two\nlines""#), "{}", lines[0]);
    assert!(
        lines
            .iter()
            .all(|line| !line.contains("xx") && !line.contains('\n'))
    );
}

#[tokio::test]
async fn markdown_comes_back_as_the_translators_html() {
    let text = "**bold** <script>alert(1)</script>";
    let request = markdown(&json!({"text": text}).to_string());
    let (status, body) = call(app(Arc::default()), request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json_of(&body), json!({"html": to_html(text).into_string()}));
}

#[tokio::test]
async fn markdown_that_is_no_request_is_refused_with_the_reason() {
    for (body, reason) in [("{", "EOF"), ("{}", "text"), (r#"{"text": 1}"#, "string")] {
        let (status, error) = call(app(Arc::default()), markdown(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let error = json_of(&error);
        assert_eq!(error["error"]["type"], "invalid_request_error", "{body}");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(message.contains(reason), "{body}: {message}");
    }
}

/// The stats are the engine's board: they count the job its queue took, still in flight, and
/// the one the full queue turned away.
#[tokio::test]
async fn stats_count_the_jobs_the_queue_took_and_turned_away() {
    let (engine, _jobs) = handle(1000, 1);
    let app = app(loaded(engine));
    let taken = chat(&json!({"stream": true}));
    let taken = app.clone().oneshot(taken).await.unwrap();
    assert_eq!(taken.status(), StatusCode::OK);
    let (status, _) = call(app.clone(), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

    let (status, body) = call(app, stats()).await;
    assert_eq!(status, StatusCode::OK);
    let counted = json!({"asked": 1, "finished": 0, "cut": 0, "turned_away": 1, "in_flight": 1});
    assert_eq!(json_of(&body)["answers"], counted);
}

/// Asking for the stats has the experts told again after an answer, as their totals are among them.
#[tokio::test]
async fn asking_for_the_stats_looks_at_the_experts() {
    let (engine, _jobs) = handle(1000, 1);
    let board = Arc::clone(engine.board());
    board.gpus(Vec::new());
    board.placement(placement());
    board.lanes(Lanes::default());
    board.plan(None);
    board.record(Measured {
        prompt: TokenCount(1),
        kept: TokenCount(0),
        read: None,
        decode: None,
        finish: None,
        drafted: TokenCount(0),
        drafts_kept: TokenCount(0),
        sampling: None,
        drafting: None,
    });
    assert_eq!(board.wanted(), None);
    let (status, _) = call(app(loaded(engine)), stats()).await;
    assert_eq!(status, StatusCode::OK);
    board.gpus(Vec::new());
    assert_eq!(board.wanted(), Some(Wanted::Experts));
}

#[tokio::test]
async fn stats_without_a_model_are_unavailable() {
    let (status, error) = call(app(Arc::default()), stats()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(&error)["error"]["message"], "no model is loaded");
}

/// The experts the board was told of are given by the heat asked for, by the placing profile
/// when none is; an engine that has told of none gives none.
#[tokio::test]
async fn experts_are_given_by_the_heat_asked_for() {
    let (engine, _jobs) = handle(1000, 1);
    let board = Arc::clone(engine.board());
    let app = app(loaded(engine));
    let untold = json!({"version": 0, "heat": "session", "heats": [], "scale": NAMES, "places": [], "layers": []});
    let (status, body) = call(app.clone(), experts("")).await;
    assert_eq!((status, json_of(&body)), (StatusCode::OK, untold));

    board.placement(placement());
    let asked = [
        ("", "profile"),
        ("?heat=profile", "profile"),
        ("?heat=session", "session"),
        ("?heat=steps", "steps"),
        ("?heat=passes", "passes"),
    ];
    for (query, heat) in asked {
        let (status, body) = call(app.clone(), experts(query)).await;
        assert_eq!(status, StatusCode::OK, "{query}");
        assert_eq!(json_of(&body)["heat"], heat, "{query}");
    }
}

/// A look at the stats or the experts wakes an engine without a job to tell them anew, unless it
/// has told them as they are.
#[tokio::test]
async fn a_look_wakes_an_engine_only_for_what_it_has_not_told() {
    for told in [false, true] {
        for look in [stats(), experts("")] {
            let (engine, jobs) = handle(1000, 1);
            if told {
                engine.board().gpus(Vec::new());
                engine.board().placement(placement());
                engine.board().lanes(Lanes::default());
                engine.board().plan(None);
            }
            assert!(jobs.waiting().unwrap().is_none());
            let (status, _) = call(app(loaded(engine)), look).await;
            assert_eq!(status, StatusCode::OK);
            // With the engine's handle gone a queue without a look ends.
            assert_eq!(jobs.wait().is_err(), told);
        }
    }
}

#[tokio::test]
async fn experts_by_an_unknown_heat_are_a_bad_request() {
    let (engine, _jobs) = handle(1000, 1);
    let (status, error) = call(app(loaded(engine)), experts("?heat=lava")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error = json_of(&error);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("lava"), "{message}");
}

#[tokio::test]
async fn experts_without_a_model_are_unavailable() {
    let (status, error) = call(app(Arc::default()), experts("")).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(&error)["error"]["message"], "no model is loaded");
}

/// The next thing a page is told, by its name.
async fn told(live: &mut BodyDataStream) -> (String, Value) {
    let bytes = live.next().await.expect("the page is told on").unwrap();
    let told = json_of(sse_data(str::from_utf8(&bytes).unwrap())[0]);
    let mut told = told.as_object().unwrap().clone().into_iter();
    told.next().unwrap()
}

/// A page is told what is new of the model that answers while it is open, which has the engine record; nothing is told
/// twice but the stats.
#[tokio::test(start_paused = true)]
async fn a_page_is_told_of_glados_and_the_stats_while_it_is_open() {
    let (engine, _jobs) = handle(1000, 1);
    let watch = Arc::clone(engine.watch());
    let response = app(loaded(engine)).oneshot(glados()).await.unwrap();
    assert!(!watch.watched());
    let mut live = response.into_body().into_data_stream();
    assert_eq!(told(&mut live).await, ("scene".into(), Value::Null));
    assert!(watch.watched());
    let start = Instant::now();
    for _ in 0..2 {
        let (name, stats) = told(&mut live).await;
        assert_eq!(
            (name.as_str(), &stats["tokens"]["answer"]),
            ("stats", &json!(0))
        );
    }
    assert_eq!(start.elapsed(), Duration::from_secs(2));
}

/// A page stays open through a load, which it is told of once it is known where the model goes, and is told once why
/// there is no model; the end of the server ends it.
#[tokio::test(start_paused = true)]
async fn a_page_is_told_on_through_a_load_until_the_server_ends() {
    let load = Arc::new(Load::default());
    let response = app(Arc::clone(&load)).oneshot(glados()).await.unwrap();
    let mut live = response.into_body().into_data_stream();
    let away = |why: &str| ("away".to_owned(), json!(why));
    assert_eq!(told(&mut live).await, away("no model is loaded"));
    let progress = Arc::<LoadProgress>::default();
    load.begin(None, Vec::new(), Arc::clone(&progress), None);
    assert_eq!(told(&mut live).await, away("the model is loading"));
    progress.onto(vec![Ordinal(0)]);
    let step = |told: (String, Value)| (told.0, told.1["summary"].clone());
    let summary = |words: &str| ("load".to_owned(), json!(words));
    assert_eq!(step(told(&mut live).await), summary("opening the model"));
    progress.expect(Bytes(4_000_000), Bytes(0), [(Ordinal(0), Bytes(4_000_000))]);
    progress.enter(Phase::Reading);
    progress.read(Bytes(1_000_000));
    let reading = "reading the weights · 1 of 4 MB · 2 MB/s";
    assert_eq!(step(told(&mut live).await), summary(reading));
    let (engine, _jobs) = handle(1000, 1);
    load.ready(engine);
    // The load stays drawn until the next stats, as this engine tells of no machine.
    assert_eq!(told(&mut live).await.0, "stats");
    assert_eq!(told(&mut live).await, ("scene".into(), Value::Null));
    assert_eq!(told(&mut live).await.0, "stats");
    load.end();
    assert!(live.next().await.is_none());
}

#[tokio::test]
async fn completion_without_a_model_is_unavailable() {
    let (status, error) = call(app(Arc::default()), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(&error)["error"]["type"], "server_error");
}

#[tokio::test]
async fn completion_waits_until_the_model_is_loaded() {
    let (engine, _requests) = engine(vec![finish(FinishReason::Stop, 3, 3, 0)]);
    let load = Arc::new(Load::default());
    load.begin(None, Vec::new(), Arc::default(), None);
    let app = app(Arc::clone(&load));
    let (status, error) = call(app.clone(), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(&error)["error"]["message"], "the model is loading");
    let models = Request::get("/v1/models").body(Body::empty()).unwrap();
    assert_eq!(
        json_of(&call(app.clone(), models).await.1)["data"],
        json!([])
    );
    load.ready(engine);
    assert_eq!(call(app.clone(), chat(&json!({}))).await.0, StatusCode::OK);
    assert_eq!(json_of(&call(app, loading()).await.1)["phase"], "ready");
}

/// Once the next model's load begins, the engine before gets no more jobs and requests are told of the load, whose
/// progress it shows; then the next engine answers.
#[tokio::test]
async fn a_model_gives_way_to_the_next() {
    let (first, jobs) = handle(1000, 1);
    let load = loaded(first);
    let app = app(Arc::clone(&load));
    load.begin(None, Vec::new(), Arc::default(), None);
    assert!(jobs.recv().is_none());
    assert_eq!(
        call(app.clone(), chat(&json!({}))).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    let shown = json_of(&call(app.clone(), loading()).await.1);
    assert_eq!(
        (&shown["phase"], &shown["memory"]),
        (&json!("opening"), &Value::Null)
    );
    let (next, _requests) = engine(vec![finish(FinishReason::Stop, 3, 3, 0)]);
    load.ready(next);
    assert_eq!(call(app, chat(&json!({}))).await.0, StatusCode::OK);
}

#[tokio::test]
async fn loading_tells_the_step_and_the_bytes_placed() {
    let load = Arc::new(Load::default());
    let progress = Arc::<LoadProgress>::default();
    load.begin(None, Vec::new(), Arc::clone(&progress), None);
    progress.expect(Bytes(4 << 30), Bytes(4 << 30), []);
    progress.enter(Phase::Reading);
    progress.in_memory(Bytes(1 << 30));
    progress.expect_table(Bytes(8 << 30));
    progress.table_in_memory(Bytes(6 << 30));
    let (status, body) = call(app(load), loading()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json_of(&body),
        json!({
            "phase": "reading",
            "step": "reading the weights",
            "memory": {"fraction": 0.25, "text": "1.00 GiB of 4.00 GiB"},
            "gpus": null,
            "tables": {"fraction": 0.75, "text": "6.00 GiB of 8.00 GiB"}
        })
    );
}

#[tokio::test]
async fn loading_without_a_model_is_unavailable() {
    let (status, error) = call(app(Arc::default()), loading()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(&error)["error"]["message"], "no model is loaded");
}

#[tokio::test]
async fn completion_with_a_full_queue_is_unavailable() {
    let (engine, _jobs) = handle(1000, 0);
    let (status, error) = call(app(loaded(engine)), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(&error)["error"]["type"], "server_error");
}

#[tokio::test]
async fn a_prompt_the_model_cannot_take_is_a_bad_request() {
    // With no room in the queue, only a refusal before queueing answers 400.
    let (engine, _jobs) = handle(2, 0);
    let (status, error) = call(app(loaded(engine)), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error = json_of(&error);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    // Clients shorten the conversation and ask again where they find this code or this wording.
    assert_eq!(error["error"]["code"], "context_length_exceeded");
    let message = error["error"]["message"].as_str().unwrap();
    let wording = "maximum context length is 2 tokens";
    assert!(message.contains(wording), "{message}");
}

/// A prompt that the engine finds too long is refused as one too long for the model is, plain and streamed.
#[tokio::test]
async fn a_prompt_the_gpus_have_no_memory_for_is_too_long() {
    for stream in [false, true] {
        let (engine, _requests) = engine(vec![Event::TooLong {
            prompt: TokenCount(9),
            context: TokenCount(4),
        }]);
        let request = chat(&json!({"stream": stream}));
        let (status, body) = call(app(loaded(engine)), request).await;
        let error = if stream {
            assert_eq!(status, StatusCode::OK);
            json_of(sse_data(&body).last().unwrap())
        } else {
            assert_eq!(status, StatusCode::BAD_REQUEST);
            json_of(&body)
        };
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_eq!(error["error"]["code"], "context_length_exceeded");
        let message = error["error"]["message"].as_str().unwrap();
        let wording = "maximum context length is 4 tokens";
        assert!(message.contains(wording), "{message}");
    }
}

/// A schema that is none refuses the request, as does a strict one that cannot be enforced whole. What is not
/// enforced of another is told beside the answer. The model reads the schema where its template has a place for it.
#[tokio::test]
async fn a_schema_is_enforced_or_told() {
    let (engine, requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let app = app(loaded(engine));
    let demanding = |schema: Value, strict: bool| {
        let schema = json!({"name": "a", "schema": schema, "strict": strict});
        chat(&json!({"response_format": {"type": "json_schema", "json_schema": schema}}))
    };
    let unique = json!({"type": "array", "uniqueItems": true});
    let param = "response_format.json_schema.schema";
    for (request, why) in [
        (demanding(json!({"type": "nonsense"}), false), "nonsense"),
        (demanding(unique.clone(), true), "uniqueItems"),
    ] {
        let (status, error) = call(app.clone(), request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error = json_of(&error);
        assert_eq!(error["error"]["type"], "invalid_request_error");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(
            message.contains(why) && message.contains(param),
            "{message}"
        );
        assert!(!message.contains("start:"), "{message}");
    }
    assert!(requests.try_recv().is_err());
    let (status, answer) = call(app, demanding(unique, false)).await;
    assert_eq!(status, StatusCode::OK);
    let warnings = &json_of(&answer)["warnings"];
    assert_eq!(warnings[0]["param"], param);
    let message = warnings[0]["message"].as_str().unwrap();
    assert!(message.contains("uniqueItems"), "{message}");
    let (_, text, _) = requests.recv().unwrap();
    assert!(
        text.contains(r#"{"type": "array", "uniqueItems": true}"#),
        "{text}"
    );
}

/// A call can be forced only of a tool the request offers.
#[tokio::test]
async fn a_forced_call_of_no_tool_is_refused() {
    let (engine, requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let (status, error) = call(
        app(loaded(engine)),
        chat(&json!({"tool_choice": "required"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error = json_of(&error);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("tool_choice"), "{message}");
    assert!(requests.try_recv().is_err());
}

/// An answer that cannot go on in its form is an error, plain and streamed, and no finished answer.
#[tokio::test]
async fn an_answer_that_leaves_its_form_is_a_server_error() {
    for stream in [false, true] {
        let stuck = Event::Stuck(GrammarError::Stuck("lost".into()));
        let (engine, _requests) = engine(vec![Event::Text("{".into()), stuck]);
        let request = chat(&json!({"stream": stream}));
        let (status, body) = call(app(loaded(engine)), request).await;
        let error = if stream {
            assert_eq!(status, StatusCode::OK);
            json_of(sse_data(&body).last().unwrap())
        } else {
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            json_of(&body)
        };
        assert_eq!(error["error"]["type"], "server_error");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(message.contains("lost"), "{message}");
    }
}

/// A bias may name any token of the fixture's vocabulary, which ends at 742, and no other.
#[tokio::test]
async fn a_bias_for_a_token_the_model_does_not_know_is_a_bad_request() {
    let (engine, _requests) = engine(vec![finish(FinishReason::Stop, 1, 0, 0)]);
    let app = app(loaded(engine));
    let biased = |token: &str| chat(&json!({"logit_bias": {"3": 1, token: -100}}));
    let (status, _) = call(app.clone(), biased("742")).await;
    assert_eq!(status, StatusCode::OK);
    let (status, error) = call(app, biased("743")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error = json_of(&error);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("token 743"), "{message}");
}

#[tokio::test]
async fn completion_from_a_stopped_engine_is_a_server_error() {
    let (engine, jobs) = handle(1000, 1);
    drop(jobs);
    let (status, error) = call(app(loaded(engine)), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(json_of(&error)["error"]["type"], "server_error");
}

#[tokio::test]
async fn engine_stopping_mid_answer_is_a_server_error() {
    let (engine, _requests) = engine(vec![Event::Text("Hel".into())]);
    let app = app(loaded(engine));

    let (status, error) = call(app.clone(), chat(&json!({}))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(json_of(&error)["error"]["type"], "server_error");

    let (status, body) = call(app, chat(&json!({"stream": true}))).await;
    assert_eq!(status, StatusCode::OK);
    let data = sse_data(&body);
    let last = json_of(data.last().unwrap());
    assert_eq!(last["error"]["type"], "server_error");
}

/// A job is picked by what its request sets, and by what the model's file recommends for the rest.
#[tokio::test]
async fn a_request_that_sets_no_sampling_gets_the_models() {
    let stated = [
        ("general.sampling.temp", Stated::F32(0.7)),
        ("general.sampling.top_p", Stated::F32(0.95)),
        ("general.sampling.top_k", Stated::I32(20)),
    ];
    let metadata: Metadata = (stated.into_iter())
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    for (asked, want) in [
        (json!({}), (Some(0.7), Some(0.95), Some(20))),
        (json!({"temperature": 0}), (Some(0.0), Some(0.95), Some(20))),
        (
            json!({"top_p": 1, "top_k": 0}),
            (Some(0.7), Some(1.0), Some(0)),
        ),
    ] {
        let recommended = Recommended::from_metadata(&metadata);
        let (engine, jobs) = recommending(recommended, 1000, 1);
        let request = chat(&asking_streamed(&asked));
        let response = app(loaded(engine)).oneshot(request);
        let _response = response.await.unwrap();
        let ChatCompletionRequest {
            temperature,
            top_p,
            top_k,
            min_p,
            ..
        } = jobs.recv().unwrap().request;
        let got = (
            temperature.map(Temperature::get),
            top_p.map(TopP::get),
            top_k.map(|TopK(count)| count),
        );
        assert_eq!((got, min_p), (want, None), "{asked}");
    }
}

#[tokio::test]
async fn engine_learns_when_a_streaming_client_goes() {
    let (engine, jobs) = handle(1000, 1);
    let response = app(loaded(engine))
        .oneshot(chat(&json!({"stream": true})))
        .await
        .unwrap();
    let job = jobs.recv().unwrap();
    assert!(job.reply.send(Event::Text("Hel".into())));
    drop(response);
    assert!(!job.reply.send(Event::Text("lo".into())));
}

fn finish_reason() -> impl Strategy<Value = FinishReason> {
    prop_oneof![Just(FinishReason::Stop), Just(FinishReason::Length)]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// A client gets the same answer and reasoning whether it streams or not.
    #[test]
    fn streamed_and_plain_answers_agree(
        pieces in vec((any::<bool>(), any::<String>()), 0..8),
        reason in finish_reason(),
        prompt in 0..100_000_u32,
        kept in 0..100_000_u32,
        completion in 0..100_000_u32,
        include_usage in any::<bool>(),
    ) {
        let joined = |reasoning: bool| -> String {
            pieces.iter().filter(|(r, _)| *r == reasoning).map(|(_, text)| text.as_str()).collect()
        };
        let (texts, thought) = (joined(false), joined(true));
        let mut events: Vec<Event> = (pieces.iter().cloned())
            .map(|(reasoning, text)| if reasoning { Event::Reasoning(text) } else { Event::Text(text) })
            .collect();
        events.push(finish(reason, prompt, kept, completion));
        let (plain, streamed) = runtime().unwrap().block_on(async {
            let (engine, _requests) = engine(events);
            let app = app(loaded(engine));
            let (_, plain) = call(app.clone(), chat(&json!({}))).await;
            let stream = json!({"stream": true, "stream_options": {"include_usage": include_usage}});
            let (_, streamed) = call(app, chat(&stream)).await;
            (plain, streamed)
        });
        let plain = json_of(&plain);
        let data = sse_data(&streamed);
        prop_assert_eq!(data.last(), Some(&"[DONE]"));
        let chunks: Vec<Value> = data[..data.len() - 1].iter().map(|d| json_of(d)).collect();

        let streamed_text: String = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .collect();
        prop_assert_eq!(&streamed_text, &texts);
        prop_assert_eq!(&plain["choices"][0]["message"]["content"], &json!(texts));

        let streamed_reasoning: Vec<&str> = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        prop_assert_eq!(streamed_reasoning.concat(), thought.clone());
        let reasoned = pieces.iter().any(|(reasoning, _)| *reasoning);
        let plain_reasoning = plain["choices"][0]["message"].get("reasoning_content").cloned();
        prop_assert_eq!(plain_reasoning, reasoned.then(|| json!(thought)));

        let finish_reasons: Vec<&Value> = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"].get(0))
            .map(|choice| &choice["finish_reason"])
            .filter(|reason| !reason.is_null())
            .collect();
        prop_assert_eq!(finish_reasons, [&plain["choices"][0]["finish_reason"]]);

        for field in ["usage", "timings"] {
            let told: Vec<&Value> = chunks.iter().filter_map(|chunk| chunk.get(field)).collect();
            if include_usage {
                prop_assert_eq!(told, [&plain[field]]);
            } else {
                prop_assert!(told.is_empty());
            }
        }
    }
}

const KEY: &str = "sk-test-key";

fn api_key(text: &str) -> ApiKey {
    text.parse().unwrap()
}

fn models_with(authorization: Option<&str>) -> Request<Body> {
    let mut request = Request::get("/v1/models");
    if let Some(authorization) = authorization {
        request = request.header("authorization", authorization);
    }
    request.body(Body::empty()).unwrap()
}

#[tokio::test]
async fn requests_without_the_key_are_unauthorized() {
    let app = router(Arc::default(), Models::new(None).0, Some(api_key(KEY)));
    let mut requests: Vec<(String, Request<Body>)> = [
        None,
        Some("Bearer wrong"),
        Some("Basic sk-test-key"),
        Some("sk-test-key"),
        Some("Bearer"),
        Some("Bearer "),
        Some("Bearer sk-test-ke"),
        Some("Bearer sk-test-key2"),
    ]
    .into_iter()
    .map(|authorization| (format!("{authorization:?}"), models_with(authorization)))
    .collect();
    requests.push(("chat completion".into(), chat(&json!({}))));
    requests.push(("markdown".into(), markdown(r#"{"text": "Hi"}"#)));
    requests.push(("stats".into(), stats()));
    requests.push(("experts".into(), experts("")));

    for (name, request) in requests {
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{name}");
        assert_eq!(response.headers()["www-authenticate"], "Bearer", "{name}");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let error: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error", "{name}");
        assert_eq!(error["error"]["code"], "invalid_api_key", "{name}");
    }
}

#[tokio::test]
async fn requests_with_the_key_are_served() {
    let app = router(Arc::default(), Models::new(None).0, Some(api_key(KEY)));
    for authorization in [
        "Bearer sk-test-key",
        "bearer sk-test-key",
        "BEARER sk-test-key",
    ] {
        let (status, _) = call(app.clone(), models_with(Some(authorization))).await;
        assert_eq!(status, StatusCode::OK, "{authorization}");
    }
}

#[test]
fn an_empty_api_key_is_refused() {
    assert!("".parse::<ApiKey>().is_err());
}

#[test]
fn the_api_key_stays_out_of_debug_output() {
    assert!(!format!("{:?}", api_key(KEY)).contains(KEY));
}

/// A token as a client might send it for `key`: the key itself, a near miss, or anything.
fn presented(key: String) -> impl Strategy<Value = String> {
    let truncated = key[..key.len() - 1].to_owned();
    let extended = key.clone();
    prop_oneof![
        Just(key),
        Just(truncated),
        "[!-~]".prop_map(move |extra| format!("{extended}{extra}")),
        "[!-~]{1,40}",
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Only the exact key gets a request through.
    #[test]
    fn only_the_exact_key_is_served(
        (key, token) in "[!-~]{1,40}".prop_flat_map(|key| (Just(key.clone()), presented(key))),
    ) {
        let status = runtime().unwrap().block_on(async {
            let app = router(Arc::default(), Models::new(None).0, Some(api_key(&key)));
            call(app, models_with(Some(&format!("Bearer {token}")))).await.0
        });
        prop_assert_eq!(status == StatusCode::OK, token == key, "{}", status);
    }
}
