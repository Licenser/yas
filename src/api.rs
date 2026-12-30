//! The API's routes: OpenAI's under `/v1`, the server's own under `/api`.

use crate::downloads::{self, Action, Downloads, Unfit};
use crate::engine::{Engine, Event, SubmitError, Taken};
use crate::grammar::GrammarError;
use crate::grammar::answer::is_demanded;
use crate::installed::{AskedLora, Family, InstalledError, LoraEntry, ModelName, NameError};
use crate::lora;
use crate::markdown::to_html;
use crate::openai::{
    AnswerCall, AssistantMessage, CallIndex, ChatCompletion, ChatCompletionChunk,
    ChatCompletionRequest, Choice, ChoiceIndex, ChunkChoice, CompletionId, Delta, ErrorBody,
    ErrorKind, ErrorResponse, FinishReason, FunctionCall, Logprobs, Lora, Model, ModelId,
    ModelList, Role, Timings, TokenLogprob, ToolCallId, UnixSeconds, Usage, Warning,
};
use crate::prompt::PromptError;
use crate::stats::{Experts, Heat, Stats};
use crate::tokens::TokenCount;
use axum::body::Bytes;
use axum::extract::rejection::QueryRejection;
use axum::extract::{DefaultBodyLimit, Query, Request, State};
use axum::http::StatusCode;
use axum::http::header::{AUTHORIZATION, WWW_AUTHENTICATE};
use axum::middleware::{self, Next};
use axum::response::sse::{self, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use rand::RngExt;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::mem;
use std::path::absolute;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::task::spawn_blocking;

mod live;
mod loading;
mod switching;

pub use loading::Load;
use loading::Shown;
pub use switching::{Models, Refusal, Switch};

/// The owner `/v1/models` names for the loaded model.
const OWNER: &str = "yas";

/// The most bytes of a request for an answer: a conversation sends its pictures again with each.
const LARGEST: usize = 128 << 20;

/// What every request handler shares.
struct Api {
    load: Arc<Load>,
    models: Models,
    started: UnixSeconds,
    completions: AtomicU64,
    warned: Warned,
}

/// The API's routes, answered by the model of `load` once it is loaded (503 until then, and
/// without one), which clients may switch to another of `models`, and guarded by `key` if set.
pub fn router(load: Arc<Load>, models: Models, key: Option<ApiKey>) -> Router {
    let api = Api {
        load,
        models,
        started: now(),
        completions: AtomicU64::new(0),
        warned: Warned::default(),
    };
    let routes = Router::new()
        .route("/v1/models", get(list))
        .route(
            "/v1/chat/completions",
            post(chat_completions).layer(DefaultBodyLimit::max(LARGEST)),
        )
        .route("/api/markdown", post(markdown))
        .route("/api/stats", get(stats))
        .route("/api/experts", get(experts))
        .route("/api/glados", get(glados))
        .route("/api/loading", get(loading))
        .route("/api/model", post(switch))
        .route("/api/catalog", get(catalog).post(order))
        .with_state(Arc::new(api));
    match key {
        Some(key) => routes.layer(middleware::from_fn_with_state(key, authorize)),
        None => routes,
    }
}

impl Api {
    /// The engine that answers, once the model is loaded.
    fn engine(&self) -> Result<Arc<Engine>, ApiError> {
        self.load.engine()
    }
}

/// The most fields a run warns of, and the longest name among them, as clients can make up any.
const MOST_WARNED: usize = 64;
const LONGEST_WARNED: usize = 64;

/// The fields yas does not read that the log has named in this run.
#[derive(Default)]
struct Warned(Mutex<HashSet<String>>);

impl Warned {
    /// A line for the log for each of `fields` that this run has not named yet.
    fn lines(&self, fields: Vec<String>) -> Vec<String> {
        if fields.is_empty() {
            return Vec::new();
        }
        let mut warned = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut first = |field: &String| {
            field.len() <= LONGEST_WARNED
                && warned.len() < MOST_WARNED
                && warned.insert(field.clone())
        };
        (fields.into_iter())
            .filter(|field| first(field))
            .map(|field| format!("a request sets {field:?}, which yas does not read"))
            .collect()
    }
}

/// The key clients send as a Bearer token.
#[derive(Clone)]
pub struct ApiKey(Arc<str>);

/// An API key given as an empty string.
#[derive(Debug, thiserror::Error)]
#[error("the API key must not be empty")]
pub struct EmptyApiKey;

impl FromStr for ApiKey {
    type Err = EmptyApiKey;

    fn from_str(key: &str) -> Result<Self, Self::Err> {
        if key.is_empty() {
            Err(EmptyApiKey)
        } else {
            Ok(Self(key.into()))
        }
    }
}

/// Keeps the key out of logs.
impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

impl ApiKey {
    /// Compares in constant time for a given length, so timing reveals nothing of the key's content.
    fn matches(&self, token: &str) -> bool {
        self.0.as_bytes().ct_eq(token.as_bytes()).into()
    }
}

/// Serves a request only when it carries `key` as its Bearer token.
async fn authorize(State(key): State<ApiKey>, request: Request, next: Next) -> Response {
    let token = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(bearer_token);
    if token.is_some_and(|token| key.matches(token)) {
        next.run(request).await
    } else {
        ApiError::Unauthorized.into_response()
    }
}

/// The token of an `Authorization: Bearer <token>` header; the scheme is case-insensitive.
fn bearer_token(authorization: &str) -> Option<&str> {
    let (scheme, token) = authorization.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(token)
}

/// Those of the `installed` LoRAs that are for `family`, and those that `given` are the files of, which are
/// active. Where several are of one file, one alone stands for it, that for the family and of its scale first.
fn fitting(
    family: Option<&Family>,
    installed: &[(ModelName, LoraEntry)],
    given: &[lora::Source],
) -> Vec<Lora> {
    let made = |entry: &LoraEntry| family == Some(&entry.family);
    let mut scales = vec![None; installed.len()];
    for lora in given {
        let Ok(path) = absolute(&lora.path) else {
            continue;
        };
        let of_file = (installed.iter().enumerate())
            .filter(|(at, (_, entry))| entry.lora == path && scales[*at].is_none());
        let best = of_file.min_by_key(|(_, (_, entry))| {
            let same = entry.scale.to_bits() == lora.scale.to_bits();
            (!made(entry), !same)
        });
        if let Some((at, _)) = best {
            scales[at] = Some(lora.scale);
        }
    }
    let fitting = (installed.iter().zip(scales))
        .filter(|((_, entry), scale)| made(entry) || scale.is_some())
        .map(|((name, entry), scale)| Lora {
            id: name.to_string(),
            active: scale.is_some(),
            scale: scale.unwrap_or(entry.scale),
        });
    fitting.collect()
}

/// What `read` finds of what is installed, or nothing with a warning.
fn or_none<T>(read: Result<Vec<T>, InstalledError>) -> Vec<T> {
    read.unwrap_or_else(|err| {
        tracing::warn!("cannot list what is installed: {err}");
        Vec::new()
    })
}

/// The model that answers, then the others that are installed, each with its family and the LoRAs for that.
async fn list(State(api): State<Arc<Api>>) -> Json<ModelList> {
    let installed = api.models.installed.as_ref();
    let loras = installed.map_or_else(Vec::new, |all| or_none(all.lora_entries()));
    let names = installed.map_or_else(Vec::new, |all| or_none(all.names()));
    let (current, given) = api.load.model();
    // A model that cannot be read is listed all the same, and a switch to it tells why.
    let model = |id: ModelId, name: Option<&ModelName>| {
        let entry = name.and_then(|name| installed?.find(name).ok()?);
        let family = name.map(|name| {
            let family = entry.as_ref().map(|entry| entry.family(name));
            family.unwrap_or_else(|| name.into())
        });
        let own = entry.as_ref().map_or(&[][..], |entry| &entry.lora);
        let given = if name == current.as_ref() {
            &given
        } else {
            own
        };
        Model {
            id,
            created: api.started,
            owned_by: OWNER.into(),
            loaded: false,
            max_model_len: None,
            pictures: None,
            reasoning_efforts: Vec::new(),
            thinking: None,
            loras: fitting(family.as_ref(), &loras, given),
            family,
            about: entry.map(|entry| entry.about),
        }
    };
    let loaded = api.engine().ok().map(|engine| Model {
        loaded: true,
        max_model_len: Some(engine.prompter().context()),
        pictures: Some(engine.prompter().sees()),
        reasoning_efforts: (engine.prompter().levels().iter())
            .map(|level| level.effort)
            .collect(),
        thinking: Some(engine.prompter().menu()),
        ..model(engine.model().clone(), current.as_ref())
    });
    let mut data: Vec<Model> = loaded.into_iter().collect();
    for name in &names {
        let id = ModelId(name.to_string());
        if data.first().is_none_or(|loaded| loaded.id != id) {
            data.push(model(id, Some(name)));
        }
    }
    Json(ModelList { data })
}

/// The installed model that is to answer.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wanted {
    model: String,
    /// The installed LoRAs it answers with, none for an empty list; without the field those it was installed with.
    loras: Option<Vec<AskedLora>>,
}

/// Has another installed model answer in place of the loaded one, or that one with other LoRAs: told as soon as its
/// files are found fit, its load is then told of as any.
async fn switch(State(api): State<Arc<Api>>, body: Bytes) -> Result<Json<Shown>, ApiError> {
    let Wanted { model, loras } =
        serde_json::from_slice(&body).map_err(|err| ApiError::BadRequest(err.to_string()))?;
    let name: ModelName =
        (model.parse()).map_err(|err: NameError| ApiError::BadRequest(err.to_string()))?;
    let found = api.models.installed.as_ref().map(|all| all.find(&name));
    match found.transpose() {
        Ok(Some(Some(_))) => {}
        Ok(_) => return Err(ApiError::Unknown(name)),
        Err(err) => return Err(ApiError::BadRequest(err.to_string())),
    }
    for AskedLora { id, scale } in loras.iter().flatten() {
        if scale.is_some_and(|scale| !scale.is_finite()) {
            let told = format!("the scale of {id} is too large");
            return Err(ApiError::BadRequest(told));
        }
        let found = api.models.installed.as_ref().map(|all| all.find_lora(id));
        match found.transpose() {
            Ok(Some(Some(_))) => {}
            Ok(_) => return Err(ApiError::UnknownLora(id.clone())),
            Err(err) => return Err(ApiError::BadRequest(err.to_string())),
        }
    }
    match api.models.switch(name, loras).await {
        Some(begins) => begins?,
        None => return Err(ApiError::Ending),
    }
    api.load.shown().map(Json).ok_or(ApiError::NoModel)
}

impl Api {
    /// The catalog with how each of its offers stands.
    fn catalog(&self) -> Result<Json<downloads::Shown>, ApiError> {
        let shown = self.downloads()?.shown();
        Ok(Json(shown.map_err(Unfit::from)?))
    }

    fn downloads(&self) -> Result<&Arc<Downloads>, ApiError> {
        self.models.downloads.as_ref().ok_or(ApiError::NoHome)
    }
}

/// What the catalog offers, and how far each download is.
async fn catalog(State(api): State<Arc<Api>>) -> Result<Json<downloads::Shown>, ApiError> {
    api.downloads()?.renew();
    api.catalog()
}

/// What a client wants done with a row of the catalog.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Order {
    id: ModelName,
    action: Action,
}

/// Has a model or LoRA of the catalog downloaded and installed, or that stopped, and gives the catalog as it then is.
async fn order(
    State(api): State<Arc<Api>>,
    body: Bytes,
) -> Result<Json<downloads::Shown>, ApiError> {
    let Order { id, action } =
        serde_json::from_slice(&body).map_err(|err| ApiError::BadRequest(err.to_string()))?;
    api.downloads()?.order(&id, action)?;
    api.catalog()
}

async fn chat_completions(State(api): State<Arc<Api>>, body: Bytes) -> Result<Response, ApiError> {
    let request: ChatCompletionRequest =
        serde_json::from_slice(&body).map_err(|err| ApiError::BadRequest(err.to_string()))?;
    for line in api.warned.lines(request.unread()) {
        tracing::warn!("{line}");
    }
    if request.messages.is_empty() {
        return Err(ApiError::BadRequest("`messages` must not be empty".into()));
    }
    let scored = request.scored().is_some();
    let engine = api.engine()?;
    let stream = request.stream;
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let pictured = (request.messages.iter()).any(|m| m.pictures().next().is_some());
    // Decoding pictures and reading schemas take a while, in which the other clients' answers go on.
    let taken = if pictured || is_demanded(&request) {
        let submitting = Arc::clone(&engine);
        let submitted = spawn_blocking(move || submitting.submit(request)).await;
        submitted.unwrap_or(Err(SubmitError::Stopped))
    } else {
        engine.submit(request)
    };
    let Taken { events, warnings } = taken?;
    let answer = Answer {
        id: CompletionId(format!(
            "chatcmpl-{}",
            api.completions.fetch_add(1, Ordering::Relaxed)
        )),
        created: now(),
        model: engine.model().clone(),
        warnings,
    };
    if stream {
        Ok(Sse::new(chunks(answer, events, include_usage)).into_response())
    } else {
        Ok(Json(complete(answer, events, scored).await?).into_response())
    }
}

/// What the engine has counted and measured of its answers. Asking looks at the experts, whose totals are in it.
async fn stats(State(api): State<Arc<Api>>) -> Result<Json<Stats>, ApiError> {
    let engine = api.engine()?;
    engine.look_at_experts();
    Ok(Json(engine.stats()))
}

/// How far the model's load has come.
async fn loading(State(api): State<Arc<Api>>) -> Result<Json<Shown>, ApiError> {
    api.load.shown().map(Json).ok_or(ApiError::NoModel)
}

/// What the experts are asked by.
#[derive(Deserialize)]
struct Asked {
    /// What their heat is taken from.
    heat: Option<Heat>,
}

/// Where the engine's experts are and how hot, hottest first by the heat asked for.
async fn experts(
    State(api): State<Arc<Api>>,
    asked: Result<Query<Asked>, QueryRejection>,
) -> Result<Json<Experts>, ApiError> {
    let Query(Asked { heat }) = asked.map_err(|err| ApiError::BadRequest(err.body_text()))?;
    Ok(Json(api.engine()?.experts(heat)))
}

/// GLADOS's work and the stats as they change, for as long as the page is open; the engine records for them only then.
async fn glados(State(api): State<Arc<Api>>) -> impl IntoResponse {
    Sse::new(live::live(Arc::clone(&api.load))).keep_alive(KeepAlive::default())
}

/// A markdown text to translate.
#[derive(Deserialize)]
struct Markdown {
    text: String,
}

/// The HTML of a markdown text, which a page may show as it is.
#[derive(Serialize)]
struct Translated {
    html: String,
}

/// Translates a markdown text on the server, so that a page shows only HTML made here.
async fn markdown(body: Bytes) -> Result<Json<Translated>, ApiError> {
    let Markdown { text } =
        serde_json::from_slice(&body).map_err(|err| ApiError::BadRequest(err.to_string()))?;
    let html = to_html(&text).into_string();
    Ok(Json(Translated { html }))
}

/// What the completion, or every chunk of it, says about itself.
struct Answer {
    id: CompletionId,
    created: UnixSeconds,
    model: ModelId,
    /// What of the request has no effect, until it is told.
    warnings: Vec<Warning>,
}

impl Answer {
    fn chunk(
        &mut self,
        choices: Vec<ChunkChoice>,
        took: Option<(Usage, Timings)>,
    ) -> Result<sse::Event, axum::Error> {
        let (usage, timings) = took.unzip();
        sse::Event::default().json_data(ChatCompletionChunk {
            id: self.id.clone(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
            timings,
            warnings: mem::take(&mut self.warnings),
        })
    }

    fn delta(
        &mut self,
        delta: Delta,
        finish_reason: Option<FinishReason>,
    ) -> Result<sse::Event, axum::Error> {
        let choice = ChunkChoice {
            index: ChoiceIndex(0),
            delta,
            logprobs: None,
            finish_reason,
        };
        self.chunk(vec![choice], None)
    }

    /// A chunk of `text` with the log probabilities of `tokens`.
    fn scored(
        &mut self,
        text: String,
        tokens: Vec<TokenLogprob>,
    ) -> Result<sse::Event, axum::Error> {
        let choice = ChunkChoice {
            index: ChoiceIndex(0),
            delta: Delta {
                content: Some(text),
                ..Delta::default()
            },
            logprobs: Some(Logprobs { content: tokens }),
            finish_reason: None,
        };
        self.chunk(vec![choice], None)
    }
}

/// `call` under an id of its own, at its place in a streamed answer.
fn answer_call(call: FunctionCall, index: Option<CallIndex>) -> AnswerCall {
    let id: u64 = rand::make_rng::<StdRng>().random();
    AnswerCall {
        index,
        id: ToolCallId(format!("call_{id:016x}")),
        function: call.into(),
    }
}

/// Collects the engine's events into one completion, with log probabilities if it is `scored`.
async fn complete(
    answer: Answer,
    mut events: UnboundedReceiver<Event>,
    scored: bool,
) -> Result<ChatCompletion, ApiError> {
    let mut content = String::new();
    let mut logprobs = scored.then(Logprobs::default);
    let mut reasoning: Option<String> = None;
    let mut calls = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            Event::Reasoning(text) => reasoning.get_or_insert_default().push_str(&text),
            Event::Text(text) => content.push_str(&text),
            Event::Scored(text, tokens) => {
                content.push_str(&text);
                logprobs.get_or_insert_default().content.extend(tokens);
            }
            Event::Call(call) => calls.push(answer_call(call, None)),
            Event::Finish {
                reason,
                prompt,
                kept,
                completion,
                timings,
            } => {
                return Ok(ChatCompletion {
                    id: answer.id,
                    created: answer.created,
                    model: answer.model,
                    choices: vec![Choice {
                        index: ChoiceIndex(0),
                        message: AssistantMessage {
                            content: (calls.is_empty() || !content.is_empty()).then_some(content),
                            reasoning_content: reasoning,
                            tool_calls: calls,
                        },
                        logprobs,
                        finish_reason: reason,
                    }],
                    usage: Usage::new(prompt, kept, completion),
                    timings,
                    warnings: answer.warnings,
                });
            }
            Event::TooLong { prompt, context } => return Err(ApiError::too_long(prompt, context)),
            Event::Stuck(err) => return Err(ApiError::Stuck(err)),
        }
    }
    Err(ApiError::Interrupted)
}

/// Where a streamed answer stands.
enum Phase {
    Opening,
    Generating,
    Usage(Usage, Timings),
    Closing,
    Closed,
}

struct Streaming {
    answer: Answer,
    events: UnboundedReceiver<Event>,
    include_usage: bool,
    phase: Phase,
    /// The calls sent so far.
    calls: u32,
}

/// The engine's events as OpenAI's chunks: role, text and tool calls, finish reason, usage if
/// asked, `[DONE]`.
fn chunks(
    answer: Answer,
    events: UnboundedReceiver<Event>,
    include_usage: bool,
) -> impl Stream<Item = Result<sse::Event, axum::Error>> {
    let streaming = Streaming {
        answer,
        events,
        include_usage,
        phase: Phase::Opening,
        calls: 0,
    };
    stream::unfold(streaming, |mut streaming| async move {
        let event = match mem::replace(&mut streaming.phase, Phase::Closed) {
            Phase::Opening => {
                streaming.phase = Phase::Generating;
                let delta = Delta {
                    role: Some(Role::Assistant),
                    content: Some(String::new()),
                    ..Delta::default()
                };
                streaming.answer.delta(delta, None)
            }
            Phase::Generating => match streaming.events.recv().await {
                Some(Event::Reasoning(text)) => {
                    streaming.phase = Phase::Generating;
                    let delta = Delta {
                        reasoning_content: Some(text),
                        ..Delta::default()
                    };
                    streaming.answer.delta(delta, None)
                }
                Some(Event::Text(text)) => {
                    streaming.phase = Phase::Generating;
                    let delta = Delta {
                        content: Some(text),
                        ..Delta::default()
                    };
                    streaming.answer.delta(delta, None)
                }
                Some(Event::Scored(text, tokens)) => {
                    streaming.phase = Phase::Generating;
                    streaming.answer.scored(text, tokens)
                }
                Some(Event::Call(call)) => {
                    streaming.phase = Phase::Generating;
                    let index = CallIndex(streaming.calls);
                    streaming.calls += 1;
                    let delta = Delta {
                        tool_calls: vec![answer_call(call, Some(index))],
                        ..Delta::default()
                    };
                    streaming.answer.delta(delta, None)
                }
                Some(Event::Finish {
                    reason,
                    prompt,
                    kept,
                    completion,
                    timings,
                }) => {
                    streaming.phase = if streaming.include_usage {
                        Phase::Usage(Usage::new(prompt, kept, completion), timings)
                    } else {
                        Phase::Closing
                    };
                    streaming.answer.delta(Delta::default(), Some(reason))
                }
                Some(Event::TooLong { prompt, context }) => {
                    let error = ApiError::too_long(prompt, context);
                    sse::Event::default().json_data(error.body())
                }
                Some(Event::Stuck(err)) => {
                    let error = ApiError::Stuck(err);
                    tracing::error!("{error}");
                    sse::Event::default().json_data(error.body())
                }
                None => {
                    let error = ApiError::Interrupted;
                    tracing::error!("{error}");
                    sse::Event::default().json_data(error.body())
                }
            },
            Phase::Usage(usage, timings) => {
                streaming.phase = Phase::Closing;
                streaming.answer.chunk(vec![], Some((usage, timings)))
            }
            Phase::Closing => Ok(sse::Event::default().data("[DONE]")),
            Phase::Closed => return None,
        };
        Some((event, streaming))
    })
}

/// Why a request failed.
#[derive(Debug, thiserror::Error)]
enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("the request needs a valid API key as its Bearer token")]
    Unauthorized,
    #[error("no model is loaded")]
    NoModel,
    #[error("the model is loading")]
    Loading,
    #[error("no model called {0} is installed")]
    Unknown(ModelName),
    #[error("no LoRA called {0} is installed")]
    UnknownLora(ModelName),
    #[error(transparent)]
    Refused(#[from] Refusal),
    #[error("there is no home folder to keep models in")]
    NoHome,
    #[error(transparent)]
    Unfit(#[from] Unfit),
    #[error("the server is shutting down")]
    Ending,
    #[error(transparent)]
    Submit(#[from] SubmitError),
    #[error("the engine stopped before the answer was complete")]
    Interrupted,
    #[error(transparent)]
    Stuck(GrammarError),
}

impl ApiError {
    /// That a prompt of `tokens` is longer than a conversation of `context` tokens may be.
    fn too_long(tokens: TokenCount, context: TokenCount) -> Self {
        Self::Submit(SubmitError::Prompt(PromptError::TooLong {
            tokens,
            context,
        }))
    }

    fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_)
            | Self::Refused(Refusal::Unfit(_))
            | Self::Unfit(Unfit::NeedsYas { .. } | Unfit::Installed(_))
            | Self::Submit(
                SubmitError::Prompt(_) | SubmitError::UnknownToken(_) | SubmitError::Form(_),
            ) => StatusCode::BAD_REQUEST,
            Self::Unknown(_) | Self::UnknownLora(_) | Self::Unfit(Unfit::NotInCatalog(_)) => {
                StatusCode::NOT_FOUND
            }
            Self::Unfit(Unfit::NoRoom { .. }) => StatusCode::INSUFFICIENT_STORAGE,
            Self::Refused(Refusal::Busy) => StatusCode::CONFLICT,
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::NoModel
            | Self::Loading
            | Self::NoHome
            | Self::Ending
            | Self::Submit(SubmitError::Full) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Unfit(Unfit::Download(_))
            | Self::Submit(SubmitError::Stopped)
            | Self::Interrupted
            | Self::Stuck(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn body(&self) -> ErrorResponse {
        let (kind, code) = match self {
            Self::Submit(SubmitError::Prompt(PromptError::TooLong { .. })) => (
                ErrorKind::InvalidRequestError,
                Some("context_length_exceeded"),
            ),
            Self::BadRequest(_)
            | Self::Unknown(_)
            | Self::UnknownLora(_)
            | Self::Refused(_)
            | Self::Unfit(_)
            | Self::Submit(
                SubmitError::Prompt(_) | SubmitError::UnknownToken(_) | SubmitError::Form(_),
            ) => (ErrorKind::InvalidRequestError, None),
            Self::Unauthorized => (ErrorKind::InvalidRequestError, Some("invalid_api_key")),
            Self::NoModel
            | Self::Loading
            | Self::NoHome
            | Self::Ending
            | Self::Submit(_)
            | Self::Interrupted
            | Self::Stuck(_) => (ErrorKind::ServerError, None),
        };
        ErrorResponse {
            error: ErrorBody {
                message: self.to_string(),
                kind,
                param: None,
                code,
            },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        if status == StatusCode::INTERNAL_SERVER_ERROR {
            tracing::error!("{self}");
        }
        let body = Json(self.body());
        match self {
            // RFC 6750 asks a 401 to name the scheme the client should use.
            Self::Unauthorized => (status, [(WWW_AUTHENTICATE, "Bearer")], body).into_response(),
            _ => (status, body).into_response(),
        }
    }
}

/// The current time; a clock set before 1970 reads as the epoch.
fn now() -> UnixSeconds {
    UnixSeconds(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs()),
    )
}

#[cfg(test)]
mod tests;
