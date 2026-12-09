//! The OpenAI-compatible routes.

use crate::engine::{Engine, Event, SubmitError};
use crate::openai::{
    AssistantMessage, ChatCompletion, ChatCompletionChunk, ChatCompletionRequest, Choice,
    ChoiceIndex, ChunkChoice, CompletionId, Delta, ErrorBody, ErrorKind, ErrorResponse,
    FinishReason, Model, ModelId, ModelList, Role, UnixSeconds, Usage,
};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{self, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::UnboundedReceiver;

/// The owner `/v1/models` names for the loaded model.
const OWNER: &str = "yas";

/// What every request handler shares.
struct Api {
    engine: Option<Engine>,
    started: UnixSeconds,
    completions: AtomicU64,
}

/// The API's routes, answered by `engine`; while there is none, completions answer 503.
pub fn router(engine: Option<Engine>) -> Router {
    let api = Api {
        engine,
        started: now(),
        completions: AtomicU64::new(0),
    };
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(Arc::new(api))
}

async fn models(State(api): State<Arc<Api>>) -> Json<ModelList> {
    let data = api
        .engine
        .iter()
        .map(|engine| Model {
            id: engine.model().clone(),
            created: api.started,
            owned_by: OWNER.into(),
        })
        .collect();
    Json(ModelList { data })
}

async fn chat_completions(State(api): State<Arc<Api>>, body: Bytes) -> Result<Response, ApiError> {
    let request: ChatCompletionRequest =
        serde_json::from_slice(&body).map_err(|err| ApiError::BadRequest(err.to_string()))?;
    if request.messages.is_empty() {
        return Err(ApiError::BadRequest("`messages` must not be empty".into()));
    }
    let engine = api.engine.as_ref().ok_or(ApiError::NoModel)?;
    let stream = request.stream;
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let events = engine.submit(request)?;
    let answer = Answer {
        id: CompletionId(format!(
            "chatcmpl-{}",
            api.completions.fetch_add(1, Ordering::Relaxed)
        )),
        created: now(),
        model: engine.model().clone(),
    };
    if stream {
        Ok(Sse::new(chunks(answer, events, include_usage)).into_response())
    } else {
        Ok(Json(complete(answer, events).await?).into_response())
    }
}

/// What the completion, or every chunk of it, says about itself.
struct Answer {
    id: CompletionId,
    created: UnixSeconds,
    model: ModelId,
}

impl Answer {
    fn chunk(
        &self,
        choices: Vec<ChunkChoice>,
        usage: Option<Usage>,
    ) -> Result<sse::Event, axum::Error> {
        sse::Event::default().json_data(ChatCompletionChunk {
            id: self.id.clone(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
        })
    }

    fn delta(
        &self,
        delta: Delta,
        finish_reason: Option<FinishReason>,
    ) -> Result<sse::Event, axum::Error> {
        let choice = ChunkChoice {
            index: ChoiceIndex(0),
            delta,
            finish_reason,
        };
        self.chunk(vec![choice], None)
    }
}

/// Collects the engine's events into one completion.
async fn complete(
    answer: Answer,
    mut events: UnboundedReceiver<Event>,
) -> Result<ChatCompletion, ApiError> {
    let mut content = String::new();
    while let Some(event) = events.recv().await {
        match event {
            Event::Text(text) => content.push_str(&text),
            Event::Finish {
                reason,
                prompt,
                completion,
            } => {
                return Ok(ChatCompletion {
                    id: answer.id,
                    created: answer.created,
                    model: answer.model,
                    choices: vec![Choice {
                        index: ChoiceIndex(0),
                        message: AssistantMessage { content },
                        finish_reason: reason,
                    }],
                    usage: Usage::new(prompt, completion),
                });
            }
        }
    }
    Err(ApiError::Interrupted)
}

/// Where a streamed answer stands.
enum Phase {
    Opening,
    Generating,
    Usage(Usage),
    Closing,
    Closed,
}

struct Streaming {
    answer: Answer,
    events: UnboundedReceiver<Event>,
    include_usage: bool,
    phase: Phase,
}

/// The engine's events as OpenAI's chunks: role, text, finish reason, usage if asked, `[DONE]`.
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
    };
    stream::unfold(streaming, |mut streaming| async move {
        let event = match std::mem::replace(&mut streaming.phase, Phase::Closed) {
            Phase::Opening => {
                streaming.phase = Phase::Generating;
                let delta = Delta {
                    role: Some(Role::Assistant),
                    content: Some(String::new()),
                };
                streaming.answer.delta(delta, None)
            }
            Phase::Generating => match streaming.events.recv().await {
                Some(Event::Text(text)) => {
                    streaming.phase = Phase::Generating;
                    let delta = Delta {
                        role: None,
                        content: Some(text),
                    };
                    streaming.answer.delta(delta, None)
                }
                Some(Event::Finish {
                    reason,
                    prompt,
                    completion,
                }) => {
                    streaming.phase = if streaming.include_usage {
                        Phase::Usage(Usage::new(prompt, completion))
                    } else {
                        Phase::Closing
                    };
                    streaming.answer.delta(Delta::default(), Some(reason))
                }
                None => {
                    let error = ApiError::Interrupted;
                    tracing::error!("{error}");
                    sse::Event::default().json_data(error.body())
                }
            },
            Phase::Usage(usage) => {
                streaming.phase = Phase::Closing;
                streaming.answer.chunk(vec![], Some(usage))
            }
            Phase::Closing => Ok(sse::Event::default().data("[DONE]")),
            Phase::Closed => return None,
        };
        Some((event, streaming))
    })
}

/// Why a completion failed.
#[derive(Debug, thiserror::Error)]
enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("no model is loaded")]
    NoModel,
    #[error(transparent)]
    Submit(#[from] SubmitError),
    #[error("the engine stopped before the answer was complete")]
    Interrupted,
}

impl ApiError {
    fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NoModel | Self::Submit(SubmitError::Full) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Submit(SubmitError::Stopped) | Self::Interrupted => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }
    }

    fn body(&self) -> ErrorResponse {
        let kind = match self {
            Self::BadRequest(_) => ErrorKind::InvalidRequestError,
            Self::NoModel | Self::Submit(_) | Self::Interrupted => ErrorKind::ServerError,
        };
        ErrorResponse {
            error: ErrorBody {
                message: self.to_string(),
                kind,
                param: None,
                code: None,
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
        (status, Json(self.body())).into_response()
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
