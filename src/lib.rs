//! OpenCHODE — multi-protocol LLM gateway.
//!
//! It speaks three client wire protocols *in* —
//! Anthropic Messages (`/v1/messages`, Claude Code), OpenAI Chat Completions
//! (`/v1/chat/completions`), and OpenAI Responses (`/v1/responses`, Codex) — and
//! translates each, through one canonical model, to a configurable backend that
//! speaks OpenAI chat or Anthropic messages *out*.
//!
//! Exposed as a library so the host CLI can embed it (`OpenCHODE`) as
//! well as run it standalone via the `openchode` binary.

pub mod config;

mod canonical;
mod egress;
mod error;
mod ingress;
mod util;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use std::sync::Arc;

pub use config::Gateway;

/// Shared handler state: the routing table + a reusable HTTP client.
#[derive(Clone)]
pub struct AppState {
    pub gw: Arc<Gateway>,
    pub http: reqwest::Client,
}

impl AppState {
    pub fn new(gw: Gateway) -> Self {
        Self {
            gw: Arc::new(gw),
            http: reqwest::Client::new(),
        }
    }
}

/// Build the axum router for the gateway. Useful for embedding/testing.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        // Anthropic / Claude Code
        .route("/v1/messages", post(ingress::anthropic::handle))
        .route(
            "/v1/messages/count_tokens",
            post(ingress::anthropic::count_tokens),
        )
        // OpenAI Chat Completions (opencode, older Codex)
        .route("/v1/chat/completions", post(ingress::openai_chat::handle))
        // OpenAI Responses (modern Codex)
        .route("/v1/responses", post(ingress::openai_responses::handle))
        .with_state(state)
}

/// Bind to `host:port` and serve until the process is terminated.
pub async fn serve(gw: Gateway, host: &str, port: u16) -> std::io::Result<()> {
    let app = router(AppState::new(gw));
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("OpenCHODE listening on http://{addr}");
    tracing::info!("  Anthropic  (Claude Code): POST /v1/messages");
    tracing::info!("  OpenAI chat (opencode):   POST /v1/chat/completions");
    tracing::info!("  OpenAI resp (Codex):      POST /v1/responses");
    axum::serve(listener, app).await
}

async fn health() -> Response {
    Json(json!({"status": "ok"})).into_response()
}

/// `GET /v1/models` — superset shape that satisfies both OpenAI and Anthropic
/// model-list consumers. Ids come from the configured routes.
async fn models(State(state): State<AppState>, _headers: HeaderMap) -> Response {
    let created = util::unix_secs();
    let data: Vec<_> = state
        .gw
        .model_ids
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "type": "model",
                "created": created,
                "owned_by": "openchode",
                "display_name": id,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}
