//! Ingress: one module per client-facing wire protocol. Each parses its request
//! body into a canonical [`ChatRequest`], calls [`run`] to get a canonical event
//! stream from the routed backend, then renders that stream back in its own wire
//! format (SSE when streaming, a single JSON body otherwise).

pub mod anthropic;
pub mod openai_chat;
pub mod openai_responses;

use crate::canonical::{ChatRequest, Event};
use crate::error::GwError;
use crate::AppState;
use axum::http::HeaderMap;
use futures::stream::BoxStream;

/// Resolve the model to a backend and open the upstream event stream.
pub async fn run(
    state: &AppState,
    client_key: Option<&str>,
    mut req: ChatRequest,
) -> Result<BoxStream<'static, Result<Event, GwError>>, GwError> {
    let resolved = state.gw.resolve(&req.model).ok_or_else(|| {
        GwError::bad_request(format!(
            "no route matches model `{}` (and no catch-all `*` route configured)",
            req.model
        ))
    })?;
    let backend = resolved.backend.clone();
    req.model = resolved.model;
    tracing::info!(model = %req.model, backend = %backend.name, wire = ?backend.wire, stream = req.stream, "routing");
    // Cloud-passthrough fallback: only forward the client's presented key upstream when
    // the gateway has NO shared secret of its own. When `server.api_key` IS set, the key
    // the client presented *is* that gateway secret — forwarding it upstream would leak
    // it to the backend provider, so we pass None and rely on the backend's own key.
    let upstream_fallback = if state.gw.server.api_key.is_some() {
        None
    } else {
        client_key
    };
    crate::egress::open(&state.http, &backend, upstream_fallback, &req).await
}

/// Pull the client's presented credential from either the Anthropic-style
/// `x-api-key` header or an OpenAI-style `Authorization: Bearer` header.
pub fn client_key(headers: &HeaderMap) -> Option<String> {
    if let Some(v) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if !v.is_empty() {
            return Some(v.to_string());
        }
    }
    if let Some(v) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let token = v
            .strip_prefix("Bearer ")
            .or_else(|| v.strip_prefix("bearer "))
            .unwrap_or(v);
        if !token.is_empty() {
            return Some(token.to_string());
        }
    }
    None
}

/// Enforce the optional gateway shared-secret.
pub fn check_auth(state: &AppState, presented: Option<&str>) -> Result<(), GwError> {
    match &state.gw.server.api_key {
        None => Ok(()),
        Some(expected) => match presented {
            Some(p) if p == expected => Ok(()),
            _ => Err(GwError::unauthorized("invalid or missing gateway API key")),
        },
    }
}
