//! A single error type carried through routing and egress. Each ingress knows
//! how to render it in its own wire format (Anthropic vs OpenAI error shapes).

use axum::http::StatusCode;

#[derive(Debug, Clone)]
pub struct GwError {
    pub status: StatusCode,
    /// Coarse machine-readable class, reused in both Anthropic and OpenAI error
    /// envelopes (e.g. "invalid_request_error", "api_error").
    pub kind: &'static str,
    pub message: String,
}

impl GwError {
    pub fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
        }
    }

    /// 400 — the client sent us something we can't parse/route.
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    /// 401 — gateway auth failed.
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, "authentication_error", message)
    }

    /// 502 — the upstream backend failed or returned garbage.
    pub fn upstream(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, "api_error", message)
    }

    /// Carry an upstream HTTP status through verbatim where we can.
    pub fn upstream_status(status: StatusCode, message: impl Into<String>) -> Self {
        Self::new(status, "api_error", message)
    }
}

impl std::fmt::Display for GwError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.status, self.kind, self.message)
    }
}

impl std::error::Error for GwError {}
