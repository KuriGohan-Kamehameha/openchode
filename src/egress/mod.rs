//! Egress: take a canonical [`ChatRequest`], call the chosen backend upstream,
//! and return a canonical [`Event`] stream. We always request streaming from
//! the upstream (a single code path); non-streaming clients are served by
//! folding the event stream via [`crate::canonical::collect`].

pub mod anthropic;
pub mod openai_chat;

use crate::canonical::{ChatRequest, Event};
use crate::config::{Backend, Wire};
use crate::error::GwError;
use futures::stream::BoxStream;

/// Open an upstream stream for `req` against `backend`. `client_key` is the
/// credential the client presented to the gateway, used as a fallback when the
/// backend has no configured key (cloud-passthrough mode).
pub async fn open(
    http: &reqwest::Client,
    backend: &Backend,
    client_key: Option<&str>,
    req: &ChatRequest,
) -> Result<BoxStream<'static, Result<Event, GwError>>, GwError> {
    match backend.wire {
        Wire::Anthropic => anthropic::open(http, backend, client_key, req).await,
        Wire::Openai => openai_chat::open(http, backend, client_key, req).await,
    }
}

/// Trim an upstream error body so we don't echo a megabyte into our error JSON.
/// The body is untrusted: `String::truncate` panics if the cut lands mid-codepoint,
/// so we back the cut off to the nearest char boundary first.
pub(crate) fn truncate(mut s: String) -> String {
    const MAX: usize = 600;
    if s.len() > MAX {
        let mut end = MAX;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
        s.push('…');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::truncate;

    #[test]
    fn truncate_never_panics_on_multibyte_boundary() {
        // A 3-byte char ('€') straddling the 600-byte cut would panic String::truncate.
        let s = format!("{}€tail", "a".repeat(599));
        let out = truncate(s);
        assert!(out.ends_with('…'));
        assert!(out.len() <= 600 + '…'.len_utf8());
        // Short strings pass through unchanged.
        assert_eq!(truncate("ok".into()), "ok");
    }
}
