//! Anthropic `/v1/messages` ingress — the endpoint Claude Code calls.

use crate::canonical::{
    collect, Block, ChatRequest, Completion, Event, Message, Role, StopReason, Tool, ToolChoice,
};
use crate::error::GwError;
use crate::ingress::{check_auth, client_key, run};
use crate::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::HashMap;

pub async fn handle(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let key = client_key(&headers);
    if let Err(e) = check_auth(&state, key.as_deref()) {
        return error_response(&e);
    }
    let value: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return error_response(&GwError::bad_request(format!("invalid JSON body: {e}"))),
    };
    let req = match parse(value) {
        Ok(r) => r,
        Err(e) => return error_response(&e),
    };

    let want_stream = req.stream;
    let model = req.model.clone();

    match run(&state, key.as_deref(), req).await {
        Err(e) => error_response(&e),
        Ok(stream) => {
            if want_stream {
                render_sse(stream, model)
            } else {
                match collect(stream).await {
                    Ok(c) => render_json(c, model),
                    Err(e) => error_response(&e),
                }
            }
        }
    }
}

/// `POST /v1/messages/count_tokens` — Claude Code calls this for context
/// budgeting. We return a rough char/4 estimate rather than proxying upstream.
pub async fn count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let key = client_key(&headers);
    if let Err(e) = check_auth(&state, key.as_deref()) {
        return error_response(&e);
    }
    let value: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let req = parse(value).unwrap_or_default();
    let mut chars = req.system.as_ref().map(|s| s.len()).unwrap_or(0);
    for m in &req.messages {
        for b in &m.content {
            match b {
                Block::Text(t) => chars += t.len(),
                Block::ToolResult { content, .. } => chars += content.len(),
                Block::ToolUse { input, .. } => chars += input.to_string().len(),
                Block::Image { .. } => chars += 1500, // nominal
            }
        }
    }
    let estimate = (chars / 4).max(1);
    Json(json!({ "input_tokens": estimate })).into_response()
}

// --- request parsing -------------------------------------------------------

fn parse(v: Value) -> Result<ChatRequest, GwError> {
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .ok_or_else(|| GwError::bad_request("missing `model`"))?
        .to_string();

    let system = match v.get("system") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(arr)) => Some(
            arr.iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        _ => None,
    };

    let mut messages = Vec::new();
    if let Some(arr) = v.get("messages").and_then(|m| m.as_array()) {
        for m in arr {
            let role = match m.get("role").and_then(|r| r.as_str()) {
                Some("assistant") => Role::Assistant,
                Some("system") => Role::System,
                _ => Role::User,
            };
            let content = parse_content(m.get("content"));
            messages.push(Message { role, content });
        }
    }

    let tools = v
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    let name = t.get("name").and_then(|n| n.as_str())?.to_string();
                    Some(Tool {
                        name,
                        description: t
                            .get("description")
                            .and_then(|d| d.as_str())
                            .map(String::from),
                        schema: t
                            .get("input_schema")
                            .cloned()
                            .unwrap_or(json!({"type": "object"})),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let tool_choice = match v.get("tool_choice") {
        Some(tc) => match tc.get("type").and_then(|t| t.as_str()) {
            Some("any") => ToolChoice::Required,
            Some("none") => ToolChoice::None,
            Some("tool") => tc
                .get("name")
                .and_then(|n| n.as_str())
                .map(|n| ToolChoice::Tool(n.to_string()))
                .unwrap_or(ToolChoice::Auto),
            _ => ToolChoice::Auto,
        },
        None => ToolChoice::Auto,
    };

    let stop = match v.get("stop_sequences") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect(),
        _ => Vec::new(),
    };

    Ok(ChatRequest {
        model,
        system,
        messages,
        tools,
        tool_choice,
        max_tokens: v
            .get("max_tokens")
            .and_then(|m| m.as_u64())
            .map(|m| m as u32),
        temperature: v
            .get("temperature")
            .and_then(|t| t.as_f64())
            .map(|t| t as f32),
        top_p: v.get("top_p").and_then(|t| t.as_f64()).map(|t| t as f32),
        stop,
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
    })
}

fn parse_content(c: Option<&Value>) -> Vec<Block> {
    match c {
        Some(Value::String(s)) => vec![Block::Text(s.clone())],
        Some(Value::Array(arr)) => arr.iter().filter_map(parse_block).collect(),
        _ => Vec::new(),
    }
}

fn parse_block(b: &Value) -> Option<Block> {
    match b.get("type").and_then(|t| t.as_str())? {
        "text" => Some(Block::Text(
            b.get("text")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_string(),
        )),
        "image" => {
            let src = b.get("source")?;
            Some(Block::Image {
                media_type: src
                    .get("media_type")
                    .and_then(|m| m.as_str())
                    .unwrap_or("image/png")
                    .to_string(),
                data: src
                    .get("data")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string(),
            })
        }
        "tool_use" => Some(Block::ToolUse {
            id: b
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or("")
                .to_string(),
            name: b
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_string(),
            input: b.get("input").cloned().unwrap_or(json!({})),
        }),
        "tool_result" => Some(Block::ToolResult {
            tool_use_id: b
                .get("tool_use_id")
                .and_then(|i| i.as_str())
                .unwrap_or("")
                .to_string(),
            content: stringify_tool_result(b.get("content")),
            is_error: b.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false),
        }),
        _ => None,
    }
}

fn stringify_tool_result(c: Option<&Value>) -> String {
    match c {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|b| match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => b.get("text").and_then(|t| t.as_str()).map(String::from),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

// --- response rendering ----------------------------------------------------

fn stop_str(s: StopReason) -> &'static str {
    match s {
        StopReason::Stop => "end_turn",
        StopReason::Length => "max_tokens",
        StopReason::ToolUse => "tool_use",
    }
}

fn render_json(c: Completion, model: String) -> Response {
    let mut content = Vec::new();
    if !c.text.is_empty() {
        content.push(json!({"type": "text", "text": c.text}));
    }
    for tc in &c.tool_calls {
        content.push(json!({
            "type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input_value()
        }));
    }
    let id = if c.id.is_empty() {
        crate::util::gen_id("msg")
    } else {
        c.id
    };
    let body = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_str(c.stop.unwrap_or(StopReason::Stop)),
        "stop_sequence": Value::Null,
        "usage": {"input_tokens": c.input_tokens, "output_tokens": c.output_tokens},
    });
    Json(body).into_response()
}

fn frame(name: &str, v: Value) -> SseEvent {
    SseEvent::default().event(name).data(v.to_string())
}

#[allow(unused_assignments)] // `started` is read on loop iterations; dead only in the final flush
fn render_sse(
    mut stream: futures::stream::BoxStream<'static, Result<Event, GwError>>,
    model: String,
) -> Response {
    let out = async_stream::stream! {
        let mut started = false;
        let mut ended = false;
        let mut msg_id = String::new();
        let mut input_tokens: u32 = 0;
        let mut output_tokens: u32 = 0;
        let mut next_block: usize = 0;
        let mut open: Option<usize> = None;
        let mut text_block: Option<usize> = None;
        let mut tool_map: HashMap<usize, usize> = HashMap::new();
        let mut stop = StopReason::Stop;

        macro_rules! start_if_needed {
            () => {
                if !started {
                    started = true;
                    if msg_id.is_empty() { msg_id = crate::util::gen_id("msg"); }
                    yield Ok::<SseEvent, std::convert::Infallible>(frame("message_start", json!({
                        "type": "message_start",
                        "message": {
                            "id": msg_id, "type": "message", "role": "assistant", "model": model,
                            "content": [], "stop_reason": Value::Null, "stop_sequence": Value::Null,
                            "usage": {"input_tokens": input_tokens, "output_tokens": 0}
                        }
                    })));
                }
            };
        }

        while let Some(item) = stream.next().await {
            match item {
                Err(e) => {
                    yield Ok(frame("error", json!({
                        "type": "error",
                        "error": {"type": e.kind, "message": e.message}
                    })));
                    ended = true;
                    break;
                }
                Ok(Event::Start { id, .. }) => { msg_id = id; }
                Ok(Event::Usage { input_tokens: i, output_tokens: o }) => {
                    input_tokens = i;
                    if o > 0 { output_tokens = o; }
                }
                Ok(Event::TextDelta(t)) => {
                    start_if_needed!();
                    if text_block.is_none() {
                        if let Some(b) = open.take() {
                            yield Ok(frame("content_block_stop", json!({"type": "content_block_stop", "index": b})));
                        }
                        let idx = next_block; next_block += 1;
                        text_block = Some(idx); open = Some(idx);
                        yield Ok(frame("content_block_start", json!({
                            "type": "content_block_start", "index": idx,
                            "content_block": {"type": "text", "text": ""}
                        })));
                    }
                    let idx = text_block.unwrap();
                    yield Ok(frame("content_block_delta", json!({
                        "type": "content_block_delta", "index": idx,
                        "delta": {"type": "text_delta", "text": t}
                    })));
                }
                Ok(Event::ToolStart { index, id, name }) => {
                    start_if_needed!();
                    if let Some(b) = open.take() {
                        if Some(b) == text_block { text_block = None; }
                        yield Ok(frame("content_block_stop", json!({"type": "content_block_stop", "index": b})));
                    }
                    let idx = next_block; next_block += 1;
                    tool_map.insert(index, idx);
                    open = Some(idx);
                    yield Ok(frame("content_block_start", json!({
                        "type": "content_block_start", "index": idx,
                        "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}
                    })));
                }
                Ok(Event::ToolArgsDelta { index, json: j }) => {
                    if let Some(&idx) = tool_map.get(&index) {
                        yield Ok(frame("content_block_delta", json!({
                            "type": "content_block_delta", "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": j}
                        })));
                    }
                }
                Ok(Event::ToolStop { index }) => {
                    if let Some(&idx) = tool_map.get(&index) {
                        if open == Some(idx) {
                            open = None;
                            yield Ok(frame("content_block_stop", json!({"type": "content_block_stop", "index": idx})));
                        }
                    }
                }
                Ok(Event::Done { stop: s }) => {
                    stop = s;
                    start_if_needed!();
                    if let Some(b) = open.take() {
                        yield Ok(frame("content_block_stop", json!({"type": "content_block_stop", "index": b})));
                    }
                    yield Ok(frame("message_delta", json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_str(stop), "stop_sequence": Value::Null},
                        "usage": {"output_tokens": output_tokens}
                    })));
                    yield Ok(frame("message_stop", json!({"type": "message_stop"})));
                    ended = true;
                    break;
                }
            }
        }

        if !ended {
            start_if_needed!();
            if let Some(b) = open.take() {
                yield Ok(frame("content_block_stop", json!({"type": "content_block_stop", "index": b})));
            }
            yield Ok(frame("message_delta", json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_str(stop), "stop_sequence": Value::Null},
                "usage": {"output_tokens": output_tokens}
            })));
            yield Ok(frame("message_stop", json!({"type": "message_stop"})));
        }
    };

    Sse::new(out)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn error_response(e: &GwError) -> Response {
    let body = json!({
        "type": "error",
        "error": {"type": e.kind, "message": e.message}
    });
    (e.status, Json(body)).into_response()
}
