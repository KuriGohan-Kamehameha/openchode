//! OpenAI `/v1/chat/completions` ingress — used by opencode's openai-compatible
//! provider and by Codex configured with `wire_api = "chat"`.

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

// --- request parsing -------------------------------------------------------

fn parse(v: Value) -> Result<ChatRequest, GwError> {
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .ok_or_else(|| GwError::bad_request("missing `model`"))?
        .to_string();

    let mut system: Option<String> = None;
    let mut messages = Vec::new();

    if let Some(arr) = v.get("messages").and_then(|m| m.as_array()) {
        for m in arr {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            match role {
                "system" | "developer" => {
                    let text = content_to_text(m.get("content"));
                    system = Some(match system.take() {
                        Some(s) if !s.is_empty() => format!("{s}\n{text}"),
                        _ => text,
                    });
                }
                "tool" => {
                    let tool_use_id = m
                        .get("tool_call_id")
                        .and_then(|i| i.as_str())
                        .unwrap_or("")
                        .to_string();
                    messages.push(Message {
                        role: Role::Tool,
                        content: vec![Block::ToolResult {
                            tool_use_id,
                            content: content_to_text(m.get("content")),
                            is_error: false,
                        }],
                    });
                }
                "assistant" => {
                    let mut content = Vec::new();
                    let text = content_to_text(m.get("content"));
                    if !text.is_empty() {
                        content.push(Block::Text(text));
                    }
                    if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_array()) {
                        for c in calls {
                            let id = c
                                .get("id")
                                .and_then(|i| i.as_str())
                                .unwrap_or("")
                                .to_string();
                            let name = c
                                .pointer("/function/name")
                                .and_then(|n| n.as_str())
                                .unwrap_or("")
                                .to_string();
                            let args = c
                                .pointer("/function/arguments")
                                .and_then(|a| a.as_str())
                                .unwrap_or("{}");
                            let input = serde_json::from_str(args).unwrap_or(json!({}));
                            content.push(Block::ToolUse { id, name, input });
                        }
                    }
                    messages.push(Message {
                        role: Role::Assistant,
                        content,
                    });
                }
                _ => {
                    messages.push(Message {
                        role: Role::User,
                        content: parse_user_content(m.get("content")),
                    });
                }
            }
        }
    }

    let tools = v
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    let f = t.get("function")?;
                    let name = f.get("name").and_then(|n| n.as_str())?.to_string();
                    Some(Tool {
                        name,
                        description: f
                            .get("description")
                            .and_then(|d| d.as_str())
                            .map(String::from),
                        schema: f
                            .get("parameters")
                            .cloned()
                            .unwrap_or(json!({"type": "object"})),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let tool_choice = parse_tool_choice(v.get("tool_choice"));

    let stop = match v.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect(),
        _ => Vec::new(),
    };

    let max_tokens = v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .and_then(|m| m.as_u64())
        .map(|m| m as u32);

    Ok(ChatRequest {
        model,
        system,
        messages,
        tools,
        tool_choice,
        max_tokens,
        temperature: v
            .get("temperature")
            .and_then(|t| t.as_f64())
            .map(|t| t as f32),
        top_p: v.get("top_p").and_then(|t| t.as_f64()).map(|t| t as f32),
        stop,
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
    })
}

fn parse_tool_choice(tc: Option<&Value>) -> ToolChoice {
    match tc {
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(Value::Object(_)) => tc
            .and_then(|v| v.pointer("/function/name"))
            .and_then(|n| n.as_str())
            .map(|n| ToolChoice::Tool(n.to_string()))
            .unwrap_or(ToolChoice::Auto),
        _ => ToolChoice::Auto,
    }
}

/// Collapse an OpenAI `content` field (string or array of parts) to plain text.
fn content_to_text(c: Option<&Value>) -> String {
    match c {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()).map(String::from))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn parse_user_content(c: Option<&Value>) -> Vec<Block> {
    match c {
        Some(Value::String(s)) => vec![Block::Text(s.clone())],
        Some(Value::Array(arr)) => {
            let mut blocks = Vec::new();
            for p in arr {
                match p.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                            blocks.push(Block::Text(t.to_string()));
                        }
                    }
                    Some("image_url") => {
                        if let Some(url) = p.pointer("/image_url/url").and_then(|u| u.as_str()) {
                            if let Some((media_type, data)) = parse_data_uri(url) {
                                blocks.push(Block::Image { media_type, data });
                            }
                        }
                    }
                    _ => {}
                }
            }
            blocks
        }
        _ => Vec::new(),
    }
}

fn parse_data_uri(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media_type = meta.split(';').next().unwrap_or("image/png").to_string();
    Some((media_type, data.to_string()))
}

// --- response rendering ----------------------------------------------------

fn finish_str(s: StopReason) -> &'static str {
    match s {
        StopReason::Stop => "stop",
        StopReason::Length => "length",
        StopReason::ToolUse => "tool_calls",
    }
}

fn render_json(c: Completion, model: String) -> Response {
    let id = if c.id.is_empty() {
        crate::util::gen_id("chatcmpl")
    } else {
        c.id
    };
    let mut message = serde_json::Map::new();
    message.insert("role".into(), json!("assistant"));
    if c.tool_calls.is_empty() {
        message.insert("content".into(), json!(c.text));
    } else {
        message.insert(
            "content".into(),
            if c.text.is_empty() {
                Value::Null
            } else {
                json!(c.text)
            },
        );
        let calls: Vec<Value> = c
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                })
            })
            .collect();
        message.insert("tool_calls".into(), json!(calls));
    }

    let body = json!({
        "id": id,
        "object": "chat.completion",
        "created": crate::util::unix_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_str(c.stop.unwrap_or(StopReason::Stop)),
            "logprobs": Value::Null,
        }],
        "usage": {
            "prompt_tokens": c.input_tokens,
            "completion_tokens": c.output_tokens,
            "total_tokens": c.input_tokens + c.output_tokens,
        },
    });
    Json(body).into_response()
}

fn data_frame(v: Value) -> SseEvent {
    SseEvent::default().data(v.to_string())
}

fn chunk(id: &str, created: u64, model: &str, delta: Value, finish: Value) -> Value {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
    })
}

fn render_sse(
    mut stream: futures::stream::BoxStream<'static, Result<Event, GwError>>,
    model: String,
) -> Response {
    let id = crate::util::gen_id("chatcmpl");
    let created = crate::util::unix_secs();

    let out = async_stream::stream! {
        let mut started = false;
        let mut tool_map: HashMap<usize, usize> = HashMap::new();
        let mut next_tool: usize = 0;
        let mut input_tokens: u32 = 0;
        let mut output_tokens: u32 = 0;

        while let Some(item) = stream.next().await {
            match item {
                Err(e) => {
                    yield Ok::<SseEvent, std::convert::Infallible>(data_frame(json!({
                        "error": {"message": e.message, "type": e.kind, "code": Value::Null}
                    })));
                    return;
                }
                Ok(Event::Start { .. }) => {
                    if !started {
                        started = true;
                        yield Ok(data_frame(chunk(&id, created, &model,json!({"role": "assistant", "content": ""}), Value::Null)));
                    }
                }
                Ok(Event::TextDelta(t)) => {
                    if !started {
                        started = true;
                        yield Ok(data_frame(chunk(&id, created, &model,json!({"role": "assistant", "content": ""}), Value::Null)));
                    }
                    yield Ok(data_frame(chunk(&id, created, &model,json!({"content": t}), Value::Null)));
                }
                Ok(Event::ToolStart { index, id: cid, name }) => {
                    if !started {
                        started = true;
                        yield Ok(data_frame(chunk(&id, created, &model,json!({"role": "assistant", "content": ""}), Value::Null)));
                    }
                    let tidx = next_tool; next_tool += 1;
                    tool_map.insert(index, tidx);
                    yield Ok(data_frame(chunk(&id, created, &model,json!({"tool_calls": [{
                        "index": tidx, "id": cid, "type": "function",
                        "function": {"name": name, "arguments": ""}
                    }]}), Value::Null)));
                }
                Ok(Event::ToolArgsDelta { index, json: j }) => {
                    if let Some(&tidx) = tool_map.get(&index) {
                        yield Ok(data_frame(chunk(&id, created, &model,json!({"tool_calls": [{
                            "index": tidx, "function": {"arguments": j}
                        }]}), Value::Null)));
                    }
                }
                Ok(Event::ToolStop { .. }) => {}
                Ok(Event::Usage { input_tokens: i, output_tokens: o }) => {
                    input_tokens = i;
                    if o > 0 { output_tokens = o; }
                }
                Ok(Event::Done { stop: s }) => {
                    yield Ok(data_frame(chunk(&id, created, &model,json!({}), json!(finish_str(s)))));
                    yield Ok(data_frame(json!({
                        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                            "total_tokens": input_tokens + output_tokens
                        }
                    })));
                    break;
                }
            }
        }

        yield Ok(SseEvent::default().data("[DONE]"));
    };

    Sse::new(out)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn error_response(e: &GwError) -> Response {
    let body = json!({
        "error": {"message": e.message, "type": e.kind, "code": Value::Null}
    });
    (e.status, Json(body)).into_response()
}
