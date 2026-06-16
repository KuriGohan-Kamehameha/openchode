//! OpenAI `/v1/responses` ingress — the endpoint the modern Codex CLI calls
//! (`wire_api = "responses"`). This is the most elaborate renderer: the
//! Responses streaming protocol is a sequence of typed `response.*` events with
//! per-item bookkeeping.

use crate::canonical::{
    collect, Block, ChatRequest, Completion, Event, Message, Role, Tool, ToolChoice,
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

    let mut system = v
        .get("instructions")
        .and_then(|i| i.as_str())
        .map(String::from);
    let mut messages = Vec::new();

    match v.get("input") {
        Some(Value::String(s)) => {
            messages.push(Message {
                role: Role::User,
                content: vec![Block::Text(s.clone())],
            });
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                match item.get("type").and_then(|t| t.as_str()) {
                    Some("message") | None => {
                        let role = match item.get("role").and_then(|r| r.as_str()) {
                            Some("assistant") => Role::Assistant,
                            Some("system") | Some("developer") => Role::System,
                            _ => Role::User,
                        };
                        let content = parse_message_content(item.get("content"));
                        if role == Role::System {
                            let text = content
                                .iter()
                                .filter_map(|b| match b {
                                    Block::Text(t) => Some(t.as_str()),
                                    _ => None,
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            system = Some(match system.take() {
                                Some(s) if !s.is_empty() => format!("{s}\n{text}"),
                                _ => text,
                            });
                        } else {
                            messages.push(Message { role, content });
                        }
                    }
                    Some("function_call") => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|i| i.as_str())
                            .unwrap_or("")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("")
                            .to_string();
                        let args = item
                            .get("arguments")
                            .and_then(|a| a.as_str())
                            .unwrap_or("{}");
                        let input = serde_json::from_str(args).unwrap_or(json!({}));
                        messages.push(Message {
                            role: Role::Assistant,
                            content: vec![Block::ToolUse {
                                id: call_id,
                                name,
                                input,
                            }],
                        });
                    }
                    Some("function_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|i| i.as_str())
                            .unwrap_or("")
                            .to_string();
                        let content = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        messages.push(Message {
                            role: Role::Tool,
                            content: vec![Block::ToolResult {
                                tool_use_id: call_id,
                                content,
                                is_error: false,
                            }],
                        });
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }

    let tools = v
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    // Responses flattens function tools: {type, name, description, parameters}
                    if t.get("type").and_then(|x| x.as_str()) != Some("function") {
                        return None;
                    }
                    let name = t.get("name").and_then(|n| n.as_str())?.to_string();
                    Some(Tool {
                        name,
                        description: t
                            .get("description")
                            .and_then(|d| d.as_str())
                            .map(String::from),
                        schema: t
                            .get("parameters")
                            .cloned()
                            .unwrap_or(json!({"type": "object"})),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let tool_choice = match v.get("tool_choice") {
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(obj @ Value::Object(_)) => obj
            .get("name")
            .and_then(|n| n.as_str())
            .map(|n| ToolChoice::Tool(n.to_string()))
            .unwrap_or(ToolChoice::Auto),
        _ => ToolChoice::Auto,
    };

    Ok(ChatRequest {
        model,
        system,
        messages,
        tools,
        tool_choice,
        max_tokens: v
            .get("max_output_tokens")
            .and_then(|m| m.as_u64())
            .map(|m| m as u32),
        temperature: v
            .get("temperature")
            .and_then(|t| t.as_f64())
            .map(|t| t as f32),
        top_p: v.get("top_p").and_then(|t| t.as_f64()).map(|t| t as f32),
        stop: Vec::new(),
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
    })
}

fn parse_message_content(c: Option<&Value>) -> Vec<Block> {
    match c {
        Some(Value::String(s)) => vec![Block::Text(s.clone())],
        Some(Value::Array(arr)) => {
            let mut blocks = Vec::new();
            for p in arr {
                match p.get("type").and_then(|t| t.as_str()) {
                    Some("input_text") | Some("output_text") | Some("text") => {
                        if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                            blocks.push(Block::Text(t.to_string()));
                        }
                    }
                    Some("input_image") => {
                        // image_url may be a bare string or {url: "..."}
                        let url = p.get("image_url").and_then(|u| {
                            u.as_str()
                                .map(String::from)
                                .or_else(|| u.get("url").and_then(|x| x.as_str()).map(String::from))
                        });
                        if let Some(url) = url {
                            if let Some((media_type, data)) = parse_data_uri(&url) {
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

fn resp_obj(
    id: &str,
    created: u64,
    model: &str,
    status: &str,
    output: Value,
    usage: Value,
) -> Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output,
        "error": Value::Null,
        "incomplete_details": Value::Null,
        "usage": usage,
    })
}

fn render_json(c: Completion, model: String) -> Response {
    let id = if c.id.is_empty() {
        crate::util::gen_id("resp")
    } else {
        c.id
    };
    let mut output = Vec::new();
    if !c.text.is_empty() {
        output.push(json!({
            "type": "message",
            "id": crate::util::gen_id("msg"),
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": c.text, "annotations": []}],
        }));
    }
    for tc in &c.tool_calls {
        output.push(json!({
            "type": "function_call",
            "id": crate::util::gen_id("fc"),
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments,
            "status": "completed",
        }));
    }
    let usage = json!({
        "input_tokens": c.input_tokens,
        "output_tokens": c.output_tokens,
        "total_tokens": c.input_tokens + c.output_tokens,
    });
    let body = resp_obj(
        &id,
        crate::util::unix_secs(),
        &model,
        "completed",
        json!(output),
        usage,
    );
    Json(body).into_response()
}

fn frame(name: &str, v: Value) -> SseEvent {
    SseEvent::default().event(name).data(v.to_string())
}

struct ToolItem {
    output_index: usize,
    fc_id: String,
    call_id: String,
    name: String,
    args: String,
    closed: bool,
}

fn render_sse(
    mut stream: futures::stream::BoxStream<'static, Result<Event, GwError>>,
    model: String,
) -> Response {
    let resp_id = crate::util::gen_id("resp");
    let created = crate::util::unix_secs();

    let out = async_stream::stream! {
        let mut output_index: usize = 0;
        let mut items: Vec<Value> = Vec::new();
        // open message item: (output_index, msg_id, accumulated_text)
        let mut msg: Option<(usize, String, String)> = None;
        let mut tools: HashMap<usize, ToolItem> = HashMap::new();
        let mut tool_order: Vec<usize> = Vec::new();
        let mut cur_tool: Option<usize> = None;
        let mut input_tokens: u32 = 0;
        let mut output_tokens: u32 = 0;

        // response.created + response.in_progress
        let base = resp_obj(&resp_id, created, &model, "in_progress", json!([]), Value::Null);
        yield Ok::<SseEvent, std::convert::Infallible>(frame("response.created", json!({
            "type": "response.created", "response": base.clone()
        })));
        yield Ok(frame("response.in_progress", json!({
            "type": "response.in_progress", "response": base
        })));

        macro_rules! close_msg { () => {
            if let Some((oi, id, text)) = msg.take() {
                yield Ok(frame("response.output_text.done", json!({
                    "type": "response.output_text.done", "item_id": id, "output_index": oi,
                    "content_index": 0, "text": text
                })));
                yield Ok(frame("response.content_part.done", json!({
                    "type": "response.content_part.done", "item_id": id, "output_index": oi,
                    "content_index": 0, "part": {"type": "output_text", "text": text, "annotations": []}
                })));
                let item = json!({
                    "type": "message", "id": id, "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]
                });
                yield Ok(frame("response.output_item.done", json!({
                    "type": "response.output_item.done", "output_index": oi, "item": item.clone()
                })));
                items.push(item);
            }
        };}

        macro_rules! close_tool { ($idx:expr) => {{
            // Extract owned values and drop the &mut borrow before any yield.
            let info = tools.get_mut(&$idx).and_then(|t| {
                if t.closed {
                    None
                } else {
                    t.closed = true;
                    Some((t.fc_id.clone(), t.call_id.clone(), t.name.clone(), t.args.clone(), t.output_index))
                }
            });
            if let Some((fc_id, call_id, name, args, oi)) = info {
                yield Ok(frame("response.function_call_arguments.done", json!({
                    "type": "response.function_call_arguments.done", "item_id": fc_id,
                    "output_index": oi, "arguments": args
                })));
                let item = json!({
                    "type": "function_call", "id": fc_id, "call_id": call_id,
                    "name": name, "arguments": args, "status": "completed"
                });
                yield Ok(frame("response.output_item.done", json!({
                    "type": "response.output_item.done", "output_index": oi, "item": item.clone()
                })));
                items.push(item);
            }
        }};}

        while let Some(ev) = stream.next().await {
            match ev {
                Err(e) => {
                    yield Ok(frame("response.failed", json!({
                        "type": "response.failed",
                        "response": {"id": resp_id, "status": "failed",
                                     "error": {"code": e.kind, "message": e.message}}
                    })));
                    return;
                }
                Ok(Event::Start { .. }) => {}
                Ok(Event::Usage { input_tokens: i, output_tokens: o }) => {
                    input_tokens = i;
                    if o > 0 { output_tokens = o; }
                }
                Ok(Event::TextDelta(t)) => {
                    if msg.is_none() {
                        let oi = output_index; output_index += 1;
                        let id = crate::util::gen_id("msg");
                        yield Ok(frame("response.output_item.added", json!({
                            "type": "response.output_item.added", "output_index": oi,
                            "item": {"type": "message", "id": id, "status": "in_progress",
                                     "role": "assistant", "content": []}
                        })));
                        yield Ok(frame("response.content_part.added", json!({
                            "type": "response.content_part.added", "item_id": id, "output_index": oi,
                            "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}
                        })));
                        msg = Some((oi, id, String::new()));
                    }
                    // Accumulate and drop the &mut borrow before yielding.
                    let (oi, id) = {
                        let m = msg.as_mut().unwrap();
                        m.2.push_str(&t);
                        (m.0, m.1.clone())
                    };
                    yield Ok(frame("response.output_text.delta", json!({
                        "type": "response.output_text.delta", "item_id": id, "output_index": oi,
                        "content_index": 0, "delta": t
                    })));
                }
                Ok(Event::ToolStart { index, id: cid, name }) => {
                    close_msg!();
                    if let Some(prev) = cur_tool.take() { close_tool!(prev); }
                    let oi = output_index; output_index += 1;
                    let fc_id = crate::util::gen_id("fc");
                    yield Ok(frame("response.output_item.added", json!({
                        "type": "response.output_item.added", "output_index": oi,
                        "item": {"type": "function_call", "id": fc_id, "call_id": cid,
                                 "name": name, "arguments": "", "status": "in_progress"}
                    })));
                    tools.insert(index, ToolItem {
                        output_index: oi, fc_id, call_id: cid, name, args: String::new(), closed: false,
                    });
                    tool_order.push(index);
                    cur_tool = Some(index);
                }
                Ok(Event::ToolArgsDelta { index, json: j }) => {
                    let info = tools.get_mut(&index).map(|t| {
                        t.args.push_str(&j);
                        (t.fc_id.clone(), t.output_index)
                    });
                    if let Some((fc_id, oi)) = info {
                        yield Ok(frame("response.function_call_arguments.delta", json!({
                            "type": "response.function_call_arguments.delta", "item_id": fc_id,
                            "output_index": oi, "delta": j
                        })));
                    }
                }
                Ok(Event::ToolStop { index }) => {
                    if cur_tool == Some(index) { cur_tool = None; }
                    close_tool!(index);
                }
                Ok(Event::Done { .. }) => {
                    close_msg!();
                    let order = tool_order.clone();
                    for idx in order { close_tool!(idx); }

                    let usage = json!({
                        "input_tokens": input_tokens, "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens
                    });
                    let response = resp_obj(&resp_id, created, &model, "completed", json!(items), usage);
                    yield Ok(frame("response.completed", json!({
                        "type": "response.completed", "response": response
                    })));
                    return;
                }
            }
        }

        // Abnormal end without Done: flush what we have.
        close_msg!();
        let order = tool_order.clone();
        for idx in order { close_tool!(idx); }
        let usage = json!({
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens
        });
        let response = resp_obj(&resp_id, created, &model, "completed", json!(items), usage);
        yield Ok(frame("response.completed", json!({
            "type": "response.completed", "response": response
        })));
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
