//! Anthropic `/v1/messages` egress: canonical request -> Anthropic body, and
//! Anthropic SSE -> canonical events.

use crate::canonical::{Block, ChatRequest, Event, Role, StopReason, ToolChoice};
use crate::config::Backend;
use crate::error::GwError;
use eventsource_stream::Eventsource;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::HashMap;

pub async fn open(
    http: &reqwest::Client,
    backend: &Backend,
    client_key: Option<&str>,
    req: &ChatRequest,
) -> Result<BoxStream<'static, Result<Event, GwError>>, GwError> {
    let body = build_body(req);
    let url = format!("{}/v1/messages", backend.base_url);
    let key = backend.api_key.as_deref().or(client_key);

    let mut rb = http
        .post(&url)
        .header("anthropic-version", "2023-06-01")
        .json(&body);
    if let Some(k) = key {
        rb = rb.header("x-api-key", k);
    }

    let resp = rb.send().await.map_err(|e| {
        GwError::upstream(format!("anthropic backend request to {url} failed: {e}"))
    })?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(GwError::upstream_status(
            status,
            format!(
                "anthropic backend returned {status}: {}",
                super::truncate(text)
            ),
        ));
    }

    let mut events = resp.bytes_stream().eventsource();

    let out = async_stream::stream! {
        // Per-block bookkeeping for the upstream's content blocks.
        let mut is_tool: HashMap<usize, bool> = HashMap::new();
        let mut input_tokens: u32 = 0;
        let mut output_tokens: u32 = 0;
        let mut stop = StopReason::Stop;
        let mut saw_done = false;

        while let Some(item) = events.next().await {
            let ev = match item {
                Ok(ev) => ev,
                Err(e) => {
                    yield Err::<Event, GwError>(GwError::upstream(format!("anthropic stream error: {e}")));
                    return;
                }
            };
            let data: Value = match serde_json::from_str(&ev.data) {
                Ok(v) => v,
                Err(_) => continue, // ignore non-JSON frames (e.g. pings)
            };

            match ev.event.as_str() {
                "message_start" => {
                    let msg = data.get("message").cloned().unwrap_or(Value::Null);
                    let id = str_at(&msg, "id").unwrap_or_else(|| crate::util::gen_id("msg"));
                    let model = str_at(&msg, "model").unwrap_or_default();
                    input_tokens = u32_at(&msg, &["usage", "input_tokens"]);
                    yield Ok::<Event, GwError>(Event::Start { id, model });
                    yield Ok(Event::Usage { input_tokens, output_tokens: 0 });
                }
                "content_block_start" => {
                    let index = data.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let block = data.get("content_block").cloned().unwrap_or(Value::Null);
                    let btype = str_at(&block, "type").unwrap_or_default();
                    if btype == "tool_use" {
                        is_tool.insert(index, true);
                        let id = str_at(&block, "id").unwrap_or_else(|| crate::util::gen_id("toolu"));
                        let name = str_at(&block, "name").unwrap_or_default();
                        yield Ok(Event::ToolStart { index, id, name });
                    } else {
                        is_tool.insert(index, false);
                    }
                }
                "content_block_delta" => {
                    let index = data.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let delta = data.get("delta").cloned().unwrap_or(Value::Null);
                    match str_at(&delta, "type").as_deref() {
                        Some("text_delta") => {
                            if let Some(t) = str_at(&delta, "text") {
                                yield Ok(Event::TextDelta(t));
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(j) = str_at(&delta, "partial_json") {
                                yield Ok(Event::ToolArgsDelta { index, json: j });
                            }
                        }
                        _ => {}
                    }
                }
                "content_block_stop" => {
                    let index = data.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    if *is_tool.get(&index).unwrap_or(&false) {
                        yield Ok(Event::ToolStop { index });
                    }
                }
                "message_delta" => {
                    if let Some(sr) = data.pointer("/delta/stop_reason").and_then(|v| v.as_str()) {
                        stop = map_stop(sr);
                    }
                    let o = u32_at(&data, &["usage", "output_tokens"]);
                    if o > 0 {
                        output_tokens = o;
                    }
                }
                "message_stop" => {
                    saw_done = true;
                    yield Ok(Event::Usage { input_tokens, output_tokens });
                    yield Ok(Event::Done { stop });
                }
                "error" => {
                    let msg = data
                        .pointer("/error/message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown upstream error");
                    yield Err(GwError::upstream(format!("anthropic upstream error: {msg}")));
                    return;
                }
                _ => {} // ping, etc.
            }
        }

        if !saw_done {
            // Upstream closed without message_stop; still terminate cleanly.
            yield Ok(Event::Usage { input_tokens, output_tokens });
            yield Ok(Event::Done { stop });
        }
    };

    Ok(Box::pin(out))
}

fn build_body(req: &ChatRequest) -> Value {
    let (system, messages) = to_messages(req);

    let mut body = json!({
        "model": req.model,
        "max_tokens": req.max_tokens.unwrap_or(4096),
        "stream": true,
        "messages": messages,
    });
    let obj = body.as_object_mut().expect("object");

    if let Some(s) = system {
        obj.insert("system".into(), json!(s));
    }
    if let Some(t) = req.temperature {
        obj.insert("temperature".into(), json!(t));
    }
    if let Some(p) = req.top_p {
        obj.insert("top_p".into(), json!(p));
    }
    if !req.stop.is_empty() {
        obj.insert("stop_sequences".into(), json!(req.stop));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                let mut v = json!({ "name": t.name, "input_schema": t.schema });
                if let Some(d) = &t.description {
                    v.as_object_mut()
                        .unwrap()
                        .insert("description".into(), json!(d));
                }
                v
            })
            .collect();
        obj.insert("tools".into(), json!(tools));
        obj.insert("tool_choice".into(), tool_choice(&req.tool_choice));
    }

    body
}

fn tool_choice(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => json!({"type": "auto"}),
        ToolChoice::None => json!({"type": "none"}),
        ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::Tool(name) => json!({"type": "tool", "name": name}),
    }
}

/// Convert canonical messages to Anthropic's (system, messages) shape, folding
/// system-role turns into `system` and merging adjacent same-role messages.
fn to_messages(req: &ChatRequest) -> (Option<String>, Vec<Value>) {
    let mut system = req.system.clone();
    let mut out: Vec<(String, Vec<Value>)> = Vec::new();

    for m in &req.messages {
        let role = match m.role {
            Role::System => {
                let text = join_text(&m.content);
                system = Some(match system.take() {
                    Some(s) if !s.is_empty() => format!("{s}\n{text}"),
                    _ => text,
                });
                continue;
            }
            Role::Assistant => "assistant",
            Role::User | Role::Tool => "user",
        }
        .to_string();

        let blocks: Vec<Value> = m.content.iter().map(block_to_value).collect();
        if blocks.is_empty() {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.0 == role {
                last.1.extend(blocks);
                continue;
            }
        }
        out.push((role, blocks));
    }

    let arr = out
        .into_iter()
        .map(|(r, b)| json!({"role": r, "content": b}))
        .collect();
    (system, arr)
}

fn block_to_value(b: &Block) -> Value {
    match b {
        Block::Text(t) => json!({"type": "text", "text": t}),
        Block::Image { media_type, data } => json!({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data}
        }),
        Block::ToolUse { id, name, input } => json!({
            "type": "tool_use", "id": id, "name": name, "input": input
        }),
        Block::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => json!({
            "type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": is_error
        }),
    }
}

fn join_text(blocks: &[Block]) -> String {
    blocks
        .iter()
        .filter_map(|b| match b {
            Block::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn map_stop(s: &str) -> StopReason {
    match s {
        "max_tokens" => StopReason::Length,
        "tool_use" => StopReason::ToolUse,
        _ => StopReason::Stop,
    }
}

fn str_at(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(|x| x.as_str()).map(String::from)
}

fn u32_at(v: &Value, path: &[&str]) -> u32 {
    let mut cur = v;
    for k in path {
        match cur.get(k) {
            Some(next) => cur = next,
            None => return 0,
        }
    }
    cur.as_u64().unwrap_or(0) as u32
}
