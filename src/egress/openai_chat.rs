//! OpenAI `/v1/chat/completions` egress: canonical request -> OpenAI body, and
//! OpenAI SSE chunks -> canonical events. Also serves OpenAI-compatible local
//! servers (ollama, llama.cpp, vLLM).

use crate::canonical::{Block, ChatRequest, Event, Role, StopReason, ToolChoice};
use crate::config::Backend;
use crate::error::GwError;
use eventsource_stream::Eventsource;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeSet;

pub async fn open(
    http: &reqwest::Client,
    backend: &Backend,
    client_key: Option<&str>,
    req: &ChatRequest,
) -> Result<BoxStream<'static, Result<Event, GwError>>, GwError> {
    let body = build_body(req);
    let url = format!("{}/chat/completions", backend.base_url);
    let key = backend.api_key.as_deref().or(client_key);

    let mut rb = http.post(&url).json(&body);
    if let Some(k) = key {
        rb = rb.bearer_auth(k);
    }

    let resp = rb
        .send()
        .await
        .map_err(|e| GwError::upstream(format!("openai backend request to {url} failed: {e}")))?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(GwError::upstream_status(
            status,
            format!(
                "openai backend returned {status}: {}",
                super::truncate(text)
            ),
        ));
    }

    let mut chunks = resp.bytes_stream().eventsource();

    let out = async_stream::stream! {
        let mut started = false;
        let mut tool_indices: BTreeSet<usize> = BTreeSet::new();
        let mut input_tokens: u32 = 0;
        let mut output_tokens: u32 = 0;
        let mut stop = StopReason::Stop;
        let mut finished = false;

        while let Some(item) = chunks.next().await {
            let ev = match item {
                Ok(ev) => ev,
                Err(e) => {
                    yield Err::<Event, GwError>(GwError::upstream(format!("openai stream error: {e}")));
                    return;
                }
            };
            let data = ev.data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                break;
            }
            let chunk: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => continue,
            };

            if !started {
                let id = chunk.get("id").and_then(|v| v.as_str()).map(String::from)
                    .unwrap_or_else(|| crate::util::gen_id("chatcmpl"));
                let model = chunk.get("model").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                started = true;
                yield Ok::<Event, GwError>(Event::Start { id, model });
            }

            // usage may arrive on its own final chunk (stream_options.include_usage)
            if let Some(u) = chunk.get("usage").filter(|u| !u.is_null()) {
                input_tokens = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                output_tokens = u.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            }

            let choice = match chunk.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) {
                Some(c) => c,
                None => continue,
            };

            if let Some(delta) = choice.get("delta") {
                if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                    if !content.is_empty() {
                        yield Ok(Event::TextDelta(content.to_string()));
                    }
                }
                if let Some(calls) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for call in calls {
                        let index = call.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        if !tool_indices.contains(&index) {
                            tool_indices.insert(index);
                            let id = call.get("id").and_then(|v| v.as_str()).map(String::from)
                                .unwrap_or_else(|| crate::util::gen_id("call"));
                            let name = call.pointer("/function/name").and_then(|v| v.as_str())
                                .unwrap_or_default().to_string();
                            yield Ok(Event::ToolStart { index, id, name });
                        }
                        if let Some(args) = call.pointer("/function/arguments").and_then(|v| v.as_str()) {
                            if !args.is_empty() {
                                yield Ok(Event::ToolArgsDelta { index, json: args.to_string() });
                            }
                        }
                    }
                }
            }

            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                stop = map_finish(fr);
                finished = true;
                // close any open tool blocks before Done
                for &index in &tool_indices {
                    yield Ok(Event::ToolStop { index });
                }
                // Do not break: a trailing usage-only chunk may still follow.
            }
        }

        if !started {
            yield Ok::<Event, GwError>(Event::Start {
                id: crate::util::gen_id("chatcmpl"),
                model: String::new(),
            });
        }
        if !finished {
            for &index in &tool_indices {
                yield Ok(Event::ToolStop { index });
            }
        }
        yield Ok(Event::Usage { input_tokens, output_tokens });
        yield Ok(Event::Done { stop });
    };

    Ok(Box::pin(out))
}

fn build_body(req: &ChatRequest) -> Value {
    let messages = to_messages(req);

    let mut body = json!({
        "model": req.model,
        "stream": true,
        "stream_options": { "include_usage": true },
        "messages": messages,
    });
    let obj = body.as_object_mut().expect("object");

    if let Some(m) = req.max_tokens {
        obj.insert("max_tokens".into(), json!(m));
    }
    if let Some(t) = req.temperature {
        obj.insert("temperature".into(), json!(t));
    }
    if let Some(p) = req.top_p {
        obj.insert("top_p".into(), json!(p));
    }
    if !req.stop.is_empty() {
        obj.insert("stop".into(), json!(req.stop));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description.clone().unwrap_or_default(),
                        "parameters": t.schema,
                    }
                })
            })
            .collect();
        obj.insert("tools".into(), json!(tools));
        obj.insert("tool_choice".into(), tool_choice(&req.tool_choice));
    }

    body
}

fn tool_choice(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool(name) => json!({"type": "function", "function": {"name": name}}),
    }
}

/// Flatten canonical messages into OpenAI's message array. Tool results become
/// their own `role:"tool"` messages; assistant tool calls become `tool_calls`.
fn to_messages(req: &ChatRequest) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();

    if let Some(sys) = &req.system {
        if !sys.is_empty() {
            out.push(json!({"role": "system", "content": sys}));
        }
    }

    for m in &req.messages {
        match m.role {
            Role::System => {
                out.push(json!({"role": "system", "content": join_text(&m.content)}));
            }
            Role::Tool => {
                push_tool_results(&mut out, &m.content);
            }
            Role::User => {
                // Tool results can ride inside a user turn (Anthropic style).
                push_tool_results(&mut out, &m.content);
                if let Some(content) = user_content(&m.content) {
                    out.push(json!({"role": "user", "content": content}));
                }
            }
            Role::Assistant => {
                let text = join_text(&m.content);
                let tool_calls: Vec<Value> = m
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        Block::ToolUse { id, name, input } => Some(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": serde_json::to_string(input).unwrap_or_else(|_| "{}".into()),
                            }
                        })),
                        _ => None,
                    })
                    .collect();

                let mut msg = serde_json::Map::new();
                msg.insert("role".into(), json!("assistant"));
                if !text.is_empty() {
                    msg.insert("content".into(), json!(text));
                } else {
                    msg.insert("content".into(), Value::Null);
                }
                if !tool_calls.is_empty() {
                    msg.insert("tool_calls".into(), json!(tool_calls));
                }
                out.push(Value::Object(msg));
            }
        }
    }

    out
}

fn push_tool_results(out: &mut Vec<Value>, blocks: &[Block]) {
    for b in blocks {
        if let Block::ToolResult {
            tool_use_id,
            content,
            ..
        } = b
        {
            out.push(json!({
                "role": "tool",
                "tool_call_id": tool_use_id,
                "content": content,
            }));
        }
    }
}

/// Build the `content` field for a user message: a plain string when it's all
/// text, or an array of parts when images are present.
fn user_content(blocks: &[Block]) -> Option<Value> {
    let has_image = blocks.iter().any(|b| matches!(b, Block::Image { .. }));
    let text = join_text(blocks);

    if !has_image {
        return if text.is_empty() {
            None
        } else {
            Some(json!(text))
        };
    }

    let mut parts: Vec<Value> = Vec::new();
    if !text.is_empty() {
        parts.push(json!({"type": "text", "text": text}));
    }
    for b in blocks {
        if let Block::Image { media_type, data } = b {
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{media_type};base64,{data}") }
            }));
        }
    }
    Some(json!(parts))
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

fn map_finish(s: &str) -> StopReason {
    match s {
        "length" => StopReason::Length,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        _ => StopReason::Stop,
    }
}
