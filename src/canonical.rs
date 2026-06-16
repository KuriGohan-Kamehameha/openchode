//! The protocol-neutral intermediate representation.
//!
//! Every ingress parses its wire format into a [`ChatRequest`]; every egress
//! serializes a `ChatRequest` upstream and turns the upstream stream back into
//! a sequence of [`Event`]s. Ingress renderers then turn that event stream into
//! their own wire SSE, or fold it into a [`Completion`] for non-streaming
//! clients. This keeps the adapter count at N(in) + M(out) instead of N*M.

use crate::error::GwError;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One piece of message content. Covers the union across all three protocols.
#[derive(Debug, Clone)]
pub enum Block {
    Text(String),
    /// base64-encoded inline image.
    Image {
        media_type: String,
        data: String,
    },
    /// An assistant tool/function call.
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    /// The result of a tool call, fed back in by the client.
    ToolResult {
        tool_use_id: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: Vec<Block>,
}

#[derive(Debug, Clone)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    /// JSON-Schema object describing the parameters.
    pub schema: Value,
}

#[derive(Debug, Clone)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Tool(String),
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop: Vec<String>,
    pub stream: bool,
}

impl Default for ChatRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            system: None,
            messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: Vec::new(),
            stream: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Natural end of turn.
    Stop,
    /// Hit max_tokens.
    Length,
    /// Stopped to call tools.
    ToolUse,
}

/// A single normalized streaming event. Egress guarantees ordering:
/// `Start` first; each tool is bracketed by `ToolStart` … `ToolStop`; `Usage`
/// (if known) precedes `Done`; `Done` last. Renderers rely on these invariants.
#[derive(Debug, Clone)]
pub enum Event {
    Start {
        id: String,
        model: String,
    },
    TextDelta(String),
    ToolStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgsDelta {
        index: usize,
        json: String,
    },
    ToolStop {
        index: usize,
    },
    Usage {
        input_tokens: u32,
        output_tokens: u32,
    },
    Done {
        stop: StopReason,
    },
}

/// The fully-materialized assistant turn, assembled from an event stream for
/// non-streaming clients.
#[derive(Debug, Clone, Default)]
pub struct Completion {
    pub id: String,
    pub model: String,
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub stop: Option<StopReason>,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON string of arguments (as streamed); may be empty.
    pub arguments: String,
}

/// Drain a canonical event stream into a [`Completion`]. Used for the
/// non-streaming response path regardless of which ingress called us.
pub async fn collect(
    mut stream: BoxStream<'_, Result<Event, GwError>>,
) -> Result<Completion, GwError> {
    let mut c = Completion::default();
    // canonical tool index -> position in c.tool_calls
    let mut tool_pos: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();

    while let Some(ev) = stream.next().await {
        match ev? {
            Event::Start { id, model } => {
                c.id = id;
                c.model = model;
            }
            Event::TextDelta(t) => c.text.push_str(&t),
            Event::ToolStart { index, id, name } => {
                tool_pos.insert(index, c.tool_calls.len());
                c.tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments: String::new(),
                });
            }
            Event::ToolArgsDelta { index, json } => {
                if let Some(&pos) = tool_pos.get(&index) {
                    c.tool_calls[pos].arguments.push_str(&json);
                }
            }
            Event::ToolStop { .. } => {}
            Event::Usage {
                input_tokens,
                output_tokens,
            } => {
                c.input_tokens = input_tokens;
                c.output_tokens = output_tokens;
            }
            Event::Done { stop } => c.stop = Some(stop),
        }
    }
    Ok(c)
}

impl ToolCall {
    /// Parse arguments into a JSON value; fall back to an empty object so
    /// downstream renderers always have a valid object for Anthropic's
    /// `tool_use.input`.
    pub fn input_value(&self) -> Value {
        let s = self.arguments.trim();
        if s.is_empty() {
            return Value::Object(Default::default());
        }
        serde_json::from_str(s).unwrap_or_else(|_| Value::Object(Default::default()))
    }
}
