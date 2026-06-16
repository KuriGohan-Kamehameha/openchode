# OpenCHODE

**C**ode **H**andling, **O**versight, and **D**irection **E**ndpoint.

One local endpoint that **mimics the upstream APIs three coding agents expect** —
Claude Code, Codex, and opencode — and routes each request to a backend you
configure (local models, OpenAI, Anthropic, anything OpenAI-compatible).

It speaks all three wire protocols *in*:

| Endpoint | Protocol | Clients that call it |
|---|---|---|
| `POST /v1/messages` | Anthropic Messages | **Claude Code**, opencode (anthropic provider) |
| `POST /v1/chat/completions` | OpenAI Chat Completions | **opencode**, Codex (`wire_api=chat`), most tools |
| `POST /v1/responses` | OpenAI Responses | **Codex** (`wire_api=responses`) |

…and translates each to whatever the routed backend speaks *out* (`openai` chat
or `anthropic` messages). Point Claude Code, Codex, and opencode at the **same**
endpoint; each one thinks it is talking to its native API.

```
 Claude Code ─/v1/messages──────┐                  ┌── ollama / llama.cpp / vLLM (openai wire)
 opencode ────/v1/chat/compl.───┼─►  OpenCHODE  ───┼── api.openai.com           (openai wire)
 Codex ───────/v1/responses─────┘   (route by model)  └── api.anthropic.com     (anthropic wire)
```

## How it works

Three ingress adapters parse their wire format into one **canonical request**;
the router picks a backend by glob-matching the model name; an egress adapter
serializes to the backend and turns its stream back into **canonical events**;
the original ingress renders those events back in its own format (SSE while
streaming, one JSON body otherwise). That keeps it at *N+M* adapters, not *N×M*.

```
src/ingress/{anthropic,openai_chat,openai_responses}.rs  → canonical → src/egress/{anthropic,openai_chat}.rs
```

## Build & run

```sh
cargo build --release
cp config.example.toml config.toml      # then edit backends/routes
./target/release/openchode --config config.toml
# overrides: --host 0.0.0.0 --port 8080 ; logging: RUST_LOG=debug
```

## Configure (`config.toml`)

See [`config.example.toml`](config.example.toml). Backends declare a `wire`
(`openai` ⇒ `{base_url}/chat/completions`; `anthropic` ⇒ `{base_url}/v1/messages`)
and an optional credential (`api_key` / `api_key_env`, else client passthrough).
Routes glob-match the requested model name and may rewrite the upstream model.

## Point your clients at it

**Claude Code**
```sh
export ANTHROPIC_BASE_URL=http://localhost:8080
export ANTHROPIC_API_KEY=dummy        # or your [server].api_key
claude
```

**Codex** — `~/.codex/config.toml`
```toml
model = "gpt-5-codex"
model_provider = "openchode"

[model_providers.openchode]
name = "openchode"
base_url = "http://localhost:8080/v1"
wire_api = "responses"          # → /v1/responses  (use "chat" for /v1/chat/completions)
env_key = "OPENCHODE_KEY"       # export OPENCHODE_KEY=dummy (or your [server].api_key)
```

**opencode** — `opencode.json`
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "openchode": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "OpenCHODE",
      "options": { "baseURL": "http://localhost:8080/v1" },
      "models": { "local-model": {}, "claude-opus-4-8": {} }
    }
  }
}
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/messages` | Anthropic Messages (Claude Code) |
| POST | `/v1/messages/count_tokens` | Token estimate (char/4) |
| POST | `/v1/chat/completions` | OpenAI Chat Completions |
| POST | `/v1/responses` | OpenAI Responses (Codex) |
| GET | `/v1/models` | Lists model ids from your routes |
| GET | `/health` | Liveness |

## Testing

`mock_upstream.py` is a deterministic upstream that speaks both wires (and emits
a canned tool call when tools are present), used to verify every ingress→egress
pair, streaming + non-streaming, text + tool calls:

```sh
python3 mock_upstream.py 9099 &
./target/release/openchode --config config.toml &
curl -sN localhost:8080/v1/responses -d '{"model":"gpt-5-codex","stream":true,"input":"hi"}'
```

## Notes & limits

- The gateway always **streams from the upstream** (one code path) and aggregates
  for non-streaming clients.
- When the upstream is OpenAI-wire, input token counts aren't known until the end,
  so Anthropic `message_start.usage.input_tokens` may read `0` (final counts still
  arrive in `message_delta`). Anthropic-wire upstreams report it up front.
- Reasoning/thinking blocks and remote (non-data-URI) image URLs are not yet
  translated; text, data-URI images, and tool calls are.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
