# Tensorstand Chat Completions API

The default local base URL is `http://127.0.0.1:8000`. Tensorstand generates an opaque
ID for each HTTP request at application entry. Its format is `req_` followed by 32
lowercase hexadecimal characters from a UUIDv4. Every response sent by the gateway
carries it in `X-Tensorstand-Request-ID` and the compatibility header `X-Request-ID`.
Tensorstand ignores incoming values for both headers.

| Endpoint | Authentication | Response |
| --- | --- | --- |
| `GET /healthz` | Public | HTTP 200 with `{"status":"ok"}` |
| `GET /readyz` | Public | HTTP 200 with `{"status":"ready"}` when configuration and the provider client are initialized, otherwise HTTP 503 with `{"status":"not_ready"}` |
| `POST /v1/chat/completions` | `Authorization: Bearer <TENSORSTAND_CLIENT_KEY>` | One text completion as JSON, or OpenAI Chat Completions SSE with `stream: true` |

Both probes check local state and make zero upstream requests.

## Chat request

Send UTF-8 JSON with `Content-Type: application/json`. The maximum raw request size is
256 KiB (262,144 bytes). Tensorstand enforces the byte limit when reading the body,
including chunked requests. Duplicate JSON keys, invalid UTF-8, and malformed bodies
return `INVALID_REQUEST`.

| Field | Required | Accepted values |
| --- | --- | --- |
| `model` | Yes | Exact configured alias. See the table below. |
| `messages` | Yes | Array of 1–100 messages. Each object has exactly `role` and `content`. Content is a string of 1–32,000 characters, with at most 128,000 characters across all messages. |
| `stream` | No | Boolean. Defaults to `false`. Only the configured OpenAI alias supports `true`. |
| `stream_options` | No | With OpenAI `stream: true`, an object with the optional boolean `include_usage`. An empty object uses the provider default. |
| `temperature` | No | OpenAI accepts a finite JSON number from 0 through 2. Anthropic rejects this parameter with `UNSUPPORTED_FEATURE`. |
| `max_completion_tokens` | No | JSON integer from 1 through 8192. |
| `n` | No | JSON integer `1`, the default single choice. |

| Client-facing alias | Server-side model setting | Availability |
| --- | --- | --- |
| `openai/default` or the value of `TENSORSTAND_MODEL_ALIAS` | `TENSORSTAND_OPENAI_MODEL` | OpenAI settings are required at startup. A custom alias replaces the default. |
| `anthropic/default` | `TENSORSTAND_ANTHROPIC_MODEL` | Available with `TENSORSTAND_ANTHROPIC_ENABLED=true` and valid Anthropic configuration. The alias is reserved even when disabled. |

Unknown and disabled aliases return HTTP 400 `MODEL_NOT_CONFIGURED` before
dispatch. Use a base URL ending in `/v1` and the Tensorstand client key with
either alias. [Client examples](../README.md#send-a-chat-request)

OpenAI receives approved fields supplied by the client, with the alias replaced
by the configured model ID. It accepts `system`, `developer`, `user`, and
`assistant` roles.

Anthropic receives an optional leading `system` message as its top-level
`system` string. The remaining messages must alternate
`user` and `assistant`, starting and ending with `user`. Tensorstand rejects
`developer` messages, later or repeated system messages, adjacent turns with
the same role, and final assistant prefill with `UNSUPPORTED_FEATURE`. It sends
`stream: false` and maps `max_completion_tokens` to `max_tokens`. Omit the limit
to use `TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS`, which defaults to 512 and
accepts 1 through 8192. The `n: 1` option selects the single response already
provided by Messages. [Anthropic Messages reference](https://platform.claude.com/docs/en/api/messages/create)

Common schema checks reject numeric strings, booleans used as numbers,
floating-point token limits, and explicit `null` options with `INVALID_REQUEST`.
An otherwise supported request can receive `UPSTREAM_REJECTED_REQUEST` if the
configured model returns HTTP 400.

```json
{
  "model": "anthropic/default",
  "messages": [
    {"role": "system", "content": "Answer concisely."},
    {"role": "user", "content": "What does an AI gateway do?"}
  ],
  "stream": false,
  "max_completion_tokens": 512
}
```

Anthropic streaming, structured content arrays, images, video, audio, tools, legacy
functions, structured output, log probabilities, query parameters, multiple choices,
provider-specific options, and unknown JSON fields return HTTP 422 with
`UNSUPPORTED_FEATURE`. This covers `stream_options` on a non-streaming request,
any extra `stream_options` field, `tools`, `tool_choice`, `functions`,
`function_call`, `response_format`, `logprobs`, `stop`, `top_p`, `top_k`,
thinking options, and prompt cache controls. The gateway uses Anthropic API
version `2026-10-21`.
[Anthropic API versions](https://platform.claude.com/docs/en/api/versioning)

## Chat response

Non-streaming responses return HTTP 200 with `Content-Type: application/json`
and one assistant message.
For both providers, `id` is provider-issued and `model` is the client alias.
OpenAI supplies its creation timestamp, choice index, and text finish reason
(`stop`, `length`, or `content_filter` with text). Anthropic has one assistant
message at index 0. The gateway generates its `created` value as UTC Unix
seconds during normalization. Anthropic text blocks are concatenated in order
with no added separators or whitespace changes.

| Anthropic stop reason | Result |
| --- | --- |
| `end_turn` | `finish_reason: "stop"` |
| `max_tokens` | `finish_reason: "length"` |
| `stop_sequence` with a nonempty matched sequence | `finish_reason: "stop"`. The response omits the matched sequence. Custom stop controls are unsupported on input. |
| `tool_use`, `pause_turn`, `refusal`, `model_context_window_exceeded`, or an unrecognized nonblank string | HTTP 502 `UPSTREAM_UNSUPPORTED_RESPONSE` |
| Missing, null, blank, wrong-type, or inconsistent stop metadata | HTTP 502 `UPSTREAM_INVALID_RESPONSE` |

Tool use, thinking blocks or signatures, refusal details, nonempty citations,
and responses with no text blocks fall outside the Anthropic text subset. The
gateway returns `UPSTREAM_UNSUPPORTED_RESPONSE` for those results even when the
provider responds with HTTP 200. OpenAI responses outside the supported subset,
including extra choices or meaningful refusal or tool data, use the same error.
Malformed required fields, usage, and JSON use `UPSTREAM_INVALID_RESPONSE`.
Upstream JSON response bodies are limited to 4 MiB.
[Anthropic stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons)

When usage is available, the response and terminal log include aggregate counts.
OpenAI supplies all three counts directly. For Anthropic, `prompt_tokens` is
`input_tokens + cache_creation_input_tokens + cache_read_input_tokens`,
`completion_tokens` is `output_tokens`, and `total_tokens` is their sum.
Missing or null cache counters contribute zero. A supplied cache-write
breakdown must agree with the aggregate and is counted only once. When the
whole usage object is absent or null, Tensorstand omits usage. An Anthropic
usage object must contain both required counters with nonnegative integer values.
Cache read, cache write, and uncached input counts have different billing
semantics. The API exposes only the three aggregate counts.
[Anthropic prompt caching and token accounting](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#tracking-cache-performance)

```json
{
  "id": "msg_example",
  "object": "chat.completion",
  "created": 1795737600,
  "model": "anthropic/default",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "It provides an API boundary for model calls."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30}
}
```

## Streaming response

Set `stream: true` on the configured OpenAI alias. Tensorstand opens one
streaming Chat Completions request and validates its HTTP status, SSE media type,
and first chunk. An established stream returns HTTP 200 with `Content-Type:
text/event-stream`, `Cache-Control: no-cache, no-transform`, and both request-ID
headers. A successful preflight hands off the first chunk once. Further chunks
arrive as `data: <JSON>` events separated by a blank line.

- One stable provider-issued completion ID, creation timestamp, and upstream
  model identify the stream. The provider model must match the configured ID or
  a dated snapshot of that ID. The client-facing `model` is the requested alias.
- Choice chunks carry one stable nonnegative index. Text is forwarded in order
  with its whitespace intact. Deltas can be empty, assistant-role-only, or text.
  The supported provider finish reasons are `stop`, `length`, and `content_filter`.
- `stream_options.include_usage: true` asks OpenAI for a final usage-only chunk.
  With `choices: []`, that chunk carries the provider's reported counts and any
  supported token details. Earlier chunks may carry `usage: null`. Usage can be
  absent, including on interrupted streams. `include_usage: false` is forwarded
  when specified.
- `data: [DONE]` is the last frame when the provider supplies its marker after a
  supported finish. The gateway validates the sequence through that marker and
  releases the upstream response before sending it downstream.

Tool calls, function calls, unsupported reasoning output, unrepresentable
refusals, and multimodal output end the stream as failures. The gateway validates
known optional metadata such as obfuscation padding and omits it from the
normalized frames. [OpenAI chunk schema](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)
[OpenAI request and usage options](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)

Before SSE headers, gateway and upstream errors use the JSON envelope below.
Once HTTP 200 has started, a fault ends the body without `[DONE]` or a synthetic
finish. A raw SSE consumer can require `[DONE]`. OpenAI Python SDK `3.59.0`
exposes parsed chunks and may end iteration quietly at an incomplete EOF. A
finish reason alone is insufficient to establish completion. Use the gateway
request ID to find the terminal event and confirm `stream_outcome=completed`.
The log preserves HTTP 200 on a failed stream that started successfully. It
also records successful ASGI chunk sends and the last accepted provider event.
The first successful nonempty text send establishes the gateway's TTFT.
[Streaming example](../README.md#stream-openai-text)
[Diagnostic fields and interpretation](STREAMING_DIAGNOSTICS.md)
[SDK streaming tests](../tests/test_openai_streaming_network.py)

## Errors

JSON errors use an `error` object with a stable `type` and `code`, a safe `message`,
and a `request_id` that matches the response header and the terminal log. The
readiness probe uses its documented `{"status":"not_ready"}` payload on HTTP 503
and supplies the request ID in the response headers.

```json
{
  "error": {
    "type": "upstream_error",
    "code": "UPSTREAM_TIMEOUT",
    "message": "The configured AI provider did not respond before the timeout.",
    "request_id": "req_example"
  }
}
```

| Condition | HTTP | Code | Type |
| --- | ---: | --- | --- |
| Missing or invalid gateway credential | 401 | `INVALID_API_KEY` | `authentication_error` |
| Unknown or disabled model alias | 400 | `MODEL_NOT_CONFIGURED` | `invalid_request_error` |
| Invalid body, headers, or schema | 422 | `INVALID_REQUEST` | `invalid_request_error` |
| Unsupported chat option or message shape | 422 | `UNSUPPORTED_FEATURE` | `invalid_request_error` |
| Provider HTTP 400 | 400 | `UPSTREAM_REJECTED_REQUEST` | `upstream_error` |
| Provider HTTP 401 or 403 | 502 | `UPSTREAM_AUTHENTICATION_FAILED` | `upstream_error` |
| Provider HTTP 429 | 429 | `UPSTREAM_RATE_LIMITED` | `upstream_error` |
| Provider HTTP 5xx, including Anthropic 529 | 502 | `UPSTREAM_UNAVAILABLE` | `upstream_error` |
| Network or protocol failure | 502 | `UPSTREAM_CONNECTION_FAILED` | `upstream_error` |
| Upstream phase timeout or deadline | 504 | `UPSTREAM_TIMEOUT` | `upstream_error` |
| Invalid provider response or other unexpected status | 502 | `UPSTREAM_INVALID_RESPONSE` | `upstream_error` |
| Provider response outside the implemented subset | 502 | `UPSTREAM_UNSUPPORTED_RESPONSE` | `upstream_error` |
| Unexpected gateway failure | 500 | `INTERNAL_ERROR` | `internal_error` |
| Unknown route | 404 | `not_found` | `invalid_request_error` |
| Method unsupported by a known route | 405 | `method_not_allowed` | `invalid_request_error` |

The 401 response includes `WWW-Authenticate: Bearer`. A genuine upstream 429 may
include `Retry-After` if the provider supplied a single decimal delay of at most ten
digits or a canonical GMT HTTP date. Provider error response bodies stay private.
Use the request ID to inspect `upstream_status_code`, when present, and `phase`.
A provider HTTP 504 is `UPSTREAM_UNAVAILABLE` at the gateway with HTTP 502. An
expired gateway deadline or transport timeout is `UPSTREAM_TIMEOUT` with HTTP 504.
[Terminal event fields](ARCHITECTURE.md#terminal-event-schema)

## Timeouts and retries

| Environment variable | Default seconds | Scope |
| --- | ---: | --- |
| `TENSORSTAND_CONNECT_TIMEOUT_S` | 5 | Connection establishment |
| `TENSORSTAND_READ_TIMEOUT_S` | 60 | Read inactivity |
| `TENSORSTAND_WRITE_TIMEOUT_S` | 10 | Write operations |
| `TENSORSTAND_POOL_TIMEOUT_S` | 5 | Connection acquisition |
| `TENSORSTAND_TOTAL_DEADLINE_S` | 75 | Async operation starting at provider dispatch, covering response reads and streaming handoff |

Each limit must be positive and finite. Tensorstand makes at most one upstream
attempt per inference request. It returns failures directly with retries and fallback
disabled. After a timeout, the provider may have processed and charged for the request.
Retry safety is unknown. The SDK example disables retries at the client as well.
HTTP read inactivity applies while waiting for provider headers or body bytes.
SSE keepalives count as bytes for read inactivity. They leave the total deadline
unchanged, including during preflight and pauses caused by downstream backpressure.
