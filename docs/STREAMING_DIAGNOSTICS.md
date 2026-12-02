# Streaming incident diagnostics

Use the `X-Tensorstand-Request-ID` response header to locate the matching
terminal JSON event. Before streaming starts, the JSON error envelope also
carries the ID. A stream can end after HTTP 200 with part of an answer. The
terminal record tells you how far the gateway got and what it observed.

## Find a request

Replace `req_YOUR_REQUEST_ID` with the response ID. With the native launcher,
search the process's stderr output for the same ID.

**PowerShell**

```powershell
docker compose logs --no-color --no-log-prefix gateway |
    Select-String -SimpleMatch 'req_YOUR_REQUEST_ID'
```

**WSL, macOS, or Linux**

```sh
docker compose logs --no-color --no-log-prefix gateway | grep -F 'req_YOUR_REQUEST_ID'
```

## Interpret the terminal record

`stream_requested` is boolean on an authenticated, validated chat request.
Omitted `stream` uses `false`. The streaming progress fields apply to
`stream_requested=true`.

| `stream_outcome` | What the gateway observed |
| --- | --- |
| `completed` | A supported upstream finish and `[DONE]`, upstream cleanup, and a successful final ASGI response send. The terminal event is `request.completed`. |
| `failed_before_headers` | A known error before the gateway attempted SSE headers. The existing JSON error contract applies when the downstream connection is available. |
| `incomplete` | The gateway handed off HTTP 200 headers. A known failure prevented normal completion. |
| `client_disconnected` | The gateway received an ASGI disconnect signal or observed a connection error during a downstream send. `error_code` is `CLIENT_DISCONNECTED`. |
| `unknown` | Evidence was inconclusive, such as a task cancellation without a disconnect signal or an interrupted SSE header send with no confirmed status. `REQUEST_CANCELLED` identifies unattributed task cancellation. A previously recorded failure can still explain a request interrupted during its final error write. |

Every outcome other than `completed` produces `request.failed` when the
request can be logged. `status_code` is the status handed to the HTTP server.
It remains `200` after a midstream fault and is `null` if the gateway could
not confirm a status. `upstream_status_code` records the provider's HTTP status
when the gateway has received upstream response headers.

| Field | Definition |
| --- | --- |
| `ttft_ms` | Nonnegative elapsed milliseconds from request middleware entry through the first successful ASGI send of a chunk with nonempty assistant text. It uses the same monotonic start as `duration_ms`. Empty text, role-only events, usage, and keepalives leave it unset. |
| `chunks_forwarded` | Number of successful ASGI sends of validated ChatCompletionChunk events, including role, text, finish, usage, and valid empty deltas. Zero is meaningful. Transport fragments, keepalives, `[DONE]`, rejected events, and interrupted sends are excluded. |
| `last_provider_event_type` | Most recent validated provider event, even if the subsequent downstream write failed. Allowed values are `role`, `content`, `finish`, `usage`, `done`, and `other_supported`. Omitted if none was accepted. |
| `duration_ms` | Nonnegative elapsed milliseconds from middleware entry through the final ASGI body send, or through request unwind if the response stopped earlier. It includes upstream setup and release. On an ordinary completed response, the subsequent disconnect-listener join and log emission occur outside this interval. |
| `error_code`, `phase`, `stream_stage` | The normalized error, optional attributed transport or validation phase, and last known streaming stage. `upstream_headers`, `first_event`, `body`, and `provider_done` identify progress independently of a transport fault such as `upstream_read` or `upstream_deadline`. |

For a mixed choice, the provider event label prefers `finish` over `content`
and `content` over `role`. A finish chunk carrying the first nonempty text
can still establish TTFT. `other_supported` covers a valid empty delta.
Provider keepalive comments are ignored for completion progress. A rejected
event leaves the previous accepted label in place. A validated `[DONE]` can
therefore be the last event even when later cleanup or the final send fails.

ASGI send completion is gateway-side handoff. Client receipt and provider
processing remain separate observations. Chunk count measures events, and
token usage comes from an accepted provider usage frame. A timeout or a
disconnect leaves provider billing uncertain. [Full schema and phases](ARCHITECTURE.md#terminal-event-schema)

## Example outcomes

| Observation | Interpretation |
| --- | --- |
| HTTP 429, `failed_before_headers`, `UPSTREAM_RATE_LIMITED`, zero chunks | The provider rate-limited the request before SSE opened. The provider's status is available. Retry cost is unknown. |
| HTTP 200, `incomplete`, TTFT omitted | SSE opened without a successful text handoff. A role chunk may already have been sent. Provider work is unknown. |
| HTTP 200, `incomplete`, seven chunks, `UPSTREAM_TIMEOUT` | Seven supported events were handed off before a timeout. TTFT identifies whether any contained text. The error can describe a read stall or the overall deadline, depending on `phase`. |
| `client_disconnected` and `CLIENT_DISCONNECTED` | The gateway observed the downstream consumer leave and unwound the upstream attempt. The record can show what was sent or observed before that signal. |
| `incomplete`, `UPSTREAM_INVALID_RESPONSE`, `upstream_response` | An upstream event violated the streaming contract. The count and last valid event show prior progress. The raw event stays private. |

After HTTP 200, look up the request ID to diagnose an interruption. A raw SSE
client can also require `[DONE]`. The verified OpenAI Python SDK can stop
iterating quietly at an incomplete EOF, including after a finish chunk.
[Streaming response contract](API.md#streaming-response)

## Run the offline demo

Follow [Clone and install](../README.md#clone-and-install), then run these two
cases from the repository root. The demo runs offline after dependency setup
and uses a fake provider with synthetic credentials.

```sh
uv run --offline --locked python -m pytest -q -s tests/test_openai_streaming.py::test_offline_stream_diagnostics_demo -k "completed or stalled"
```

The demo prints the client's status and request ID, then the matching terminal
JSON log. Here are selected fields from a run, with shortened IDs.

```text
{"case": "completed", "client_status": 200, "client_request_id": "req_987a..."}
{"event": "request.completed", "request_id": "req_987a...", "status_code": 200,
 "stream_outcome": "completed", "chunks_forwarded": 4}

{"case": "stalled", "client_status": 200, "client_request_id": "req_810b..."}
{"event": "request.failed", "request_id": "req_810b...", "status_code": 200,
 "stream_outcome": "incomplete", "chunks_forwarded": 7,
 "error_code": "UPSTREAM_TIMEOUT", "phase": "upstream_deadline"}
```

Match each `client_request_id` to the `request_id` in the log. The completed
stream reaches the SSE `[DONE]` marker. The deliberately stalled stream forwards
seven chunks before the total request deadline expires. Both clients receive
HTTP 200. [Streaming test suite](../tests/test_openai_streaming.py)

## Privacy and limits

Diagnostics use local, allowlisted logs. Keys, prompt and completion text,
headers, raw SSE, provider error bodies, and exception messages stay out of
terminal events. The local log and its retention settings determine which
events are still available. Abrupt process exit or a failed log sink can leave
a request without a terminal record.

OpenAI text streaming and Anthropic non-streaming use the same correlation
workflow. Request lookup is through local logs. Persistent history, a public
lookup API, hosted monitoring, and billing attribution are outside this
workflow. [Security guide](SECURITY.md)
