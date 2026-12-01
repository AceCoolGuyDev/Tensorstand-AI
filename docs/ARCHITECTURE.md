# Tensorstand gateway architecture

The gateway is one asynchronous FastAPI process. Docker Compose publishes its
HTTP listener on loopback. The native launcher also defaults to loopback.

```mermaid
sequenceDiagram
    participant C as Client
    participant M as Request middleware
    participant A as Gateway API
    participant I as Inference service
    participant P as Selected provider adapter
    participant O as Provider HTTPS API
    C->>M: Bearer gateway key and text JSON
    M->>M: Start timer and create request context
    M->>A: Request with server-generated ID in scope
    A->>A: Authenticate, read and validate body
    A->>I: Validated chat request and context
    I->>I: Resolve alias to provider and upstream model ID
    alt JSON completion
        I->>P: Validated input, configured model and context
        P->>O: One POST with the selected provider credential
        O-->>P: HTTP status and JSON response
        P->>P: Classify failures and normalize text completion
        P-->>I: Typed completion or safe error
        I-->>A: Completion with client-facing alias or safe error
        A-->>M: JSON response
        M-->>C: JSON with request ID headers
    else OpenAI stream
        I-->>A: OpenAI stream source and total deadline
        A->>P: Open the stream during ASGI preflight
        P->>O: One POST with stream enabled
        O-->>P: HTTP status and SSE bytes
        P-->>A: Validated first chunk or safe failure
        A-->>M: HTTP 200 SSE after preflight, or JSON error
        M-->>C: Response with request ID headers
        loop Established stream
            P-->>A: One normalized chunk
            A-->>M: One ASGI body frame
            M-->>C: One SSE event under ASGI backpressure
        end
        A-->>M: DONE after verified provider completion, or an empty final body on failure
        M-->>C: End of stream
    end
    M->>M: Release request state and emit one terminal event
```

- `tensorstand/config.py` validates immutable startup settings. The digest and
  provider credentials use masked values. OpenAI is required. Anthropic
  configuration is loaded when `TENSORSTAND_ANTHROPIC_ENABLED=true`.
- `tensorstand/main.py` assembles the app. Its lifespan constructs a route for
  each enabled alias and its matching adapter, using one shared HTTPX2 client.
  It enables local readiness, clears service state on shutdown, and closes the client.
- `tensorstand/auth/` authenticates the protected router before it reads the body.
  `tensorstand/chat/` bounds the body read, decodes strict JSON, and validates the
  typed request in `tensorstand/models.py`.
- `tensorstand/inference.py` looks up the alias in a map to a provider name and
  upstream model ID. The route records hold no credentials. Unknown aliases
  and aliases whose provider is disabled have no route. Inference calls the
  named adapter once and puts the client alias in successful completions.
  It selects the OpenAI stream source for an eligible streaming request.
- `tensorstand/providers/openai.py` sends approved OpenAI fields to Chat
  Completions. It validates and sequences OpenAI chunk events with the bounded
  framing parser in `tensorstand/providers/sse.py`. `tensorstand/providers/anthropic.py`
  translates the supported text conversation into native Messages and supplies
  the timestamp, text, finish reason, and aggregate usage for the shared format.
- `tensorstand/providers/transport.py` owns client setup and the shared HTTP
  behavior for both fixed upstream URLs. It applies phase timeouts, classifies
  errors, bounds JSON response bodies, and owns each upstream HTTP response.
  It applies the total deadline for JSON completions.
- `tensorstand/chat/streaming.py` owns the downstream SSE response and its
  total deadline. It primes one chunk before HTTP 200, awaits each ASGI send
  before taking another chunk, and joins its disconnect listener and stream
  task. The transport completes upstream cleanup before the final `[DONE]`.
- `tensorstand/errors.py` maps typed failures to a shared JSON envelope.
  `tensorstand/request_logging.py` owns correlation, gateway timing, and terminal events.

## Diagnostics integration

The outer request middleware creates one `RequestContext` in ASGI request state
before authentication or body reads. Error handlers read it to serialize the ID
and record the normalized failure. The chat handler passes the same object to
inference and the adapter. The request ID belongs to the gateway and stays within
its request scope. Each scope is cleared of diagnostic state as the request exits.

Alias resolution adds the configured provider, alias, and upstream model. The
adapter records the actual HTTP status as soon as it has an upstream response and
adds a bounded phase for a known transport failure. Inference attaches validated
usage when either provider reports it in a supported completion. Expected errors
and exceptions use the same context.
The OpenAI adapter records each accepted provider event category before yielding
it. The response records progress after successful ASGI sends and signals the
final handoff only after a verified finish, `[DONE]`, and upstream release. Its
disconnect listener contributes an independent signal. The middleware combines
these observations with the actual status and error once after the response ends
or unwinds, then emits one terminal JSON record to stderr. `request.completed`
is logged at `INFO`. `request.failed` is logged at `WARNING`, or `ERROR` for a 5xx
or `INTERNAL_ERROR`. An incomplete stream can have `status_code=200`.
The request logger remains enabled at every `TENSORSTAND_LOG_LEVEL` on the
bundled launcher.

### Terminal event schema

| Field | Type and meaning |
| --- | --- |
| `timestamp` | String with UTC ISO 8601 time at log emission. |
| `level`, `event`, `logger` | Strings. Terminal event name as above and logger `tensorstand.requests`. |
| `request_id` | Server-generated `req_` plus a 32-character lowercase hexadecimal UUIDv4. |
| `method` | Standard HTTP method or `OTHER` for an unrecognized method. |
| `route` | FastAPI route template, or `null` when routing supplies no template. |
| `status_code` | Integer status handed off to the HTTP server, or `null` when response start did not complete. |
| `duration_ms` | Nonnegative elapsed gateway time in milliseconds, rounded to three decimal places. |
| `provider`, `model_alias`, `upstream_model` | Optional strings from the successfully resolved configuration. |
| `upstream_status_code` | Optional integer. The upstream HTTP status, present once the adapter receives provider response headers. |
| `error_code` | String on failures. The normalized envelope code when available. The readiness failure records `service_unavailable`. |
| `phase` | Optional string from the table below. |
| `stream_requested` | Boolean for authenticated, schema-valid chat requests. `false` covers omitted or explicit false. Omitted when the request could not be validated as chat. |
| `stream_outcome` | For `stream_requested=true`, one of `completed`, `failed_before_headers`, `incomplete`, `client_disconnected`, or `unknown`. |
| `stream_stage` | Last stage reached after a provider attempt began. `upstream_headers` covers connection, waiting for headers and verifying them. `first_event` covers waiting for a valid first chunk. `body` covers attempted downstream SSE headers and later body events. `provider_done` means the upstream `[DONE]` was verified. |
| `ttft_ms` | Optional nonnegative number. Time from the request's monotonic start until the first successful ASGI send of nonempty assistant text. |
| `chunks_forwarded` | Nonnegative integer for streaming requests, including zero. Counts supported completion chunks after successful ASGI sends, excluding `[DONE]` and keepalives. |
| `last_provider_event_type` | `role`, `content`, `finish`, `usage`, `done`, or `other_supported`, when an upstream event was accepted. This records upstream progress before the downstream send. |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | Optional integers from validated provider usage. For streams these reflect a usage frame handed to the HTTP server. Anthropic prompt and total counts are derived from the reported counters. |

`duration_ms` uses a monotonic clock from middleware entry through the final ASGI
response body send. It includes authentication, request-body intake and validation,
the upstream attempt and release, and response serialization and handoff. It excludes
work after the final body send, time spent before the application receives the request,
and client-side delivery time. If a request stops before the final send, the clock
runs until the middleware observes termination. `duration_ms` measures the gateway
as a whole. The streaming TTFT and total duration use the same start.
[Diagnostic interpretation and examples](STREAMING_DIAGNOSTICS.md)
[ASGI HTTP response and disconnect contract](https://asgi.readthedocs.io/en/latest/specs/www.html#http)

### Failure phases

| Phase | Meaning |
| --- | --- |
| `authentication` | Gateway credential verification rejected the request. |
| `request_validation` | Body, headers, schema, or feature checks rejected the request. Provider-specific rejections after alias resolution include the selected provider and model. |
| `model_resolution` | The requested alias was unknown or disabled. |
| `upstream_connect` | The transport identified a connection error or timeout. |
| `upstream_write` | The transport identified a write error or timeout. |
| `upstream_read` | The transport identified a read error or timeout while waiting for headers or body bytes. |
| `upstream_pool` | The HTTP client timed out acquiring a connection. |
| `upstream_deadline` | The total inference deadline expired, including during streaming preflight, reading, or downstream backpressure. |
| `upstream_response` | The provider returned an error status or the adapter rejected its response. |
| `upstream_stream_eof` | The provider body ended before a verified `[DONE]` marker. |
| `internal` | The gateway encountered an unexpected application failure. |

Untyped timeouts and ambiguous network or protocol failures may omit `phase`.
A timeout phase identifies the gateway's observation. The upstream inference and
billing outcome may remain unknown. Each request can initiate at most one upstream
attempt, with retries and fallback disabled.

Cancellation and disconnect handling are best-effort. An unattributed task
cancellation records `REQUEST_CANCELLED` and an `unknown` stream outcome. A
previously recorded streaming failure survives cancellation during final error
handling. The streaming response listens for `http.disconnect` from preflight
through the final send. It cancels the stream task and waits for response cleanup.
A disconnect observed by that listener, while reading a request, or during a send records
`CLIENT_DISCONNECTED`. These codes are log-only. A failure can occur before the
client receives a body or request ID. The log retains any status already handed
off to the HTTP server. JSON inference relies on disconnects surfaced during
body reads or response sends.

Diagnostics are available in local process or Docker logs and depend on log
retention and graceful process operation. HTTP rejected before reaching the app
and abrupt process termination may leave no terminal event. [Security guide](SECURITY.md)

## Testing

The app factory accepts an injected HTTPX2 async transport. Offline tests exercise
auth, validation, alias resolution, and lifespan with fake OpenAI and Anthropic
replies. Both sync and async SDK streaming tests use a real Uvicorn loopback
socket with mock upstreams, including a gate that keeps the provider unfinished
until the SDK receives text. Docker and the native launcher use the fixed
upstream client configuration. [Development checks](../CONTRIBUTING.md#checks-and-tests)
[SDK streaming tests](../tests/test_openai_streaming_network.py)
