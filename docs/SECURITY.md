# Gateway security

## Trust boundaries

Tensorstand is designed for a trusted local host. The Python launcher
defaults to `127.0.0.1` and Compose publishes `127.0.0.1:8000`. The client keeps its
gateway key in a client-side secret store. The gateway keeps the SHA-256 digest,
the OpenAI credential, and the optional Anthropic credential in the process
environment, typically loaded from an ignored `.env` file. Container builds
exclude local credential files and Compose injects settings when it creates the
container.

`GET /healthz` and `GET /readyz` are unauthenticated. Readiness reports successful local
configuration validation and shared provider client initialization. The credential
check covers presence, format, and credential separation. A live request verifies
access to the configured upstream model. [Send a chat request](../README.md#send-a-chat-request)

## Gateway authentication

`tensorstand.chat.router` applies `GatewayAuthenticatedRoute` to its path operations.
The route verifies the credential before FastAPI reads the request body, resolves
dependencies, or invokes the handler. The verifier takes a single `Authorization`
header, accepts the `Bearer` scheme case-insensitively, and accepts 43–256 unpadded
URL-safe token characters. The full header value is capped at 512 bytes. Duplicate
headers, combined credentials, and credentials supplied outside the header cannot
authenticate.

The verifier computes SHA-256 over the exact token bytes and compares the result to
the configured digest using `hmac.compare_digest`. Missing, malformed, and invalid
credentials share the HTTP 401 `INVALID_API_KEY` response and a Bearer challenge.
The error envelope, response headers, and terminal log all use the ID the middleware
generated before authentication. Incoming correlation headers have no authority.

## Provider credentials and logging

Startup loads the digest and each enabled provider secret into `SecretStr` values.
The lifespan places the decoded gateway digest and inference service in
application state. Each adapter supplies its own provider credential for the
outbound Bearer header. Anthropic also sends a fixed `anthropic-version: 2026-10-21`
header. Use a Claude Console key scoped to one workspace. Keys that require a
workspace-selection header fall outside the gateway's credential configuration.
[Claude API authentication](https://platform.claude.com/docs/en/api/overview#authentication)

The shared HTTP client verifies TLS, disables redirects and environment proxy
configuration, and uses a fixed HTTPS destination per adapter. Each request has
explicit headers and carries the resolved model and validated input. Startup
rejects missing or malformed required settings, the shipped gateway digest
placeholder, and reuse of a provider key for the gateway or other provider.
Configured model identifiers that contain an enabled credential or the gateway
digest are rejected.

The launcher emits only allowlisted request metadata. It uses route templates,
recognizes standard HTTP methods, and records only the configured model identifiers
after alias resolution. The launcher disables access logs, discards OpenAI and HTTP
client library logs, and strips framework log messages and exception details at every
log level. Request logs exclude keys, digest values, raw headers and cookies, path
parameters, query strings, request and provider response bodies, prompts, completion
text, and arbitrary environment values. The transport classifies using HTTP status
and typed failures. Its only eligible forwarded error header is a validated
`Retry-After` from a provider 429. It rejects completions and chunks that echo
the selected provider credential in an ID or text. Stream validation can also
detect a complete echo split across adjacent text deltas. Streaming diagnostics
add booleans, bounded event and outcome labels, timings, and successful-send
counters to the same allowlist. The last provider event label comes from a
validated protocol event. Arbitrary provider event names and raw SSE fields stay
outside the log schema. Aggregate usage comes from accepted provider counters.
[Terminal event fields](ARCHITECTURE.md#terminal-event-schema)
[Streaming privacy and limits](STREAMING_DIAGNOSTICS.md#privacy-and-limits)

## Key generation and rotation

Generate keys using `secrets.token_urlsafe(32)` and the command in the README.
The digest validates equality. It cannot prove how much entropy went into the
original key. The generator must supply at least 32 bytes of cryptographic randomness.
This digest scheme is limited to random machine credentials. [Key generation](../README.md#configure-local-credentials)

1. Generate a replacement client key and its digest.
2. Replace `TENSORSTAND_GATEWAY_KEY_SHA256` in the gateway's environment or `.env`.
3. Restart the native gateway. With Compose, recreate the container using
   `docker compose up -d --force-recreate --wait` to load the new environment.
4. Update the client application's secret store with the replacement key.
5. Verify that the old key receives HTTP 401 and the new key authenticates.
   `uv run --offline --locked python -m pytest tests/test_gateway_auth.py -k rotation`
   verifies the behavior with synthetic keys.

## Inference boundary

The authenticated route reads at most 256 KiB before JSON decoding, counting actual
bytes received even if there is no declared length. It rejects malformed and
unsupported requests before dispatch. Alias resolution uses the configured
OpenAI alias and the optional `anthropic/default` alias. The adapters use fixed
OpenAI and Anthropic hosts and paths.
Slash variants return 404 to avoid reflecting query strings in redirects.

The selected provider's key is the sole outbound credential. Inbound authorization,
cookies, Anthropic-specific headers, and other client headers stay at the gateway.
The selected provider receives the approved chat fields, including message text.
Keep secrets out of messages. The gateway returns validated completions and safe
errors. For OpenAI SSE, it requests identity encoding and bounds the line,
event, and combined parser buffers. Each outgoing event is serialized from
validated fields, with content returned to the authenticated caller. Invalid
upstream data maps to safe error codes. After HTTP response start, a fault ends
the body without a completion marker. Each inference request can initiate one
upstream attempt.
[API contract](API.md)

## Deployment limits

The shared gateway key grants the same access to each holder. Rotation replaces
it for all callers at restart. Local administrators and users with Docker control
can read process or container configuration. Use the HTTP listener on loopback
on a trusted machine. The preview has no gateway-side rate limits or per-client
keys. [Vulnerability reporting policy](../SECURITY.md)
