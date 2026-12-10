# Why HTTP 200 Doesn't Mean Your AI Request Succeeded

Run text and tool-call streaming scenarios with an in-process OpenAI simulator.
The demo needs no API keys and uses no paid inference.

## Run it

With uv and Python 3.12 or newer, run these commands from the repository root.
The first command installs the dependencies. The demo runs offline after setup.
[Install uv and clone Tensorstand](../../README.md#quickstart)

```sh
uv sync --locked
uv run --offline --locked python examples/streaming-diagnostics/run_demo.py
```

## Text streaming

| Case | What the client receives | What the gateway records |
| --- | --- | --- |
| Normal completion | HTTP 200, the whole answer, and `[DONE]` | `completed`, 8 chunks forwarded |
| Interrupted SSE | HTTP 200 and part of the answer. The simulated provider disconnects before `[DONE]`. | `incomplete`, 4 chunks forwarded, `UPSTREAM_CONNECTION_FAILED` |
| Provider rate limit | HTTP 429 with a JSON error before SSE opens | `failed_before_headers`, 0 chunks forwarded, `UPSTREAM_RATE_LIMITED` |

`Response ID` comes from the client's `X-Tensorstand-Request-ID` header.
`Log ID` and the diagnostics come from Tensorstand's terminal JSON event for
that same request. The two text streams include measured time to first
text (`ttft_ms`). Request IDs and timings vary between runs.
[Diagnostic fields](../../docs/STREAMING_DIAGNOSTICS.md#interpret-the-terminal-record)

[Watch the text-streaming terminal capture](demo.gif)

## Interrupted tool arguments

The simulator splits a single function's JSON arguments across three SSE deltas.
It can disconnect after two deltas, once the required `label` string has arrived
and while the closing brace is still pending. The permissive Pydantic parser
returns an object that passes the argument schema at that point. Strict JSON
parsing rejects the prefix. [Pydantic partial JSON parsing](https://pydantic.dev/docs/validation/latest/concepts/json/#partial-json-parsing)

| Case | Client sees | Reference tool executions | Gateway terminal record |
| --- | --- | --- | --- |
| Complete tool call | HTTP 200, three argument fragments, `finish_reason=tool_calls`, and `[DONE]`. Strict parsing and schema validation pass. | 1 | `completed`, 5 chunks |
| Interrupted tool arguments | HTTP 200 and two fragments. Permissive parsing passes the schema. Strict parsing fails. The finish and `[DONE]` are both missing. | 0 | `incomplete`, 3 chunks, `UPSTREAM_CONNECTION_FAILED`, `phase=upstream_read` |
| Tool stream with standard decoder | HTTP 200 and one assistant role chunk before the first tool delta is rejected. | Reference tool client unused | `incomplete`, 1 chunk, `UPSTREAM_UNSUPPORTED_RESPONSE` |

The first two tool runs temporarily substitute a fixture decoder in the local
app. Tensorstand still handles upstream transport, SSE sequencing and final
handoff, and terminal logging. Match `Response ID` to `Log ID` to correlate
the interrupted response and its failure. The three forwarded chunks are one
role chunk and two argument deltas. TTFT is omitted because neither tool
stream hands off text. The standard decoder replay exercises the public
text-only API and shows its rejection of tool data. [Public streaming contract](../../docs/API.md#streaming-response)

The reference client buffers the single call and requires both the tool finish
and a dispatched final `[DONE]` before invoking its allowlisted in-memory
function. It requires a stable completion ID, a valid call identity, strictly
parsed JSON, and arguments that pass the tool schema. Gateway completion
describes SSE handoff. The client owns the execution decision.
[OpenAI tool-call chunk fields](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)

Tool runs print fragment counts, validation results, and execution counts.
Gateway records and console output omit the synthetic argument value. The run
uses buffered in-process responses and a simulated upstream read failure.
It exercises one choice, one function call, and the Chat Completions SSE
protocol. [Regression tests](../../tests/test_streaming_diagnostics_demo.py)
