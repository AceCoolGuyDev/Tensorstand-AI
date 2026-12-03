# Why HTTP 200 Doesn't Mean Your AI Request Succeeded

Run three streaming requests through Tensorstand with an in-process OpenAI
simulator. The demo needs no API keys and uses no paid inference.

## Run it

With uv and Python 3.12 or newer, run these commands from the repository root.
The first command installs the dependencies. The demo runs offline after setup.
[Install uv and clone Tensorstand](../../README.md#quickstart)

```sh
uv sync --locked
uv run --offline --locked python examples/streaming-diagnostics/run_demo.py
```

## Read the results

| Case | What the client receives | What the gateway records |
| --- | --- | --- |
| Normal completion | HTTP 200, the whole answer, and `[DONE]` | `completed`, 8 chunks forwarded |
| Interrupted SSE | HTTP 200 and part of the answer. The simulated provider disconnects before `[DONE]`. | `incomplete`, 4 chunks forwarded, `UPSTREAM_CONNECTION_FAILED` |
| Provider rate limit | HTTP 429 with a JSON error before SSE opens | `failed_before_headers`, 0 chunks forwarded, `UPSTREAM_RATE_LIMITED` |

`Response ID` comes from the client's `X-Tensorstand-Request-ID` header.
`Log ID` and the diagnostics come from Tensorstand's terminal JSON event for
that same request. The two streaming responses include measured time to first
text (`ttft_ms`). Request IDs and timings vary between runs.
[Diagnostic fields](../../docs/STREAMING_DIAGNOSTICS.md#interpret-the-terminal-record)

[Watch the terminal capture](demo.gif)
