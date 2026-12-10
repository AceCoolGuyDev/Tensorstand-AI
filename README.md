# Tensorstand AI

Your chat client receives HTTP 200 and starts rendering an answer. Then the
text cuts off mid-sentence. You need to know how far the stream got and why it
stopped.

Tensorstand is a self-hosted gateway for text chat completions. Its
OpenAI-compatible endpoint serves OpenAI JSON and streaming responses, with
optional Anthropic JSON responses. Match the `X-Tensorstand-Request-ID` response
header to a local log entry to see the request's outcome, timing, and any error.

## Why HTTP 200 doesn't mean your AI request succeeded

The gateway sends HTTP 200 when the streaming response opens. It records the
terminal outcome when the stream ends.

| Stream | Client status | Tensorstand diagnostic |
| --- | --- | --- |
| Valid finish followed by `[DONE]` | HTTP 200 | `stream_outcome=completed` |
| Provider disconnects after sending text | HTTP 200 | `stream_outcome=incomplete` with `UPSTREAM_CONNECTION_FAILED` |
| Provider rate-limits before streaming | HTTP 429 | `stream_outcome=failed_before_headers` with `UPSTREAM_RATE_LIMITED` |

Run these cases and the interrupted tool-call demonstration from the repository
root after installing the locked dependencies. The demo needs no API key and
makes zero provider calls. The tool-call examples use a fixture decoder.
[Setup](#clone-and-install) · [Demo walkthrough](examples/streaming-diagnostics/README.md)

```sh
uv run --offline --locked python examples/streaming-diagnostics/run_demo.py
```

![Terminal capture of the three streaming diagnostics cases](examples/streaming-diagnostics/demo.gif)

This developer preview is intended for evaluation on a trusted local host.
[Gateway security guide](docs/SECURITY.md)

## Quickstart

Install Git and uv. Tensorstand requires Python 3.12 or newer, which uv can
install. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

### Choose your shell

- **Windows PowerShell.** Use the PowerShell blocks below. For Compose, run
  Docker Desktop in Linux container mode.
- **WSL.** Use the Bash blocks in WSL 2 and clone into your Linux home
  directory. For Compose, enable Docker Desktop integration for your distribution.
  [Docker Desktop WSL setup](https://docs.docker.com/desktop/features/wsl/)
- **macOS or Linux.** Use the Bash blocks below.

### Clone and install

```sh
git clone https://github.com/AceCoolGuyDev/Tensorstand-AI.git
cd Tensorstand-AI
uv sync --locked
```

### Configure local credentials

To send live requests, use an OpenAI project API key and a model your project
can access for text Chat Completions.

Run the block for your shell from the checkout. It creates `.env` if needed
and generates a gateway key from 32 random bytes. Keep the plaintext key in
`TENSORSTAND_CLIENT_KEY` for the SDK example and copy only its printed digest
to `.env`.

**Windows PowerShell**

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item examples/gateway.env.template .env }
$env:TENSORSTAND_CLIENT_KEY = uv run --offline --locked python -c "import secrets; print(secrets.token_urlsafe(32))"
uv run --offline --locked python -c "import hashlib, os; print(hashlib.sha256(os.environ['TENSORSTAND_CLIENT_KEY'].encode('ascii')).hexdigest())"
```

**WSL, macOS, or Linux**

```bash
if [ ! -e .env ]; then (umask 077; cp examples/gateway.env.template .env); fi
TENSORSTAND_CLIENT_KEY="$(uv run --offline --locked python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export TENSORSTAND_CLIENT_KEY
uv run --offline --locked python -c "import hashlib, os; print(hashlib.sha256(os.environ['TENSORSTAND_CLIENT_KEY'].encode('ascii')).hexdigest())"
```

Edit `.env` in a local text editor.

| Setting | Value |
| --- | --- |
| `TENSORSTAND_GATEWAY_KEY_SHA256` | The 64-character hex digest printed above. |
| `OPENAI_API_KEY` | Your separate OpenAI project API key. |
| `TENSORSTAND_OPENAI_MODEL` | The upstream OpenAI model ID for text Chat Completions. |

Leave `TENSORSTAND_MODEL_ALIAS=openai/default` for the examples. Git and the
Docker build context exclude `.env`. Keep the file private and save the
plaintext gateway key in your client secret store if you want to reuse it.
[Credential storage and rotation](docs/SECURITY.md#key-generation-and-rotation)

### Start with Docker Compose

Start a local Docker engine with the Compose plugin, then run the following
commands from the checkout.

```sh
docker compose config --quiet
docker compose up --build --wait
```

Compose publishes `127.0.0.1:8000`. Settings exported in the shell take
precedence over values in `.env`, including empty values.
[Compose environment precedence](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/)

**Windows PowerShell**

```powershell
curl.exe --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/healthz
curl.exe --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/readyz
```

**WSL, macOS, or Linux**

```bash
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/healthz
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/readyz
```

Expect HTTP 200 with `{"status":"ok"}` and `{"status":"ready"}`. These probes
check local startup and configuration and make no provider calls. Run
`docker compose down` when you are finished.

### Start without Docker

Stop any Compose instance using port 8000, then run the native launcher from the
checkout. It listens on the same loopback address and port.

```sh
uv run --locked --env-file .env python -m tensorstand
```

### Send a chat request

Run the SDK example from the shell where you generated the client key. The
example reads `TENSORSTAND_CLIENT_KEY` or prompts for it. It prints the HTTP
status, request ID, and completion. Each invocation makes one inference request,
which may incur provider charges. [SDK example](examples/openai_sdk_quickstart.py)

```sh
uv run --locked python examples/openai_sdk_quickstart.py
```

In your own client, use the Tensorstand gateway key and its configured model
alias.

```python
from os import environ

from openai import DefaultHttpxClient, OpenAI

with OpenAI(
    api_key=environ["TENSORSTAND_CLIENT_KEY"],
    base_url="http://127.0.0.1:8000/v1",
    max_retries=0,
    http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False),
) as client:
    completion = client.chat.completions.create(
        model="openai/default",
        messages=[{"role": "user", "content": "Say hello."}],
        max_completion_tokens=128,
    )
    print(completion.choices[0].message.content)
```

### Stream OpenAI text

```sh
uv run --offline --locked python examples/openai_sdk_quickstart.py --stream --max-completion-tokens 32
```

The example prints text deltas as they arrive and usage when available. Use
`--first-delta-only` to close the stream after the first text delta. A stream
that starts with HTTP 200 can still end early. Match its request ID to a
terminal record with `stream_outcome=completed` to confirm gateway completion.
[Streaming API contract](docs/API.md#streaming-response)

### Enable Anthropic

Keep the OpenAI settings and add these values to the gateway's `.env`.

| Setting | Value |
| --- | --- |
| `TENSORSTAND_ANTHROPIC_ENABLED` | Set to `true` to enable Anthropic. |
| `ANTHROPIC_API_KEY` | A separate Claude Console API key scoped to one workspace. |
| `TENSORSTAND_ANTHROPIC_MODEL` | The upstream Claude model ID for text-only Messages. Choose a model that returns plain text by default. |
| `TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS` | Optional output cap when the request omits `max_completion_tokens`. Defaults to `512`. |

Restart the native launcher or run `docker compose up -d --force-recreate --wait`
to load the settings. Select the Anthropic alias with the same client.

```sh
uv run --locked python examples/openai_sdk_quickstart.py --model anthropic/default
```

For a custom OpenAI alias, pass its configured value with `--model`.

## Supported API

`POST /v1/chat/completions` accepts authenticated text requests to one model
per enabled provider. OpenAI supports JSON and server-sent events (SSE).
Anthropic supports JSON. Prompts are forwarded to the selected upstream
provider. The gateway makes at most one upstream attempt per request.
[Request and response formats, limits, and errors](docs/API.md)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Docker or Compose is unavailable | Run `docker version` and `docker compose version`. Check that the local Docker engine is running. For WSL, check integration for your distribution. |
| Gateway fails to start or becomes unhealthy | Run `docker compose ps -a` and `docker compose logs --tail 30 gateway`. Check `.env` for missing values, placeholders, and shell overrides, then recreate the container. |
| Port 8000 is already in use | Stop the other local service before starting Tensorstand. |
| HTTP 401 `INVALID_API_KEY` | Use the plaintext gateway key that matches the digest in the gateway's configuration. |
| HTTP 400 `MODEL_NOT_CONFIGURED` | Check the model alias and whether its provider is enabled. |
| HTTP 422 `INVALID_REQUEST` or `UNSUPPORTED_FEATURE` | Check the text chat fields and provider-specific limits. [Request contract](docs/API.md#chat-request) |
| Provider error or timeout | Use the normalized error and request ID to check the provider status and timeout phase in the gateway log. [Error reference](docs/API.md#errors) |

### Find the request in the logs

The example prints `X-Tensorstand-Request-ID`. Use it to find the matching
`request.completed` or `request.failed` JSON event in the process stderr or
Compose logs. The same workflow covers non-streaming and streaming requests.
[Log commands and examples](docs/STREAMING_DIAGNOSTICS.md#find-a-request)

## Documentation

- [API reference](docs/API.md)
- [Gateway architecture](docs/ARCHITECTURE.md)
- [Credential management and gateway security](docs/SECURITY.md)
- [Streaming diagnostics and offline demo](docs/STREAMING_DIAGNOSTICS.md)

## Development checks

Automated tests use synthetic credentials and fake providers. Run the same
checks as GitHub Actions from the repository root.

```sh
uv sync --locked
uv run --offline --locked ruff format --check .
uv run --offline --locked ruff check .
uv run --offline --locked mypy
uv run --offline --locked coverage run --branch --source=tensorstand -m pytest -ra
uv run --offline --locked coverage report --show-missing
```

## Contributing

Bug fixes, documentation improvements, tests, and focused infrastructure
changes are welcome. [Contributing guide](CONTRIBUTING.md)

For bug reports, use this repository's **Issues** tab and include your OS and
shell, the failing step, and a sanitized error code or Tensorstand request ID
when available. Keep credentials, prompts, and completions private.

Report exploitable vulnerabilities through a private channel. [Security policy](SECURITY.md)

## License

Tensorstand uses the Apache License 2.0 (`Apache-2.0`). [License text](LICENSE)
