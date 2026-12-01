# Contributing to Tensorstand

Tensorstand is a self-hosted developer-preview AI gateway for authenticated text
chat and local request diagnostics. Bug fixes, documentation improvements, tests,
and focused infrastructure changes are welcome. Prioritize changes that make the
gateway more useful and reliable for developers.

## Getting started

Use Python 3.12 or newer and uv. Run `uv sync --locked` from the repository root
to install the locked development dependencies. The quickstart covers installation,
local `.env` setup, and starting the gateway with Docker Compose. Follow the block
for your shell, using PowerShell on Windows and the Bash blocks in WSL, Linux, or
macOS. [Quickstart and shell setup](README.md#quickstart)

For a native launch, use the Python launcher with your local `.env` file.
The automated checks use synthetic credentials and fake providers. You can run
them without starting the gateway. [Native launcher](README.md#start-without-docker)

## Development workflow

1. Check this repository's **Issues** and **Pull requests** tabs for related work.
2. Open an issue to discuss substantial features or API changes. Small fixes,
   including straightforward documentation corrections, can go straight to a pull request.
3. Fork the repository and clone your fork.
4. Create a focused branch from `main`.
5. Make the change and update any affected documentation.
6. Add relevant tests for new behavior or regression fixes.
7. Run the formatter check, lint, type check, and tests below.
8. Open a pull request against `main`.
9. Respond to review feedback and update the branch as needed.

## Quality standards

- Use Python type annotations consistent with the existing code and strict mypy
  settings. Keep code readable and maintainable.
- Cover behavior changes and regression fixes with tests. Add dependencies only
  when the change requires them. Keep pull requests focused on their stated purpose.
- Preserve the documented API contract, including normalized provider errors and
  streaming behavior. Verify stream completion, upstream cleanup, and cancellation
  when changing streaming code. [API contract](docs/API.md)
- Keep credentials in their intended client or server configuration. Keep secrets,
  private prompts and completions, and raw upstream error bodies out of logs,
  fixtures, and pull requests.
- Verify any commands and links changed in the documentation.

## Checks and tests

Run the same commands used by GitHub Actions from the repository root.

```sh
uv sync --locked
uv run --offline --locked ruff format --check .
uv run --offline --locked ruff check .
uv run --offline --locked mypy
uv run --offline --locked coverage run --branch --source=tensorstand -m pytest -ra
uv run --offline --locked coverage report --show-missing
```

- Unit tests cover configuration, validation, and provider parsing.
- Mock provider integration tests exercise gateway requests, provider routing,
  and response normalization with fake transports.
- Fault-injection tests exercise timeouts, network failures, and provider errors.
- Streaming tests exercise SSE parsing, normal and interrupted streams, and
  cancellation. SDK network tests use an ephemeral loopback server.
- Security tests exercise Bearer authentication, credential separation, and
  the handling of sensitive data in logs and errors.

Use synthetic credentials and mock providers in automated tests. The suite runs
without real API keys or paid inference. GitHub Actions runs the checks on pull
requests and pushes to `main`, using Ubuntu with Python 3.12 and 3.14.
[Test suite](tests/) · [CI workflow](.github/workflows/ci.yml)

## Pull request expectations

Describe what changed and why, link the related issue if there is one, and list
the checks and tests you ran. Call out any breaking API changes and any security
or performance implications.

## Security

Use the private reporting process for exploitable vulnerabilities. Keep their
details out of public issues and pull requests. [Security policy](SECURITY.md)

## Licensing

Contributions intentionally submitted for inclusion in Tensorstand are governed
by the Apache License 2.0 contribution terms in Section 5. Submit only material
you have the right to contribute and preserve applicable third-party notices.
[Apache License 2.0](LICENSE)

## Community conduct

Treat contributors with respect. Keep feedback constructive, specific, and focused
on the work.
