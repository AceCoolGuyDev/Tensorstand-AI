# Security policy

## Supported versions

The current developer preview on `main` is the only maintained branch for
security fixes. Include the commit SHA when reporting a problem. Tensorstand is
experimental software for local evaluation and has no production certification.

## Reporting a vulnerability

Keep exploitable vulnerabilities out of public issues, pull requests, and
discussions. To report privately through GitHub, select **Report a vulnerability**
under **Security and quality → Advisories**. If the form is unavailable, use
an existing verified private channel with a maintainer or hold the details
until a private route is published here. [GitHub private reporting instructions](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)

Include the following in a private report.

- Affected version or commit, deployment method, and relevant configuration with secrets removed.
- Expected and observed behavior, security impact, and any prerequisites.
- Steps to reproduce on a local instance you control, using synthetic credentials and data.
- Sanitized evidence such as the Tensorstand request ID, error code, and relevant log fields.

Remove credentials, gateway digests, authorization headers, private prompts and
completions, and personal data from attachments and logs.

## Coordinated disclosure

Maintainers will investigate private reports, communicate findings and next steps,
and work with reporters on disclosure timing. Please keep details private while
that work is underway. Follow-up and remediation depend on the finding and
maintainer availability.

## Security boundaries

- **Gateway authentication.** `POST /v1/chat/completions` verifies a Tensorstand
  Bearer key against a configured SHA-256 digest before reading the request body.
  `/healthz` and `/readyz` are unauthenticated local probes.
- **Credential separation.** The client holds the plaintext gateway key. The
  gateway loads its digest and provider keys from server-side environment
  configuration, typically from an ignored `.env`. Each upstream request uses
  only the selected provider's key. Client authorization headers and cookies
  stay at the gateway.
- **Request validation.** The gateway limits chat request bodies to 256 KiB,
  validates the text chat schema, and resolves configured model aliases before
  dispatch.
- **Fixed destinations.** Provider adapters use fixed HTTPS endpoints. The
  upstream HTTP client verifies TLS and disables redirects and environment proxies.
- **Diagnostics and errors.** The standard launcher emits allowlisted diagnostic
  fields such as request IDs, status, and timings. Request diagnostics omit
  credentials, prompts, completions, and raw provider error bodies. The gateway
  classifies failures with stable error codes and bounds forwarded error metadata.
- **Inference attempts.** The gateway makes at most one upstream attempt per
  inference request, with automatic retries and fallback disabled.
- **Local binding.** The supplied Docker Compose configuration publishes
  `127.0.0.1:8000` on the host. The native launcher also defaults to loopback.

For credential storage, rotation, and diagnostic details, see the
[gateway security documentation](docs/SECURITY.md).

## Known limitations

- The preview assumes one application on a trusted local host. Local administrators
  and anyone with Docker control can access process or container configuration.
- A single shared gateway key grants the same access to every holder. Per-client
  keys, tenant isolation, and gateway-side rate limits and quotas are outside the
  preview's scope. The local listener uses HTTP without built-in inbound TLS.
- The selected provider receives the chat messages needed for inference. Use only
  data you are authorized to send to that provider.
- The preview has no enterprise security certification or guaranteed production SLA.
