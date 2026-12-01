"""Shared HTTP lifecycle and single-attempt policy for text completions."""

import re
from asyncio import CancelledError, create_task, timeout, wait
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from email.utils import format_datetime, parsedate_to_datetime

import httpx2
from pydantic import SecretStr

from ..config import Settings
from ..errors import ErrorCode, GatewayError
from ..json_payload import decode_json, media_type
from ..models import ChatCompletion, FailurePhase, RequestContext

MAX_UPSTREAM_BODY_BYTES = 4 * 1024 * 1024
TRANSPORT_PHASES = {
    httpx2.ConnectTimeout: FailurePhase.UPSTREAM_CONNECT,
    httpx2.ConnectError: FailurePhase.UPSTREAM_CONNECT,
    httpx2.ReadTimeout: FailurePhase.UPSTREAM_READ,
    httpx2.ReadError: FailurePhase.UPSTREAM_READ,
    httpx2.WriteTimeout: FailurePhase.UPSTREAM_WRITE,
    httpx2.WriteError: FailurePhase.UPSTREAM_WRITE,
    httpx2.PoolTimeout: FailurePhase.UPSTREAM_POOL,
}
CLIENT_ERROR_CODES = {
    400: ErrorCode.UPSTREAM_REJECTED_REQUEST,
    401: ErrorCode.UPSTREAM_AUTHENTICATION_FAILED,
    403: ErrorCode.UPSTREAM_AUTHENTICATION_FAILED,
    429: ErrorCode.UPSTREAM_RATE_LIMITED,
}


def safe_retry_after(headers: httpx2.Headers) -> str | None:
    values = headers.get_list("retry-after")
    if len(values) != 1:
        return None
    value = values[0]
    if re.fullmatch(r"[0-9]{1,10}", value):
        return value
    if len(value) == 29 and value.endswith(" GMT"):
        try:
            if format_datetime(parsedate_to_datetime(value), usegmt=True) == value:
                return value
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def status_error(response: httpx2.Response, api_key: str) -> GatewayError:
    status = response.status_code
    if 500 <= status <= 599:
        return GatewayError(ErrorCode.UPSTREAM_UNAVAILABLE)
    code = CLIENT_ERROR_CODES.get(status, ErrorCode.UPSTREAM_INVALID_RESPONSE)
    retry_after = safe_retry_after(response.headers) if status == 429 else None
    if retry_after is not None and api_key in retry_after:
        retry_after = None
    return GatewayError(code, retry_after=retry_after)


@asynccontextmanager
async def identity_body(response: httpx2.Response) -> AsyncIterator[AsyncIterator[bytes]]:
    # HTTPX2's aiter_bytes()/aiter_raw() also close the response at EOF. Read
    # identity-encoded bytes directly so completion_response owns that release.
    assert isinstance(response.stream, httpx2.AsyncByteStream)
    body = aiter(response.stream)
    try:
        yield body
    finally:
        if isinstance(body, AsyncGenerator):
            await body.aclose()


async def read_json_response(response: httpx2.Response) -> object:
    content_types = response.headers.get_list("content-type")
    if len(content_types) != 1:
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
    content_type = media_type(content_types[0])
    if content_type == "text/event-stream" or content_type.startswith(
        ("audio/", "image/", "video/")
    ):
        raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
    if (
        content_type != "application/json"
        or response.headers.get("content-encoding", "identity").lower() != "identity"
    ):
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)

    body = bytearray()
    async with identity_body(response) as chunks:
        async for chunk in chunks:
            if len(body) + len(chunk) > MAX_UPSTREAM_BODY_BYTES:
                raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
            body.extend(chunk)
    try:
        return decode_json(body)
    except (ValueError, RecursionError):
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE) from None


async def close_response(response: httpx2.Response) -> None:
    if response.is_closed:
        return
    # HTTPX2 marks the response closed before awaiting the transport release. Join
    # that release even if the client disconnects or the deadline fires during it.
    closing = create_task(response.aclose())
    cancellation = None
    while not closing.done():
        try:
            await wait((closing,))
        except CancelledError as exc:
            cancellation = exc
    if cancellation is not None:
        if not closing.cancelled():
            closing.exception()
        raise cancellation
    closing.result()


@asynccontextmanager
async def completion_response(
    client: httpx2.AsyncClient,
    *,
    url: str,
    payload: dict[str, object],
    api_key: SecretStr,
    context: RequestContext,
    accept: str = "application/json",
    headers: Mapping[str, str] | None = None,
) -> AsyncIterator[httpx2.Response]:
    credential = api_key.get_secret_value()
    try:
        # An explicit request keeps cookies and other shared client defaults off the wire.
        request = httpx2.Request(
            "POST",
            url,
            headers={
                **(headers or {}),
                "Authorization": f"Bearer {credential}",
                "Accept": accept,
                "Accept-Encoding": "identity",
            },
            json=payload,
        )
        response = await client.send(request, stream=True)
        try:
            context.upstream_status_code = response.status_code
            if response.status_code != 200:
                raise status_error(response, credential)
            yield response
        except BaseException:
            # Keep the primary provider error or cancellation if release also fails.
            with suppress(httpx2.CloseError):
                await close_response(response)
            raise
        else:
            await close_response(response)
    except httpx2.RequestError as exc:
        if isinstance(exc, httpx2.TimeoutException):
            code = ErrorCode.UPSTREAM_TIMEOUT
        elif isinstance(exc, httpx2.DecodingError):
            code = ErrorCode.UPSTREAM_INVALID_RESPONSE
        else:
            code = ErrorCode.UPSTREAM_CONNECTION_FAILED
        phase = next(
            (
                phase
                for error_type, phase in TRANSPORT_PHASES.items()
                if isinstance(exc, error_type)
            ),
            None,
        )
        raise GatewayError(code, phase=phase) from None


async def post_completion(
    client: httpx2.AsyncClient,
    *,
    url: str,
    payload: dict[str, object],
    api_key: SecretStr,
    total_deadline_s: float,
    context: RequestContext,
    normalize: Callable[[object], ChatCompletion],
    headers: Mapping[str, str] | None = None,
) -> ChatCompletion:
    deadline = timeout(total_deadline_s)
    try:
        async with (
            deadline,
            completion_response(
                client, url=url, payload=payload, api_key=api_key, context=context, headers=headers
            ) as response,
        ):
            credential = api_key.get_secret_value()
            completion = normalize(await read_json_response(response))
            if credential in completion.id or credential in completion.choices[0].message.content:
                raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
            return completion
    except TimeoutError:
        phase = FailurePhase.UPSTREAM_DEADLINE if deadline.expired() else None
        raise GatewayError(ErrorCode.UPSTREAM_TIMEOUT, phase=phase) from None


@asynccontextmanager
async def upstream_client(
    config: Settings, transport: httpx2.AsyncBaseTransport | None = None
) -> AsyncIterator[httpx2.AsyncClient]:
    phase_timeouts = httpx2.Timeout(
        connect=config.connect_timeout_s,
        read=config.read_timeout_s,
        write=config.write_timeout_s,
        pool=config.pool_timeout_s,
    )
    client = None
    async with AsyncExitStack() as resources:
        try:
            if transport is None:
                transport = httpx2.AsyncHTTPTransport(retries=0, trust_env=False)
            client = httpx2.AsyncClient(
                transport=transport, timeout=phase_timeouts, follow_redirects=False, trust_env=False
            )
            await resources.enter_async_context(client)
        except Exception:
            # A failed context entry does not trigger the client's normal context exit.
            with suppress(Exception):
                if client is not None:
                    await client.aclose()
                elif transport is not None:
                    await transport.aclose()
            raise RuntimeError("Could not initialize the upstream HTTP client.") from None
        yield client
