import asyncio
import json
import logging
import subprocess
import sys
from base64 import urlsafe_b64encode
from collections.abc import AsyncIterator
from hashlib import sha256, shake_256
from textwrap import dedent
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tensorstand import auth
from tensorstand.main import create_app
from tensorstand.request_logging import JsonFormatter
from tests.fake_openai import FakeOpenAI, completion

GATEWAY_KEY = urlsafe_b64encode(sha256(b"gateway-client-key-test-canary").digest()).rstrip(b"=")
GATEWAY_DIGEST = sha256(GATEWAY_KEY).digest()
OTHER_KEY = sha256(b"different-client-key-test-canary").hexdigest().encode("ascii")
LONG_KEY = shake_256(b"long-client-key-test-canary").hexdigest(129).encode("ascii")
AUTHORIZATION = ("Authorization", f"Bearer {GATEWAY_KEY.decode('ascii')}")
CHAT_PATH = "/v1/chat/completions"
PROMPT = "private-prompt-test-canary"
COMPLETION = "private-completion-test-canary"
ERROR_PROMPT = "private-failing-prompt-test-canary"
EXCEPTION_PROMPT = "private-exception-prompt-test-canary"
UPSTREAM_EXCEPTION = "private-upstream-exception-test-canary"
UPSTREAM_ERROR = "private-upstream-response-test-canary"


def chat_payload(prompt: str = PROMPT) -> dict[str, object]:
    return {"model": "openai/default", "messages": [{"role": "user", "content": prompt}]}


@pytest.mark.parametrize("scheme", [b"Bearer ", b"bEaReR   "])
def test_gateway_digest_matches_the_intended_key(scheme: bytes) -> None:
    assert auth.valid_gateway_key([(b"authorization", scheme + GATEWAY_KEY)], GATEWAY_DIGEST)
    assert not auth.valid_gateway_key([(b"authorization", scheme + OTHER_KEY)], GATEWAY_DIGEST)


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param([], id="missing"),
        pytest.param([(b"authorization", b"")], id="empty-header"),
        pytest.param([(b"authorization", b"Bearer")], id="missing-token"),
        pytest.param([(b"authorization", b"Bearer ")], id="empty-token"),
        pytest.param([(b"authorization", GATEWAY_KEY)], id="missing-scheme"),
        pytest.param([(b"authorization", b"Basic " + GATEWAY_KEY)], id="wrong-scheme"),
        pytest.param([(b"authorization", b"Bearer\t" + GATEWAY_KEY)], id="tab-separator"),
        pytest.param([(b"authorization", b"Bearer " + GATEWAY_KEY + b" ")], id="trailing-space"),
        pytest.param([(b"authorization", b"Bearer " + GATEWAY_KEY + b" token")], id="extra-token"),
        pytest.param([(b"authorization", b"Bearer " + GATEWAY_KEY + b"\xff")], id="non-ascii"),
        pytest.param(
            [(b"authorization", b"Bearer " + GATEWAY_KEY + b", Bearer " + GATEWAY_KEY)],
            id="combined-headers",
        ),
        pytest.param(
            [(b"authorization", b"Bearer " + GATEWAY_KEY), (b"Authorization", b"")],
            id="duplicate-headers",
        ),
        pytest.param([(b"cookie", b"api_key=" + GATEWAY_KEY)], id="cookie-only"),
    ],
)
def test_invalid_authorization_headers_are_rejected(headers: list[tuple[bytes, bytes]]) -> None:
    assert not auth.valid_gateway_key(headers, GATEWAY_DIGEST)


@pytest.mark.parametrize(
    ("scheme", "key", "accepted"),
    [
        pytest.param(b"Bearer ", GATEWAY_KEY[:-1], False, id="too-short"),
        pytest.param(b"Bearer ", GATEWAY_KEY, True, id="minimum-token"),
        pytest.param(b"Bearer ", LONG_KEY[:256], True, id="maximum-token"),
        pytest.param(b"Bearer ", LONG_KEY[:257], False, id="oversized-token"),
        pytest.param(b"Bearer" + b" " * 463, GATEWAY_KEY, True, id="maximum-header"),
        pytest.param(b"Bearer" + b" " * 464, GATEWAY_KEY, False, id="oversized-header"),
    ],
)
def test_gateway_key_and_header_lengths_are_enforced(
    scheme: bytes, key: bytes, accepted: bool
) -> None:
    assert (
        auth.valid_gateway_key([(b"authorization", scheme + key)], sha256(key).digest()) == accepted
    )


def test_gateway_key_is_rejected_without_a_configured_digest() -> None:
    assert not auth.valid_gateway_key([(b"authorization", b"Bearer " + GATEWAY_KEY)], None)


@pytest.fixture
def chat_gateway(
    configured_env: None, monkeypatch: pytest.MonkeyPatch, provider_key: str
) -> tuple[FastAPI, FakeOpenAI]:
    upstream = FakeOpenAI(
        provider_key=provider_key, gateway_keys=(GATEWAY_KEY.decode(), OTHER_KEY.decode())
    )
    monkeypatch.setenv("TENSORSTAND_GATEWAY_KEY_SHA256", GATEWAY_DIGEST.hex().upper())
    return create_app(provider_transport=upstream), upstream


def assert_authentication_error(response: httpx2.Response) -> str:
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    request_id = response.headers["x-tensorstand-request-id"]
    assert request_id.startswith("req_")
    assert UUID(request_id.removeprefix("req_")).version == 4
    assert response.headers["x-request-id"] == request_id
    assert response.json() == {
        "error": {
            "type": "authentication_error",
            "code": "INVALID_API_KEY",
            "message": "Invalid or missing API key.",
            "request_id": request_id,
        }
    }
    return request_id


@pytest.mark.parametrize(
    ("headers", "params", "extra"),
    [
        pytest.param([], {}, {}, id="missing"),
        pytest.param([("Authorization", f"Bearer {OTHER_KEY.decode()}")], {}, {}, id="wrong-key"),
        pytest.param([("Authorization", "Bearer ")], {}, {}, id="empty-bearer"),
        pytest.param([("Authorization", GATEWAY_KEY.decode())], {}, {}, id="malformed"),
        pytest.param([("Authorization", f"Basic {GATEWAY_KEY.decode()}")], {}, {}, id="scheme"),
        pytest.param([AUTHORIZATION, AUTHORIZATION], {}, {}, id="duplicate"),
        pytest.param([], {"api_key": GATEWAY_KEY.decode()}, {}, id="query-only"),
        pytest.param([], {}, {"api_key": GATEWAY_KEY.decode()}, id="body-only"),
        pytest.param([("Cookie", f"api_key={GATEWAY_KEY.decode()}")], {}, {}, id="cookie-only"),
    ],
)
def test_unauthorized_chat_never_dispatches(
    chat_gateway: tuple[FastAPI, FakeOpenAI],
    caplog: pytest.LogCaptureFixture,
    headers: list[tuple[str, str]],
    params: dict[str, str],
    extra: dict[str, str],
) -> None:
    app, upstream = chat_gateway
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH, headers=headers, params=params, json=chat_payload() | extra
        )

    request_id = assert_authentication_error(response)
    assert not upstream.attempts
    (record,) = [record for record in caplog.records if record.name == "tensorstand.requests"]
    entry = json.loads(JsonFormatter().format(record))
    assert (entry["event"], entry["request_id"], entry["status_code"]) == (
        "request.failed",
        request_id,
        401,
    )
    assert (entry["error_code"], entry["phase"]) == ("INVALID_API_KEY", "authentication")
    assert "provider" not in entry
    assert GATEWAY_KEY.decode() not in caplog.text + response.text + repr(entry)


def test_slash_variants_do_not_reflect_query_credentials(
    chat_gateway: tuple[FastAPI, FakeOpenAI],
) -> None:
    app, upstream = chat_gateway
    client_key = GATEWAY_KEY.decode("ascii")
    with TestClient(app) as client:
        response = client.post(
            f"{CHAT_PATH}/", params={"api_key": client_key}, follow_redirects=False
        )

    assert response.status_code == 404
    assert client_key not in response.text + repr(response.headers)
    assert not upstream.attempts


def test_authentication_precedes_body_parsing(chat_gateway: tuple[FastAPI, FakeOpenAI]) -> None:
    app, upstream = chat_gateway
    headers = [("Content-Type", "application/json")]
    reads = 0

    async def malformed_body() -> AsyncIterator[bytes]:
        nonlocal reads
        reads += 1
        yield b"{"

    async def run() -> tuple[httpx2.Response, httpx2.Response]:
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app), base_url="http://gateway"
            ) as client,
        ):
            blocked = await client.post(CHAT_PATH, headers=headers, content=malformed_body())
            assert reads == 0
            malformed = await client.post(
                CHAT_PATH, headers=[*headers, AUTHORIZATION], content=malformed_body()
            )
            return blocked, malformed

    blocked, malformed = asyncio.run(run())
    assert_authentication_error(blocked)
    assert malformed.status_code == 422
    assert malformed.json()["error"]["code"] == "INVALID_REQUEST"
    assert reads == 1
    assert not upstream.attempts


def test_authenticated_chat_dispatches_once_with_the_original_request_id(
    chat_gateway: tuple[FastAPI, FakeOpenAI],
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, upstream = chat_gateway
    with caplog.at_level(logging.INFO, logger="tensorstand.requests"), TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=[AUTHORIZATION], json=chat_payload())

    assert response.status_code == 200
    assert response.json() == completion() | {"model": "openai/default"}
    assert len(upstream.attempts) == 1
    (record,) = [record for record in caplog.records if record.name == "tensorstand.requests"]
    entry = json.loads(JsonFormatter().format(record))
    assert entry["request_id"] == response.headers["x-tensorstand-request-id"]
    assert entry["request_id"] == response.headers["x-request-id"]


def test_provider_key_does_not_authenticate_to_the_gateway(
    chat_gateway: tuple[FastAPI, FakeOpenAI], provider_key: str
) -> None:
    app, upstream = chat_gateway
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH, headers={"Authorization": f"Bearer {provider_key}"}, json=chat_payload()
        )

    assert_authentication_error(response)
    assert provider_key not in response.text
    assert not upstream.attempts


def test_gateway_key_rotation_takes_effect_on_restart(
    chat_gateway: tuple[FastAPI, FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, upstream = chat_gateway
    replacement = ("Authorization", f"Bearer {OTHER_KEY.decode('ascii')}")
    body = chat_payload()
    with TestClient(app) as client:
        monkeypatch.setenv("TENSORSTAND_GATEWAY_KEY_SHA256", sha256(OTHER_KEY).hexdigest())
        original = client.post(CHAT_PATH, headers=[AUTHORIZATION], json=body)
        assert original.status_code == 200
        assert_authentication_error(client.post(CHAT_PATH, headers=[replacement], json=body))
        assert len(upstream.attempts) == 1

    with TestClient(app) as restarted:
        assert_authentication_error(restarted.post(CHAT_PATH, headers=[AUTHORIZATION], json=body))
        assert len(upstream.attempts) == 1
        rotated = restarted.post(CHAT_PATH, headers=[replacement], json=body)
        assert rotated.status_code == 200

    assert len(upstream.attempts) == 2
    assert (upstream.opened, upstream.closed) == (2, 2)


def test_request_logs_and_errors_hide_secrets_and_content_even_in_debug_mode(
    chat_gateway: tuple[FastAPI, FakeOpenAI],
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    provider_key: str,
) -> None:
    app, upstream = chat_gateway
    app.debug = True
    monkeypatch.setenv("TENSORSTAND_LOG_LEVEL", "DEBUG")
    invalid_header = f"Bearer {OTHER_KEY.decode('ascii')}"
    cookie = "private-request-cookie-test-canary"

    def reply(request: httpx2.Request) -> httpx2.Response:
        prompt = json.loads(request.content)["messages"][0]["content"]
        if prompt == ERROR_PROMPT:
            return httpx2.Response(503, text=f"{UPSTREAM_ERROR} {provider_key} {prompt}")
        if prompt == EXCEPTION_PROMPT:
            raise RuntimeError(f"{UPSTREAM_EXCEPTION} {provider_key} {prompt}")
        return httpx2.Response(200, json=completion(text=COMPLETION))

    upstream.reply = reply
    logger = logging.getLogger("tensorstand.requests")
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    try:
        with (
            caplog.at_level(logging.DEBUG, logger="tensorstand"),
            caplog.at_level(logging.INFO, logger="tensorstand.requests"),
            TestClient(app) as client,
        ):
            denied = client.post(
                CHAT_PATH,
                headers={"Authorization": invalid_header, "Cookie": f"session={cookie}"},
                json=chat_payload(),
            )
            assert not upstream.attempts
            success = client.post(CHAT_PATH, headers=[AUTHORIZATION], json=chat_payload())
            rejected = client.post(
                CHAT_PATH, headers=[AUTHORIZATION], json=chat_payload(ERROR_PROMPT)
            )
            failed = client.post(
                CHAT_PATH, headers=[AUTHORIZATION], json=chat_payload(EXCEPTION_PROMPT)
            )
    finally:
        logger.removeHandler(handler)
        handler.close()
    captured = capsys.readouterr()

    assert_authentication_error(denied)
    assert success.status_code == 200
    assert success.json()["choices"][0]["message"]["content"] == COMPLETION
    assert (rejected.status_code, failed.status_code) == (502, 500)
    responses = (denied, success, rejected, failed)
    ids = [response.headers["x-tensorstand-request-id"] for response in responses]
    assert len(set(ids)) == len(responses)
    for response in (denied, rejected, failed):
        assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert len(upstream.attempts) == 3

    records = [record for record in caplog.records if record.name == "tensorstand.requests"]
    entries = [json.loads(JsonFormatter().format(record)) for record in records]
    assert [json.loads(line) for line in captured.err.splitlines()] == entries
    assert [entry["request_id"] for entry in entries] == ids
    assert [entry["status_code"] for entry in entries] == [401, 200, 502, 500]
    assert [entry["event"] for entry in entries] == [
        "request.failed",
        "request.completed",
        "request.failed",
        "request.failed",
    ]
    assert [entry.get("error_code") for entry in entries] == [
        "INVALID_API_KEY",
        None,
        "UPSTREAM_UNAVAILABLE",
        "INTERNAL_ERROR",
    ]
    assert all(entry["route"] == CHAT_PATH for entry in entries)
    payload = denied.text + rejected.text + failed.text + repr([r.headers for r in responses])
    diagnostics = captured.out + captured.err + caplog.text + repr([r.__dict__ for r in records])
    for canary in (
        GATEWAY_KEY.decode("ascii"),
        OTHER_KEY.decode("ascii"),
        GATEWAY_DIGEST.hex(),
        provider_key,
        AUTHORIZATION[1],
        invalid_header,
        cookie,
        PROMPT,
        ERROR_PROMPT,
        EXCEPTION_PROMPT,
        UPSTREAM_EXCEPTION,
        UPSTREAM_ERROR,
    ):
        assert canary not in payload + diagnostics + success.text
    assert COMPLETION not in payload + diagnostics


def test_http_client_and_sdk_debug_logging_is_suppressed() -> None:
    script = dedent("""\
        import logging
        from logging.config import dictConfig

        import httpx2

        from tensorstand.request_logging import logging_config

        dictConfig(logging_config('DEBUG'))
        logging.getLogger('tensorstand').debug('debug probe', extra={'event': 'debug_probe'})
        for name in ('openai', 'httpcore', 'httpcore2', 'httpx', 'httpx2'):
            logging.getLogger(name).setLevel(logging.DEBUG)
            logging.getLogger(name + '.transport').debug(
                'private-wire-test-canary', extra={'reason': 'private-wire-test-canary'}
            )
        logging.getLogger('other_library').warning(
            'private-wire-test-canary',
            extra={'event': 'private-wire-test-canary', 'reason': 'private-wire-test-canary'},
        )
        with httpx2.Client(transport=httpx2.MockTransport(lambda _: httpx2.Response(200))) as client:
            client.get('https://openai.invalid/?token=private-wire-test-canary').raise_for_status()
        """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=10, check=True
    )

    assert "private-wire-test-canary" not in result.stdout + result.stderr
    entries = [json.loads(line) for line in result.stderr.splitlines()]
    assert [(entry["logger"], entry["event"]) for entry in entries] == [
        ("tensorstand", "debug_probe"),
        ("other_library", "server_event"),
    ]
