from hashlib import sha256
from os import environ
from typing import Never

import httpcore2
import pytest

from tests.fake_openai import UPSTREAM_MODEL


@pytest.fixture(autouse=True)
def isolate_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    # A developer's shell credentials must not affect fixture or subprocess startup.
    for name in list(environ):
        if name.startswith(("ANTHROPIC_", "OPENAI_", "TENSORSTAND_")):
            monkeypatch.delenv(name)

    def reject_network(*_args: object, **_kwargs: object) -> Never:
        pytest.fail("Automated tests must replace the real upstream network connection")

    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", reject_network)
    monkeypatch.setattr(httpcore2.SyncBackend, "connect_tcp", reject_network)


@pytest.fixture
def provider_key() -> str:
    return "provider-only-credential-test-canary-for-tensorstand"


@pytest.fixture
def configured_gateway_key() -> str:
    return sha256(b"configured-gateway-key-test-canary").hexdigest()


@pytest.fixture
def configured_env(
    monkeypatch: pytest.MonkeyPatch, provider_key: str, configured_gateway_key: str
) -> None:
    monkeypatch.setenv("TENSORSTAND_LOG_LEVEL", "INFO")
    monkeypatch.setenv(
        "TENSORSTAND_GATEWAY_KEY_SHA256", sha256(configured_gateway_key.encode()).hexdigest()
    )
    monkeypatch.setenv("OPENAI_API_KEY", provider_key)
    monkeypatch.setenv("TENSORSTAND_OPENAI_MODEL", UPSTREAM_MODEL)
    for name in (
        "TENSORSTAND_MODEL_ALIAS",
        "TENSORSTAND_CONNECT_TIMEOUT_S",
        "TENSORSTAND_READ_TIMEOUT_S",
        "TENSORSTAND_WRITE_TIMEOUT_S",
        "TENSORSTAND_POOL_TIMEOUT_S",
        "TENSORSTAND_TOTAL_DEADLINE_S",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def anthropic_key() -> str:
    return "anthropic-only-credential-test-canary-for-tensorstand"


@pytest.fixture
def anthropic_env(configured_env: None, monkeypatch: pytest.MonkeyPatch, anthropic_key: str) -> str:
    upstream_model = "configured-anthropic-model"
    monkeypatch.setenv("TENSORSTAND_ANTHROPIC_ENABLED", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", anthropic_key)
    monkeypatch.setenv("TENSORSTAND_ANTHROPIC_MODEL", upstream_model)
    return upstream_model
