import asyncio
import json
import subprocess
import sys
from unittest.mock import create_autospec

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

from tensorstand.config import ConfigurationError, Settings
from tensorstand.inference import InferenceService, ModelRoute
from tensorstand.main import create_app
from tensorstand.models import ChatRequest, RequestContext
from tensorstand.providers.openai import OpenAIProvider, validate_completion
from tests.fake_openai import FakeOpenAI, completion


def test_openai_only_startup_and_disabled_alias(
    configured_env: None, configured_gateway_key: str, provider_key: str
) -> None:
    upstream = FakeOpenAI(provider_key=provider_key, gateway_keys=(configured_gateway_key,))
    headers = {"Authorization": f"Bearer {configured_gateway_key}"}
    body = {"messages": [{"role": "user", "content": "Hello"}]}
    with TestClient(create_app(provider_transport=upstream)) as client:
        assert client.get("/readyz").status_code == 200
        for alias in ("anthropic/default", "unknown/default", "https://untrusted.invalid/v1"):
            response = client.post(
                "/v1/chat/completions", headers=headers, json=body | {"model": alias}
            )
            assert response.status_code == 400
            error = response.json()["error"]
            assert error["code"] == "MODEL_NOT_CONFIGURED"
            assert error["request_id"] == response.headers["X-Tensorstand-Request-ID"]
        assert upstream.attempts == []
        response = client.post(
            "/v1/chat/completions", headers=headers, json=body | {"model": "openai/default"}
        )
        assert response.status_code == 200
        assert response.json()["model"] == "openai/default"
        assert len(upstream.attempts) == 1


def test_disabled_anthropic_ignores_inactive_settings(
    configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENSORSTAND_ANTHROPIC_ENABLED", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "inactive key")
    monkeypatch.setenv("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "inactive limit")
    assert Settings.from_environment().anthropic is None


@pytest.mark.parametrize("limit", [None, "1", "8192"])
def test_anthropic_enabled_config_is_bounded_and_masked(
    anthropic_env: str, anthropic_key: str, monkeypatch: pytest.MonkeyPatch, limit: str | None
) -> None:
    if limit is not None:
        monkeypatch.setenv("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", limit)
    settings = Settings.from_environment()
    assert settings.anthropic is not None
    assert settings.anthropic.model == anthropic_env
    assert settings.anthropic.default_max_tokens == (512 if limit is None else int(limit))
    assert settings.anthropic.api_key.get_secret_value() == anthropic_key
    assert anthropic_key not in repr(settings) + json.dumps(jsonable_encoder(settings))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TENSORSTAND_ANTHROPIC_ENABLED", "enable-config-canary"),
        ("ANTHROPIC_API_KEY", None),
        ("ANTHROPIC_API_KEY", ""),
        ("ANTHROPIC_API_KEY", "private-invalid-anthropic-key\n"),
        ("ANTHROPIC_API_KEY", "REPLACE_WITH_ANTHROPIC_API_KEY"),
        ("TENSORSTAND_ANTHROPIC_MODEL", None),
        ("TENSORSTAND_ANTHROPIC_MODEL", "REPLACE_WITH_ANTHROPIC_MODEL"),
        ("TENSORSTAND_ANTHROPIC_MODEL", "https://untrusted.invalid/v1"),
        ("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", ""),
        ("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "0"),
        ("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "-1"),
        ("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "512.5"),
        ("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "8193"),
        ("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "private-invalid-limit"),
    ],
)
def test_invalid_anthropic_configuration_prevents_startup(
    anthropic_env: str, monkeypatch: pytest.MonkeyPatch, name: str, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name) as failure, TestClient(create_app()):
        pytest.fail("Invalid Anthropic configuration let the gateway start")
    if value and len(value) > 1:
        assert value not in str(failure.value)


@pytest.mark.parametrize("enabled", ["true", "false"])
def test_anthropic_alias_cannot_be_assigned_to_openai(
    anthropic_env: str, monkeypatch: pytest.MonkeyPatch, enabled: str
) -> None:
    monkeypatch.setenv("TENSORSTAND_ANTHROPIC_ENABLED", enabled)
    monkeypatch.setenv("TENSORSTAND_MODEL_ALIAS", "anthropic/default")
    with pytest.raises(ConfigurationError, match="TENSORSTAND_MODEL_ALIAS"):
        Settings.from_environment()


def test_anthropic_route_invokes_only_its_configured_adapter(anthropic_env: str) -> None:
    settings = Settings.from_environment()
    assert settings.anthropic is not None
    openai = create_autospec(OpenAIProvider, instance=True)
    anthropic = create_autospec(OpenAIProvider, instance=True)
    anthropic.complete.return_value = validate_completion(completion())
    service = InferenceService(
        {
            settings.model_alias: ModelRoute("openai", settings.openai_model),
            "anthropic/default": ModelRoute("anthropic", settings.anthropic.model),
        },
        {"openai": openai, "anthropic": anthropic},
    )
    request = ChatRequest.model_validate(
        {"model": "anthropic/default", "messages": [{"role": "user", "content": "Hello"}]}
    )
    context = RequestContext("req_alias_test")
    normalized = asyncio.run(service.complete(request, context))
    assert normalized.model == request.model
    assert (context.provider, context.model_alias, context.upstream_model) == (
        "anthropic",
        "anthropic/default",
        anthropic_env,
    )
    anthropic.complete.assert_awaited_once_with(request, model=anthropic_env, context=context)
    openai.complete.assert_not_awaited()


@pytest.mark.parametrize("source", ["gateway", "openai"])
def test_anthropic_key_must_be_distinct(
    anthropic_env: str,
    monkeypatch: pytest.MonkeyPatch,
    configured_gateway_key: str,
    provider_key: str,
    source: str,
) -> None:
    key = configured_gateway_key if source == "gateway" else provider_key
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY") as failure:
        Settings.from_environment()
    assert key not in str(failure.value)


@pytest.mark.parametrize(
    ("identifier", "source"),
    [
        ("TENSORSTAND_ANTHROPIC_MODEL", "anthropic"),
        ("TENSORSTAND_ANTHROPIC_MODEL", "openai"),
        ("TENSORSTAND_ANTHROPIC_MODEL", "gateway"),
        ("TENSORSTAND_MODEL_ALIAS", "anthropic"),
        ("TENSORSTAND_OPENAI_MODEL", "anthropic"),
    ],
)
def test_dual_provider_identifiers_cannot_expose_credentials(
    anthropic_env: str,
    anthropic_key: str,
    provider_key: str,
    configured_gateway_key: str,
    monkeypatch: pytest.MonkeyPatch,
    identifier: str,
    source: str,
) -> None:
    key = {"anthropic": anthropic_key, "openai": provider_key, "gateway": configured_gateway_key}[
        source
    ]
    monkeypatch.setenv(identifier, f"model-{key}-suffix")
    with pytest.raises(ConfigurationError, match=identifier) as failure:
        Settings.from_environment()
    assert key not in str(failure.value)


def test_launcher_sanitizes_bad_anthropic_configuration(
    anthropic_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    canary = "invalid-credential-canary private value"
    monkeypatch.setenv("ANTHROPIC_API_KEY", canary)
    result = subprocess.run(
        [sys.executable, "-m", "tensorstand", "--port", "0"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 1
    entry = json.loads(result.stderr)
    assert entry["event"] == "startup_failed"
    assert "ANTHROPIC_API_KEY" in entry["reason"]
    assert canary not in result.stdout + result.stderr
