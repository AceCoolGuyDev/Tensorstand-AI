import json
import subprocess
import sys
from hashlib import sha256
from os import environ

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

from tensorstand.config import ConfigurationError, Settings
from tensorstand.main import create_app


def test_settings_defaults(configured_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TENSORSTAND_LOG_LEVEL")
    settings = Settings.from_environment()
    assert settings.log_level == "INFO"
    assert settings.model_alias == "openai/default"
    assert settings.openai_model == "configured-openai-model"
    assert (
        settings.connect_timeout_s,
        settings.read_timeout_s,
        settings.write_timeout_s,
        settings.pool_timeout_s,
        settings.total_deadline_s,
    ) == (5, 60, 10, 5, 75)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TENSORSTAND_OPENAI_MODEL", None),
        ("TENSORSTAND_OPENAI_MODEL", ""),
        ("TENSORSTAND_OPENAI_MODEL", "REPLACE_WITH_OPENAI_MODEL"),
        ("TENSORSTAND_OPENAI_MODEL", "https://private-host.example/v1"),
        ("TENSORSTAND_OPENAI_MODEL", "private model"),
        ("TENSORSTAND_MODEL_ALIAS", ""),
        ("TENSORSTAND_MODEL_ALIAS", "https://private-host.example/v1"),
        ("TENSORSTAND_MODEL_ALIAS", "private-model\n"),
        ("TENSORSTAND_CONNECT_TIMEOUT_S", "0"),
        ("TENSORSTAND_READ_TIMEOUT_S", "-1"),
        ("TENSORSTAND_WRITE_TIMEOUT_S", "nan"),
        ("TENSORSTAND_POOL_TIMEOUT_S", "+inf"),
        ("TENSORSTAND_TOTAL_DEADLINE_S", "invalid-timeout-canary"),
        ("TENSORSTAND_TOTAL_DEADLINE_S", ""),
    ],
)
def test_invalid_inference_configuration_fails_startup_safely(
    configured_env: None, monkeypatch: pytest.MonkeyPatch, name: str, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name) as error, TestClient(create_app()):
        pytest.fail("Invalid inference configuration let the app start")
    if value and len(value) > 3:
        assert value not in str(error.value)


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("TENSORSTAND_OPENAI_MODEL", "provider"),
        ("TENSORSTAND_MODEL_ALIAS", "provider"),
        ("TENSORSTAND_OPENAI_MODEL", "digest"),
        ("TENSORSTAND_MODEL_ALIAS", "digest"),
        ("TENSORSTAND_OPENAI_MODEL", "gateway"),
        ("TENSORSTAND_MODEL_ALIAS", "gateway"),
    ],
)
def test_model_configuration_cannot_expose_a_credential_in_logs(
    configured_env: None,
    monkeypatch: pytest.MonkeyPatch,
    provider_key: str,
    name: str,
    source: str,
) -> None:
    if source == "digest":
        secret = environ["TENSORSTAND_GATEWAY_KEY_SHA256"]
        value = secret.upper()
    else:
        secret = (
            provider_key
            if source == "provider"
            else sha256(b"configured-gateway-key-test-canary").hexdigest()
        )
        value = f"model-{secret}-suffix"
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name) as error:
        Settings.from_environment()
    assert secret not in str(error.value) and value not in str(error.value)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param("TENSORSTAND_GATEWAY_KEY_SHA256", None, id="missing-digest"),
        pytest.param("TENSORSTAND_GATEWAY_KEY_SHA256", "", id="empty-digest"),
        pytest.param("TENSORSTAND_GATEWAY_KEY_SHA256", "a" * 63, id="short-digest"),
        pytest.param("TENSORSTAND_GATEWAY_KEY_SHA256", "a" * 65, id="long-digest"),
        pytest.param("TENSORSTAND_GATEWAY_KEY_SHA256", "g" * 64, id="non-hex-digest"),
        pytest.param("TENSORSTAND_GATEWAY_KEY_SHA256", "a" * 64 + "\n", id="digest-newline"),
        pytest.param(
            "TENSORSTAND_GATEWAY_KEY_SHA256",
            "REPLACE_WITH_GENERATED_SHA256_DIGEST",
            id="example-digest",
        ),
        pytest.param("OPENAI_API_KEY", None, id="missing-provider-key"),
        pytest.param("OPENAI_API_KEY", "", id="empty-provider-key"),
        pytest.param("OPENAI_API_KEY", " \t", id="whitespace-provider-key"),
        pytest.param("OPENAI_API_KEY", "provider-format-canary\t", id="provider-key-with-tab"),
        pytest.param("OPENAI_API_KEY", "REPLACE_WITH_OPENAI_API_KEY", id="example-provider-key"),
    ],
)
def test_invalid_security_configuration_fails_startup(
    configured_env: None, monkeypatch: pytest.MonkeyPatch, variable: str, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)

    with pytest.raises(ConfigurationError, match=variable) as error:
        with TestClient(create_app()):
            pytest.fail("Invalid security configuration let the app start")

    if value and value.strip():
        assert value not in str(error.value)


@pytest.mark.parametrize("example_key", [b"<TENSORSTAND_CLIENT_KEY>", b""])
def test_digests_of_example_or_empty_credentials_are_refused(
    configured_env: None, monkeypatch: pytest.MonkeyPatch, example_key: bytes
) -> None:
    digest = sha256(example_key).hexdigest().upper()
    monkeypatch.setenv("TENSORSTAND_GATEWAY_KEY_SHA256", digest)

    with pytest.raises(ConfigurationError, match="TENSORSTAND_GATEWAY_KEY_SHA256") as error:
        with TestClient(create_app()):
            pytest.fail("An unsafe example credential let the app start")

    assert digest not in str(error.value)


def test_plaintext_gateway_key_is_never_loaded_from_environment(
    configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TENSORSTAND_GATEWAY_KEY_SHA256")
    monkeypatch.setenv("TENSORSTAND_CLIENT_KEY", sha256(b"plaintext-env-test-canary").hexdigest())

    with pytest.raises(ConfigurationError, match="TENSORSTAND_GATEWAY_KEY_SHA256"):
        with TestClient(create_app()):
            pytest.fail("The plaintext key acted as a fallback credential")


def test_config_rejects_using_the_same_client_and_provider_key(
    configured_env: None, monkeypatch: pytest.MonkeyPatch, provider_key: str
) -> None:
    monkeypatch.setenv("TENSORSTAND_GATEWAY_KEY_SHA256", sha256(provider_key.encode()).hexdigest())

    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY") as error:
        with TestClient(create_app()):
            pytest.fail("Gateway and upstream credentials were interchangeable")

    assert provider_key not in str(error.value)


def test_provider_secret_is_masked_and_unavailable_in_request_state(
    configured_env: None, provider_key: str
) -> None:
    settings = Settings.from_environment()
    assert settings.openai_api_key.get_secret_value() == provider_key
    assert provider_key not in repr(settings)
    assert provider_key not in json.dumps(jsonable_encoder(settings))

    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/healthz")
        ready = client.get("/readyz")
        schema = client.get("/openapi.json")
        assert not hasattr(app.state, "settings")
        assert not hasattr(app.state, "openai_api_key")

    assert health.json() == {"status": "ok"}
    assert ready.json() == {"status": "ready"}
    assert schema.status_code == 404
    assert provider_key not in health.text + ready.text + schema.text + json.dumps(app.openapi())


@pytest.mark.parametrize("variable", ["OPENAI_API_KEY", "TENSORSTAND_GATEWAY_KEY_SHA256"])
def test_launcher_logs_invalid_secret_configuration_without_its_value(
    configured_env: None, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    canary = "invalid-secret-config-test-canary value"
    monkeypatch.setenv(variable, canary)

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
    assert variable in entry["reason"]
    assert canary not in result.stdout + result.stderr
