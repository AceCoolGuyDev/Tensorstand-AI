import re
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from math import isfinite
from os import environ
from typing import Self

from pydantic import SecretStr

from .models import MAX_COMPLETION_TOKENS

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
DEMO_GATEWAY_DIGESTS = {sha256(key).hexdigest() for key in (b"", b"<TENSORSTAND_CLIENT_KEY>")}
MIN_GATEWAY_KEY_CHARS = 43
MODEL_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}"
ALIAS_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}"
ANTHROPIC_MODEL_ALIAS = "anthropic/default"
ANTHROPIC_MAX_TOKENS_ENV = "TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS"
ANTHROPIC_MAX_TOKENS_ERROR = (
    f"Set {ANTHROPIC_MAX_TOKENS_ENV} to an integer from 1 to {MAX_COMPLETION_TOKENS}."
)


class ConfigurationError(RuntimeError):
    """Startup configuration is missing or invalid."""


def read_timeout(name: str, default: float) -> float:
    try:
        return float(environ.get(name, default))
    except ValueError:
        raise ConfigurationError(f"Set {name} to a positive, finite number of seconds.") from None


def contains_gateway_key(identifier: str, digest: str) -> bool:
    # Model identifiers are bounded to 200 ASCII characters before this check.
    value = identifier.encode("ascii")
    expected = bytes.fromhex(digest)
    for start in range(len(value) - MIN_GATEWAY_KEY_CHARS + 1):
        for end in range(start + MIN_GATEWAY_KEY_CHARS, len(value) + 1):
            if compare_digest(sha256(value[start:end]).digest(), expected):
                return True
    return False


def validate_provider_key(secret: SecretStr, name: str, digest: str) -> str:
    key = secret.get_secret_value()
    if re.fullmatch(r"[!-~]+", key) is None or key == f"REPLACE_WITH_{name}":
        raise ConfigurationError(f"Set {name} to a provider credential without spaces.")
    if compare_digest(sha256(key.encode("ascii")).hexdigest(), digest):
        raise ConfigurationError(f"Set {name} to a credential distinct from the gateway key.")
    return key


@dataclass(frozen=True)
class AnthropicSettings:
    api_key: SecretStr
    model: str
    default_max_tokens: int = 512

    def __post_init__(self) -> None:
        if type(self.default_max_tokens) is not int or not (
            1 <= self.default_max_tokens <= MAX_COMPLETION_TOKENS
        ):
            raise ConfigurationError(ANTHROPIC_MAX_TOKENS_ERROR)

    @classmethod
    def from_environment(cls) -> Self | None:
        enabled = environ.get("TENSORSTAND_ANTHROPIC_ENABLED", "false").lower()
        if enabled == "false":
            return None
        if enabled != "true":
            raise ConfigurationError("Set TENSORSTAND_ANTHROPIC_ENABLED to true or false.")

        limit = environ.get(ANTHROPIC_MAX_TOKENS_ENV, str(cls.default_max_tokens))
        if re.fullmatch(r"[0-9]{1,4}", limit) is None:
            raise ConfigurationError(ANTHROPIC_MAX_TOKENS_ERROR)
        return cls(
            api_key=SecretStr(environ.get("ANTHROPIC_API_KEY", "")),
            model=environ.get("TENSORSTAND_ANTHROPIC_MODEL", ""),
            default_max_tokens=int(limit),
        )


@dataclass(frozen=True)
class Settings:
    log_level: str
    gateway_key_sha256: SecretStr
    openai_api_key: SecretStr
    openai_model: str
    model_alias: str = "openai/default"
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 60.0
    write_timeout_s: float = 10.0
    pool_timeout_s: float = 5.0
    total_deadline_s: float = 75.0
    anthropic: AnthropicSettings | None = None

    def __post_init__(self) -> None:
        if self.log_level not in LOG_LEVELS:
            raise ConfigurationError(
                f"Set TENSORSTAND_LOG_LEVEL to one of {', '.join(LOG_LEVELS)}."
            )

        digest = self.gateway_key_sha256.get_secret_value().lower()
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None or digest in DEMO_GATEWAY_DIGESTS:
            raise ConfigurationError(
                "Set TENSORSTAND_GATEWAY_KEY_SHA256 to the 64-character hex digest of a generated key."
            )

        openai_key = validate_provider_key(self.openai_api_key, "OPENAI_API_KEY", digest)
        provider_keys = [openai_key]
        identifiers = [
            ("TENSORSTAND_OPENAI_MODEL", self.openai_model, MODEL_ID_PATTERN),
            ("TENSORSTAND_MODEL_ALIAS", self.model_alias, ALIAS_PATTERN),
        ]
        if self.model_alias == ANTHROPIC_MODEL_ALIAS:
            raise ConfigurationError(
                "Choose a different TENSORSTAND_MODEL_ALIAS. This alias is reserved."
            )

        if self.anthropic is not None:
            anthropic_key = validate_provider_key(
                self.anthropic.api_key, "ANTHROPIC_API_KEY", digest
            )
            if compare_digest(anthropic_key, openai_key):
                raise ConfigurationError("Set ANTHROPIC_API_KEY to a distinct provider credential.")
            if any(key in ANTHROPIC_MODEL_ALIAS for key in (openai_key, anthropic_key)):
                raise ConfigurationError(
                    "Use OPENAI_API_KEY and ANTHROPIC_API_KEY values distinct from the Anthropic alias."
                )
            provider_keys.append(anthropic_key)
            identifiers.append(
                ("TENSORSTAND_ANTHROPIC_MODEL", self.anthropic.model, MODEL_ID_PATTERN)
            )

        for name, value, pattern in identifiers:
            if (
                re.fullmatch(pattern, value) is None
                or value in {"REPLACE_WITH_OPENAI_MODEL", "REPLACE_WITH_ANTHROPIC_MODEL"}
                or any(key in value for key in provider_keys)
                or digest in value.lower()
                or contains_gateway_key(value, digest)
            ):
                raise ConfigurationError(f"Set {name} to a valid, non-secret model identifier.")

        for name, timeout in (
            ("TENSORSTAND_CONNECT_TIMEOUT_S", self.connect_timeout_s),
            ("TENSORSTAND_READ_TIMEOUT_S", self.read_timeout_s),
            ("TENSORSTAND_WRITE_TIMEOUT_S", self.write_timeout_s),
            ("TENSORSTAND_POOL_TIMEOUT_S", self.pool_timeout_s),
            ("TENSORSTAND_TOTAL_DEADLINE_S", self.total_deadline_s),
        ):
            if not isfinite(timeout) or timeout <= 0:
                raise ConfigurationError(f"Set {name} to a positive, finite number of seconds.")

    @classmethod
    def from_environment(cls) -> Self:
        return cls(
            log_level=environ.get("TENSORSTAND_LOG_LEVEL", "INFO"),
            gateway_key_sha256=SecretStr(environ.get("TENSORSTAND_GATEWAY_KEY_SHA256", "")),
            openai_api_key=SecretStr(environ.get("OPENAI_API_KEY", "")),
            openai_model=environ.get("TENSORSTAND_OPENAI_MODEL", ""),
            model_alias=environ.get("TENSORSTAND_MODEL_ALIAS", cls.model_alias),
            connect_timeout_s=read_timeout("TENSORSTAND_CONNECT_TIMEOUT_S", cls.connect_timeout_s),
            read_timeout_s=read_timeout("TENSORSTAND_READ_TIMEOUT_S", cls.read_timeout_s),
            write_timeout_s=read_timeout("TENSORSTAND_WRITE_TIMEOUT_S", cls.write_timeout_s),
            pool_timeout_s=read_timeout("TENSORSTAND_POOL_TIMEOUT_S", cls.pool_timeout_s),
            total_deadline_s=read_timeout("TENSORSTAND_TOTAL_DEADLINE_S", cls.total_deadline_s),
            anthropic=AnthropicSettings.from_environment(),
        )
