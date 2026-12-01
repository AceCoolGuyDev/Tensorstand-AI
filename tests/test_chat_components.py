import asyncio
import json
from math import inf, nextafter
from unittest.mock import create_autospec

import pytest
from fastapi import Request
from pydantic import ValidationError

from tensorstand.errors import ErrorCode, GatewayError, gateway_error
from tensorstand.inference import InferenceService, ModelRoute
from tensorstand.models import ChatRequest, RequestContext
from tensorstand.providers.openai import OpenAIProvider, validate_completion
from tests.fake_openai import UPSTREAM_MODEL, USAGE, completion


@pytest.mark.parametrize(
    ("options", "valid"),
    [
        ({"temperature": nextafter(0, -inf)}, False),
        ({"temperature": 0.0}, True),
        ({"temperature": nextafter(0, inf)}, True),
        ({"temperature": nextafter(2, -inf)}, True),
        ({"temperature": 2.0}, True),
        ({"temperature": nextafter(2, inf)}, False),
        ({"max_completion_tokens": 0}, False),
        ({"max_completion_tokens": 1}, True),
        ({"max_completion_tokens": 2}, True),
        ({"max_completion_tokens": 8191}, True),
        ({"max_completion_tokens": 8192}, True),
        ({"max_completion_tokens": 8193}, False),
    ],
)
def test_request_numeric_limits(options: dict[str, object], valid: bool) -> None:
    data = {
        "model": "openai/default",
        "messages": [{"role": "user", "content": "hello"}],
        **options,
    }
    if valid:
        request = ChatRequest.model_validate(data)
        for field, value in options.items():
            assert getattr(request, field) == value
    else:
        with pytest.raises(ValidationError):
            ChatRequest.model_validate(data)


@pytest.mark.parametrize("reported_usage", [True, False])
def test_provider_parser_keeps_genuine_usage_and_finish_reason(reported_usage: bool) -> None:
    raw = completion(finish_reason="length")
    if not reported_usage:
        del raw["usage"]
    parsed = validate_completion(raw)

    assert parsed.choices[0].finish_reason == "length"
    if reported_usage:
        assert parsed.usage is not None and parsed.usage.model_dump() == USAGE
    else:
        assert parsed.usage is None


def test_model_resolution_allows_only_the_configured_alias() -> None:
    provider = create_autospec(OpenAIProvider, instance=True)
    provider.complete.return_value = validate_completion(completion())
    service = InferenceService(
        {"team/local": ModelRoute("openai", UPSTREAM_MODEL)}, {"openai": provider}
    )
    context = RequestContext(request_id="req_unit")
    data = {"messages": [{"role": "user", "content": "hello"}]}

    for model in ("openai/default", "https://example.invalid/v1"):
        with pytest.raises(GatewayError) as error:
            asyncio.run(
                service.complete(ChatRequest.model_validate(data | {"model": model}), context)
            )
        assert error.value.code is ErrorCode.MODEL_NOT_CONFIGURED
        assert context.provider is None
    provider.complete.assert_not_awaited()

    request = ChatRequest.model_validate(data | {"model": "team/local"})
    result = asyncio.run(service.complete(request, context))
    provider.complete.assert_awaited_once_with(request, model=UPSTREAM_MODEL, context=context)
    assert result.model == "team/local"
    assert (context.model_alias, context.upstream_model, context.provider) == (
        "team/local",
        UPSTREAM_MODEL,
        "openai",
    )


def test_error_translator_forwards_retry_after_only_for_a_rate_limit() -> None:
    context = RequestContext(request_id="req_unit")
    request = Request({"type": "http", "state": {"request_context": context}})
    response = asyncio.run(
        gateway_error(request, GatewayError(ErrorCode.UPSTREAM_UNAVAILABLE, retry_after="17"))
    )

    assert response.status_code == 502
    assert "retry-after" not in response.headers
    assert json.loads(bytes(response.body)) == {
        "error": {
            "type": "upstream_error",
            "code": "UPSTREAM_UNAVAILABLE",
            "message": "The configured AI provider is unavailable.",
            "request_id": "req_unit",
        }
    }
    assert (context.error_code, context.phase) == ("UPSTREAM_UNAVAILABLE", "upstream_response")
