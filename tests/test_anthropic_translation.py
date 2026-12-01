from time import time

import pytest

from tensorstand.errors import ErrorCode, GatewayError
from tensorstand.models import ChatRequest
from tensorstand.providers.anthropic import normalize_message, translate_request
from tests.fake_anthropic import MESSAGE_ID, message


@pytest.mark.parametrize(
    ("messages", "options", "system", "max_tokens"),
    [
        ([{"role": "user", "content": "Hello!"}], {}, None, 73),
        (
            [
                {"role": "system", "content": "  Answer concisely.\n"},
                {"role": "user", "content": "  First turn 😀\n"},
                {"role": "assistant", "content": "Earlier reply.\t"},
                {"role": "user", "content": "Now explain a gateway."},
            ],
            {"max_completion_tokens": 8192, "stream": False, "n": 1},
            "  Answer concisely.\n",
            8192,
        ),
    ],
)
def test_anthropic_request_translation_preserves_text_and_turns(
    messages: list[dict[str, str]],
    options: dict[str, object],
    system: str | None,
    max_tokens: int,
) -> None:
    request = ChatRequest.model_validate(
        {"model": "anthropic/default", "messages": messages, **options}
    )
    expected: dict[str, object] = {
        "model": "server-configured-model",
        "messages": messages if system is None else messages[1:],
        "max_tokens": max_tokens,
        "stream": False,
    }
    if system is not None:
        expected["system"] = system
    assert translate_request(request, model="server-configured-model", default_max_tokens=73) == (
        expected
    )


@pytest.mark.parametrize(
    "roles",
    [
        ["developer", "user"],
        ["user", "system", "user"],
        ["system", "system", "user"],
        ["system"],
        ["user", "user"],
        ["user", "assistant", "assistant", "user"],
        ["assistant", "user"],
        ["user", "assistant"],
    ],
)
def test_anthropic_rejects_histories_that_cannot_be_translated(roles: list[str]) -> None:
    request = ChatRequest.model_validate(
        {
            "model": "anthropic/default",
            "messages": [
                {"role": role, "content": f"Turn {index}"} for index, role in enumerate(roles)
            ],
        }
    )
    with pytest.raises(GatewayError) as failure:
        translate_request(request, model="server-configured-model", default_max_tokens=512)
    assert failure.value.code is ErrorCode.UNSUPPORTED_FEATURE


@pytest.mark.parametrize("temperature", [0, 0.5, 2])
def test_anthropic_rejects_explicit_temperature(temperature: int | float) -> None:
    request = ChatRequest.model_validate(
        {
            "model": "anthropic/default",
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": temperature,
        }
    )
    with pytest.raises(GatewayError) as failure:
        translate_request(request, model="server-configured-model", default_max_tokens=512)
    assert failure.value.code is ErrorCode.UNSUPPORTED_FEATURE


@pytest.mark.parametrize(
    ("stop_reason", "stop_sequence", "finish_reason"),
    [("end_turn", None, "stop"), ("max_tokens", None, "length"), ("stop_sequence", "\n\n", "stop")],
)
def test_normalization_preserves_id_and_text_and_uses_gateway_time(
    stop_reason: str, stop_sequence: str | None, finish_reason: str
) -> None:
    payload = message() | {
        "content": [
            {"type": "text", "text": "  First\n", "citations": None},
            {"type": "text", "text": "second 😀 ", "citations": []},
            {"type": "text", "text": "third\t"},
        ],
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "container": None,
        "diagnostics": None,
        "stop_details": None,
    }
    before = int(time())
    result = normalize_message(payload)
    assert type(result.created) is int and before <= result.created <= int(time())
    assert result.id == MESSAGE_ID
    assert result.object == "chat.completion"
    assert result.choices[0].model_dump() == {
        "index": 0,
        "message": {"role": "assistant", "content": "  First\nsecond 😀 third\t"},
        "finish_reason": finish_reason,
    }


@pytest.mark.parametrize("field", ["id", "type", "role", "model", "content", "stop_reason"])
def test_missing_required_message_fields_are_invalid(field: str) -> None:
    payload = message()
    del payload[field]
    with pytest.raises(GatewayError) as failure:
        normalize_message(payload)
    assert failure.value.code is ErrorCode.UPSTREAM_INVALID_RESPONSE


@pytest.mark.parametrize(
    "overrides",
    [
        {"error": {"type": "api_error"}},
        {"id": "  "},
        {"model": 4},
        {"type": "message_start"},
        {"role": "user"},
        {"content": "not an array"},
        {"content": [None]},
        {"content": [{"text": "Missing block type"}]},
        {"content": [{"type": "text", "text": 12}]},
        {"content": [{"type": "text", "text": "\ud800"}]},
        {"content": [{"type": "text", "text": "Plain", "citations": "bad"}]},
        {"stop_reason": None},
        {"stop_reason": 9},
        {"stop_reason": "  "},
        {"stop_reason": "stop_sequence"},
        {"stop_reason": "stop_sequence", "stop_sequence": ""},
        {"stop_sequence": "spurious"},
    ],
)
def test_malformed_message_fields_are_invalid(overrides: dict[str, object]) -> None:
    with pytest.raises(GatewayError) as failure:
        normalize_message(message() | overrides)
    assert failure.value.code is ErrorCode.UPSTREAM_INVALID_RESPONSE


@pytest.mark.parametrize(
    "stop_reason",
    ["tool_use", "pause_turn", "refusal", "model_context_window_exceeded", "future_stop_reason"],
)
def test_unsupported_stop_reasons_cannot_be_reported_as_success(stop_reason: str) -> None:
    with pytest.raises(GatewayError) as failure:
        normalize_message(message() | {"stop_reason": stop_reason})
    assert failure.value.code is ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE


@pytest.mark.parametrize(
    "overrides",
    [
        {"content": []},
        {"content": [{"type": "tool_use", "id": "toolu_example", "name": "test", "input": {}}]},
        {"content": [{"type": "thinking", "thinking": "", "signature": "opaque"}]},
        {"content": [{"type": "redacted_thinking", "data": "opaque"}]},
        {"content": [{"type": "image", "source": {"type": "url", "url": "https://example.test"}}]},
        {"content": [{"type": "text", "text": "Cited", "citations": [{"type": "page_location"}]}]},
        {"content": [{"type": "text", "text": "Signed", "signature": "opaque"}]},
        {"container": {"id": "container_example"}},
        {"diagnostics": {"cache_miss_reason": "opaque"}},
        {"stop_details": {"category": "general_harms", "explanation": None}},
        {"future_metadata": {"meaningful": True}},
    ],
)
def test_non_text_or_meaningful_metadata_is_unsupported(overrides: dict[str, object]) -> None:
    with pytest.raises(GatewayError) as failure:
        normalize_message(message() | overrides)
    assert failure.value.code is ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE


@pytest.mark.parametrize(
    ("details", "prompt_tokens"),
    [
        ({}, 20),
        ({"cache_creation_input_tokens": None, "cache_read_input_tokens": None}, 20),
        ({"cache_read_input_tokens": 5}, 25),
        ({"cache_creation_input_tokens": 11}, 31),
        (
            {
                "cache_read_input_tokens": 5,
                "cache_creation_input_tokens": 11,
                "cache_creation": {"ephemeral_5m_input_tokens": 9, "ephemeral_1h_input_tokens": 2},
                "output_tokens_details": {"thinking_tokens": 0},
                "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0},
                "inference_geo": "global",
                "service_tier": "standard",
                "speed": "standard",
            },
            36,
        ),
    ],
)
def test_usage_counts_cache_writes_and_reads_once(
    details: dict[str, object], prompt_tokens: int
) -> None:
    raw_usage = {"input_tokens": 20, "output_tokens": 13, **details}
    result = normalize_message(message() | {"usage": raw_usage})
    assert result.usage is not None
    assert result.usage.model_dump() == {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 13,
        "total_tokens": prompt_tokens + 13,
    }


@pytest.mark.parametrize("explicit_null", [False, True])
def test_absent_usage_has_no_fabricated_counts(explicit_null: bool) -> None:
    payload = message()
    if explicit_null:
        payload["usage"] = None
    else:
        del payload["usage"]
    assert "usage" not in normalize_message(payload).model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "bad_usage",
    [
        [],
        {},
        {"input_tokens": 20},
        {"output_tokens": 13},
        {"input_tokens": None, "output_tokens": 13},
        {"input_tokens": True, "output_tokens": 13},
        {"input_tokens": -1, "output_tokens": 13},
        {"input_tokens": 20, "output_tokens": 13.0},
        {"input_tokens": 20, "output_tokens": -1},
        {"input_tokens": 20, "output_tokens": 13, "cache_creation_input_tokens": True},
        {"input_tokens": 20, "output_tokens": 13, "cache_read_input_tokens": "10"},
        {"input_tokens": 20, "output_tokens": 13, "cache_read_input_tokens": -1},
        {"input_tokens": 20, "output_tokens": 13, "cache_creation": []},
        {
            "input_tokens": 20,
            "output_tokens": 13,
            "cache_creation": {"ephemeral_5m_input_tokens": 2},
        },
        {
            "input_tokens": 20,
            "output_tokens": 13,
            "cache_creation_input_tokens": 0,
            "cache_creation": {"ephemeral_1h_input_tokens": -1},
        },
        {
            "input_tokens": 20,
            "output_tokens": 13,
            "cache_creation_input_tokens": 4,
            "cache_creation": {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 1},
        },
        {"input_tokens": 20, "output_tokens": 13, "output_tokens_details": {"thinking_tokens": 14}},
    ],
)
def test_malformed_usage_is_invalid(bad_usage: object) -> None:
    with pytest.raises(GatewayError) as failure:
        normalize_message(message() | {"usage": bad_usage})
    assert failure.value.code is ErrorCode.UPSTREAM_INVALID_RESPONSE


@pytest.mark.parametrize(
    "details",
    [
        {"server_tool_use": {"web_search_requests": 1}},
        {"output_tokens_details": {"thinking_tokens": 1}},
    ],
)
def test_usage_cannot_hide_tool_calls_or_reasoning(details: dict[str, object]) -> None:
    payload = message() | {"usage": {"input_tokens": 20, "output_tokens": 13, **details}}
    with pytest.raises(GatewayError) as failure:
        normalize_message(payload)
    assert failure.value.code is ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE
