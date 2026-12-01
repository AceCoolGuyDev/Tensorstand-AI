"""Deterministic Messages API reply for the injected transport."""

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANSWER = "private-anthropic-completion-test-canary"
MESSAGE_ID = "msg_tensorstand_fake"


def message(*, text: str = ANSWER) -> dict[str, object]:
    return {
        "id": MESSAGE_ID,
        "type": "message",
        "role": "assistant",
        "model": "provider-reported-anthropic-model",
        "content": [{"type": "text", "text": text, "citations": None}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 13},
    }
