import asyncio
import json
import re
from importlib import import_module
from pathlib import Path
from runpy import run_path

import pytest

from tensorstand.request_logging import JsonFormatter
from tests.fake_openai import DONE, sse_event, stream_chunk

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "streaming-diagnostics"
ARGUMENT_CANARY = "private-tool-argument-demo-canary"


def test_tool_demo_correlates_interruption_without_logging_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.syspath_prepend(str(DEMO_DIR))
    run_path(str(DEMO_DIR / "run_demo.py"), run_name="__main__")

    output = capsys.readouterr()
    completed = output.out.split("\nComplete tool call\n")[1].split("\n\n")[0]
    interrupted = output.out.split("\nInterrupted tool arguments\n")[1].split("\n\n")[0]
    standard = output.out.split("\nTool stream with standard decoder\n")[1]

    assert "fragments=3 | finish=tool_calls" in completed
    assert "strict_json_valid=True | strict_schema_valid=True | executed=1" in completed
    assert "SSE         [DONE] received" in completed

    assert "Client      HTTP 200" in interrupted
    assert "SSE         [DONE] missing" in interrupted
    assert "fragments=2 | finish=missing" in interrupted
    assert "partial_schema_valid=True" in interrupted
    assert "strict_json_valid=False | strict_schema_valid=False | executed=0" in interrupted
    assert "error_code=UPSTREAM_UNSUPPORTED_RESPONSE" in standard

    fmt = JsonFormatter()
    logs = [
        fmt.format(record) for record in caplog.records if record.name == "tensorstand.requests"
    ]
    assert len(logs) == 6
    assert all(ARGUMENT_CANARY not in log for log in logs)
    assert ARGUMENT_CANARY not in output.out + output.err + caplog.text
    records = [json.loads(log) for log in logs]

    for case, record in zip((completed, interrupted, standard), records[-3:], strict=True):
        assert re.findall(r"(?:Response ID|Log ID) +(req_[0-9a-f]+)", case) == [
            record["request_id"],
            record["request_id"],
        ]

    record = records[-2]
    assert (record["status_code"], record["upstream_status_code"]) == (200, 200)
    assert (record["event"], record["stream_outcome"], record["chunks_forwarded"]) == (
        "request.failed",
        "incomplete",
        3,
    )
    assert (record["error_code"], record["phase"], record["stream_stage"]) == (
        "UPSTREAM_CONNECTION_FAILED",
        "upstream_read",
        "body",
    )
    assert record["last_provider_event_type"] == "other_supported"
    assert "ttft_ms" not in record
    assert records[-1]["chunks_forwarded"] == 1
    assert records[-1]["last_provider_event_type"] == "role"


@pytest.mark.parametrize(
    ("last_fragment", "send_finish", "marker", "json_valid", "schema_valid"),
    [
        ("}", True, b"", True, True),
        ("}", True, b"data: [DONE]\n", True, True),
        ("}", False, DONE, True, True),
        ("", True, DONE, False, False),
        (', "unexpected": true}', True, DONE, True, False),
        (', "label": "duplicate"}', True, DONE, False, False),
    ],
    ids=[
        "finish-then-eof",
        "undispatched-marker",
        "marker-without-tool-finish",
        "truncated-json",
        "extra-argument",
        "duplicate-argument",
    ],
)
def test_reference_client_requires_completion_signals_and_valid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    last_fragment: str,
    send_finish: bool,
    marker: bytes,
    json_valid: bool,
    schema_valid: bool,
) -> None:
    monkeypatch.syspath_prepend(str(DEMO_DIR))
    tool_demo = import_module("tool_stream_demo")
    collect_sse = import_module("run_demo").collect_sse
    role, first, second, _, finish, _ = tool_demo.tool_call_frames()
    last = sse_event(
        stream_chunk({"tool_calls": [{"index": 0, "function": {"arguments": last_fragment}}]})
    )
    frames = asyncio.run(
        collect_sse(role + first + second + last + (finish if send_finish else b"") + marker)
    )
    executions: list[object] = []

    observation = tool_demo.receive_tool_call(frames, executions.append)

    assert observation.finish == ("tool_calls" if send_finish else None)
    assert (observation.strict_json_valid, observation.strict_schema_valid) == (
        json_valid,
        schema_valid,
    )
    assert executions == []


def test_reference_client_dispatches_only_the_allowlisted_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DEMO_DIR))
    tool_demo = import_module("tool_stream_demo")
    collect_sse = import_module("run_demo").collect_sse
    frames = asyncio.run(collect_sse(b"".join(tool_demo.tool_call_frames())))
    executions: list[object] = []
    tool_demo.receive_tool_call(frames, executions.append)
    assert executions == [tool_demo.PreviewArguments(label=ARGUMENT_CANARY)]

    frames[1] = frames[1].replace(b"record_preview", b"unapproved_tool")
    executions.clear()
    with pytest.raises(ValueError, match="Tool is outside the demo allowlist"):
        tool_demo.receive_tool_call(frames, executions.append)
    assert executions == []


def test_reference_client_rejects_a_finish_from_another_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(DEMO_DIR))
    tool_demo = import_module("tool_stream_demo")
    collect_sse = import_module("run_demo").collect_sse
    frames = asyncio.run(collect_sse(b"".join(tool_demo.tool_call_frames())))
    finish = json.loads(frames[-2])
    finish["id"] = "chatcmpl_different"
    frames[-2] = json.dumps(finish).encode()
    executions: list[object] = []

    with pytest.raises(ValueError, match="Invalid tool stream completion identity"):
        tool_demo.receive_tool_call(frames, executions.append)
    assert executions == []
