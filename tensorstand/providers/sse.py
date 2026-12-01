"""Bounded SSE framing for the OpenAI Chat Completions stream."""

import re
from collections.abc import AsyncGenerator, AsyncIterable

from ..errors import ErrorCode, GatewayError

MAX_LINE_BYTES = 64 * 1024
MAX_EVENT_BYTES = 128 * 1024
MAX_BUFFER_BYTES = 160 * 1024
LINE_END = re.compile(rb"\r\n?|\n")


def buffer_line(line: bytearray, fragment: memoryview, event_size: int) -> None:
    size = len(line) + len(fragment)
    if size > MAX_LINE_BYTES or size + event_size > MAX_BUFFER_BYTES:
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
    line.extend(fragment)


async def sse_data(chunks: AsyncIterable[bytes]) -> AsyncGenerator[bytes, None]:
    # Assemble lines in bytes so transport boundaries cannot corrupt UTF-8.
    # https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation
    line = bytearray()
    data = bytearray()
    first_line = True
    has_data = False
    default_event = True
    skip_lf = False
    async for chunk in chunks:
        if not chunk:
            continue
        view = memoryview(chunk)
        start = 1 if skip_lf and chunk.startswith(b"\n") else 0
        skip_lf = False
        for ending in LINE_END.finditer(chunk, start):
            buffer_line(line, view[start : ending.start()], len(data))
            start = ending.end()
            skip_lf = start == len(chunk) and ending.group() == b"\r"
            raw_line = bytes(line)
            line.clear()
            if first_line:
                raw_line = raw_line.removeprefix(b"\xef\xbb\xbf")
                first_line = False

            if not raw_line:
                if has_data:
                    if not default_event:
                        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                    event = bytes(data)
                    data.clear()
                    has_data = False
                    yield event
                default_event = True
                continue

            try:
                raw_line.decode("utf-8")
            except UnicodeDecodeError:
                raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE) from None
            field, _, value = raw_line.partition(b":")
            value = value.removeprefix(b" ")
            if field == b"data":
                if len(data) + has_data + len(value) > MAX_EVENT_BYTES:
                    raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                if has_data:
                    data.append(10)  # Separate successive data fields with LF.
                data.extend(value)
                has_data = True
            elif field == b"event":
                default_event = value in (b"", b"message")
        buffer_line(line, view[start:], len(data))
    # A trailing event without its blank line is not dispatched.
