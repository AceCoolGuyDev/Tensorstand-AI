from collections.abc import AsyncIterator

import pytest

from tensorstand.errors import ErrorCode, GatewayError
from tensorstand.providers.sse import sse_data


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def collect(*pieces: bytes) -> list[bytes]:
    async def source() -> AsyncIterator[bytes]:
        for piece in pieces:
            yield piece

    return [data async for data in sse_data(source())]


@pytest.mark.anyio
async def test_sse_data_across_every_byte_boundary() -> None:
    wire = (
        "\ufeff: ping\r\n\r\n"
        'id: ignored\revent: message\rdata: {"text":\r\n'
        'data:  "café 😀"}\n\n'
        "data: [DONE]\r\n\r\n"
    ).encode()
    expected = ['{"text":\n "café 😀"}'.encode(), b"[DONE]"]
    assert await collect(wire) == expected
    assert await collect(*(bytes([byte]) for byte in wire)) == expected
    for boundary in range(len(wire) + 1):
        assert await collect(wire[:boundary], b"", wire[boundary:]) == expected


@pytest.mark.anyio
async def test_sse_dispatch_requires_a_blank_line_and_data() -> None:
    assert await collect(b": ping\n\nevent: error\n\ndata\n\ndata:\ndata:  x\n\n") == [
        b"",
        b"\n x",
    ]
    assert await collect(b"data: [DONE]\n") == []
    assert await collect(b"data: [DONE]") == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "pieces",
    [
        (b"data: \xff\n\n",),
        (b"event: error\ndata: [DONE]\n\n",),
        (b"x" * (64 * 1024), b"x"),
        (b":" + b"x" * (64 * 1024) + b"\n",),
        ((b"data: " + b"x" * (48 * 1024) + b"\n") * 3,),
        ((b"data: " + b"x" * (60 * 1024) + b"\n") * 2, b":" + b"x" * (48 * 1024)),
    ],
    ids=["utf8", "named-event", "uncompleted-line", "complete-line", "event", "buffer"],
)
async def test_sse_rejects_invalid_or_oversized_data(pieces: tuple[bytes, ...]) -> None:
    with pytest.raises(GatewayError) as exc:
        await collect(*pieces)
    assert exc.value.code is ErrorCode.UPSTREAM_INVALID_RESPONSE
    assert str(exc.value) == "UPSTREAM_INVALID_RESPONSE"
