from asyncio import Task, TaskGroup, timeout, wait

from starlette.requests import ClientDisconnect
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from ..errors import ErrorCode, GatewayError
from ..models import ChatCompletionChunk, FailurePhase, RequestContext, StreamStage
from ..providers.openai import OpenAIStream
from ..request_logging import elapsed_ms

FAILURE_CLOSE_TIMEOUT_S = 0.25


async def cancel_on_disconnect(
    receive: Receive, stream: Task[Exception | None], context: RequestContext
) -> None:
    # Uvicorn's ASGI 2.3 sends can silently return after disconnect. Listen even during preflight.
    while (await receive())["type"] != "http.disconnect":
        pass
    if stream.cancel():
        context.client_disconnected = True


class ChatStreamingResponse(Response):
    def __init__(self, stream: OpenAIStream, context: RequestContext) -> None:
        super().__init__(
            media_type="text/event-stream", headers={"Cache-Control": "no-cache, no-transform"}
        )
        del self.headers["content-length"]
        self._stream = stream
        self._context = context

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with TaskGroup() as tasks:
            stream = tasks.create_task(self._serve(send))
            monitor = tasks.create_task(cancel_on_disconnect(receive, stream, self._context))
            await wait((stream,))
            monitor.cancel()
        if stream.cancelled() and self._context.client_disconnected:
            raise ClientDisconnect
        if error := stream.result():
            raise error

    async def _serve(self, send: Send) -> Exception | None:
        try:
            await self._stream_response(send)
        except Exception as exc:
            # Let the route's existing exception handlers see the original typed failure.
            return exc
        return None

    async def _stream_response(self, send: Send) -> None:
        deadline = timeout(self._stream.total_deadline_s)
        context = self._context
        context.stream_stage = StreamStage.UPSTREAM_HEADERS
        headers_attempted = False
        try:
            async with deadline:
                async with self._stream.chunks as chunks:
                    context.stream_stage = StreamStage.FIRST_EVENT
                    first = await anext(chunks, None)
                    if first is None:
                        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                    context.stream_stage = StreamStage.BODY
                    # Once response start is attempted, sending a second status is unsafe.
                    headers_attempted = True
                    await send(
                        {"type": "http.response.start", "status": 200, "headers": self.raw_headers}
                    )
                    await self._send_chunk(first, send)
                    async for chunk in chunks:
                        await self._send_chunk(chunk, send)
                    context.stream_stage = StreamStage.PROVIDER_DONE
                await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
                context.stream_completed = True
            return
        except ClientDisconnect:
            raise
        except TimeoutError:
            phase = FailurePhase.UPSTREAM_DEADLINE if deadline.expired() else None
            failure = GatewayError(ErrorCode.UPSTREAM_TIMEOUT, phase=phase)
        except GatewayError as exc:
            failure = exc
        except Exception:
            if not headers_attempted:
                raise
            failure = GatewayError(ErrorCode.INTERNAL_ERROR)

        if not headers_attempted:
            raise failure from None
        context.error_code = failure.code.name
        context.phase = failure.phase or failure.code.phase
        # Upstream is closed. Allow only a short, bounded handoff of the empty final body.
        async with timeout(FAILURE_CLOSE_TIMEOUT_S):
            await send({"type": "http.response.body", "body": b""})

    async def _send_chunk(self, chunk: ChatCompletionChunk, send: Send) -> None:
        encoded = chunk.model_dump_json(exclude_unset=True).encode("utf-8")
        await send(
            {"type": "http.response.body", "body": b"data: " + encoded + b"\n\n", "more_body": True}
        )
        context = self._context
        context.chunks_forwarded += 1
        if context.ttft_ms is None and chunk.choices and chunk.choices[0].delta.content:
            context.ttft_ms = elapsed_ms(context)
        if chunk.usage is not None:
            context.usage = chunk.usage
