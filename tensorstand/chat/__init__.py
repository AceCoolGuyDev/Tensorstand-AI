"""Boundary for the OpenAI-compatible chat completions API."""

from contextlib import aclosing

from fastapi import APIRouter, Request, Response
from pydantic import ValidationError

from ..auth import GatewayAuthenticatedRoute
from ..errors import ErrorCode, GatewayError
from ..inference import InferenceService
from ..json_payload import decode_json, media_type
from ..models import UNSUPPORTED_FEATURE, ChatCompletion, ChatRequest, RequestContext
from .streaming import ChatStreamingResponse

router = APIRouter(prefix="/v1", route_class=GatewayAuthenticatedRoute)
MAX_BODY_BYTES = 256 * 1024


def check_request_headers(request: Request) -> None:
    content_types = request.headers.getlist("content-type")
    if len(content_types) != 1 or media_type(content_types[0]) != "application/json":
        raise GatewayError(ErrorCode.INVALID_REQUEST)

    lengths = request.headers.getlist("content-length")
    if lengths:
        length = lengths[0]
        if len(lengths) != 1 or not length.isascii() or not length.isdecimal():
            raise GatewayError(ErrorCode.INVALID_REQUEST)
        digits = length.lstrip("0") or "0"
        if len(digits) > len(str(MAX_BODY_BYTES)) or int(digits) > MAX_BODY_BYTES:
            raise GatewayError(ErrorCode.INVALID_REQUEST)

    if request.scope["query_string"]:
        raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE)


async def parse_chat_request(request: Request) -> ChatRequest:
    check_request_headers(request)
    body = bytearray()
    try:
        async with aclosing(request.stream()) as stream:
            async for chunk in stream:
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    raise GatewayError(ErrorCode.INVALID_REQUEST)
                body.extend(chunk)
        data = decode_json(body)
    except (RecursionError, ValueError):
        raise GatewayError(ErrorCode.INVALID_REQUEST) from None

    try:
        return ChatRequest.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        if any(error["type"] in {UNSUPPORTED_FEATURE, "extra_forbidden"} for error in errors):
            raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE) from None
        raise GatewayError(ErrorCode.INVALID_REQUEST) from None


@router.post("/chat/completions", response_model=ChatCompletion, response_model_exclude_none=True)
async def chat_completions(request: Request) -> ChatCompletion | Response:
    # The authenticated route wrapper runs before this handler reads any ASGI body.
    chat_request = await parse_chat_request(request)
    service: InferenceService = request.app.state.inference_service
    context: RequestContext = request.state.request_context
    context.stream_requested = chat_request.stream
    if chat_request.stream:
        return ChatStreamingResponse(service.stream(chat_request, context), context)
    accept = ",".join(request.headers.getlist("accept"))
    if all(media_type(value) == "text/event-stream" for value in accept.split(",")):
        raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE)
    return await service.complete(chat_request, context)
