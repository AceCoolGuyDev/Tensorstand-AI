import json
import logging
from asyncio import CancelledError
from datetime import UTC, datetime
from http import HTTPMethod
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect, Request
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .errors import ErrorCode, http_status_details, internal_error
from .models import RequestContext, StreamOutcome, StreamStage

logger = logging.getLogger("tensorstand.requests")
INFERENCE_FIELDS = (
    "provider",
    "model_alias",
    "upstream_model",
    "upstream_status_code",
    "phase",
    "stream_requested",
    "stream_stage",
    "ttft_ms",
    "last_provider_event_type",
)
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
REQUEST_FIELDS = (
    "request_id",
    "method",
    "route",
    "status_code",
    "duration_ms",
    "error_code",
    "stream_outcome",
    "chunks_forwarded",
    *INFERENCE_FIELDS,
    *USAGE_FIELDS,
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Framework and server messages may contain request data or exception text.
        entry: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": "server_event",
        }
        if record.name in {"tensorstand", "tensorstand.lifecycle", "tensorstand.requests"}:
            entry["event"] = getattr(record, "event", "server_event")
        if record.name == "tensorstand.requests":
            for field in REQUEST_FIELDS:
                if field in record.__dict__:
                    entry[field] = record.__dict__[field]
        elif record.name == "tensorstand" and entry["event"] == "startup_failed":
            entry["reason"] = getattr(record, "reason", None)
        return json.dumps(entry)


def logging_config(level: str) -> dict[str, object]:
    # SDK verbosity can be enabled independently of the gateway's log level.
    quiet_loggers = {
        name: {"handlers": ["discard"], "propagate": False}
        for name in ("openai", "httpx", "httpx2", "httpcore", "httpcore2")
    }
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"json": {"()": JsonFormatter}},
        "handlers": {
            "discard": {"class": "logging.NullHandler"},
            "stderr": {
                "class": "logging.StreamHandler",
                "formatter": "json",
                "stream": "ext://sys.stderr",
            },
        },
        "root": {"handlers": ["stderr"], "level": "WARNING"},
        "loggers": {
            "tensorstand": {"level": level},
            "tensorstand.lifecycle": {"level": "INFO"},
            "tensorstand.requests": {"level": "INFO"},
            **quiet_loggers,
        },
    }


def elapsed_ms(context: RequestContext, stopped_at: float | None = None) -> float:
    end = perf_counter() if stopped_at is None else stopped_at
    return round(max(0.0, (end - context.started_at) * 1000), 3)


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        context = RequestContext(started_at=perf_counter(), request_id=f"req_{uuid4().hex}")
        state = scope.setdefault("state", {})
        state["request_context"] = context
        state["request_id"] = context.request_id
        status_code: int | None = None
        response_started = False
        finished_at: float | None = None

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started, finished_at
            message_type = message["type"]
            if message_type == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["x-request-id"] = context.request_id
                headers["x-tensorstand-request-id"] = context.request_id
                response_started = True
            try:
                await send(message)
            except OSError:
                raise ClientDisconnect from None
            if message_type == "http.response.start":
                status_code = message["status"]
            elif message_type == "http.response.body" and not message.get("more_body", False):
                finished_at = perf_counter()

        failed_after_start = False
        try:
            try:
                await self.app(scope, receive, send_with_request_id)
                if finished_at is None:
                    raise RuntimeError("Application did not finish the response.")
            except ClientDisconnect:
                raise
            except Exception:
                if response_started:
                    if context.error_code is None:
                        internal_error(Request(scope))
                    failed_after_start = True
                else:
                    response = internal_error(Request(scope))
                    await response(scope, receive, send_with_request_id)
        except ClientDisconnect:
            context.client_disconnected = True
        except CancelledError:
            if not context.stream_completed and (
                not context.stream_requested or context.error_code is None
            ):
                context.error_code = "REQUEST_CANCELLED"
                context.phase = None
            raise
        finally:
            if context.client_disconnected:
                context.error_code = "CLIENT_DISCONNECTED"
                context.phase = None
            state.pop("request_context", None)
            state.pop("request_id", None)
            log_outcome(scope, context, status_code, elapsed_ms(context, finished_at))
        if failed_after_start:
            # Signal a broken response without passing the original exception to the server.
            raise RuntimeError("Response failed after it started.")


def classify_stream_outcome(
    context: RequestContext, status_code: int | None, error_code: str | None
) -> StreamOutcome:
    if context.client_disconnected:
        return StreamOutcome.CLIENT_DISCONNECTED
    if error_code == "REQUEST_CANCELLED":
        return StreamOutcome.UNKNOWN
    if context.stream_completed:
        if error_code is None and status_code == 200:
            return StreamOutcome.COMPLETED
        return StreamOutcome.UNKNOWN
    if context.stream_stage in (StreamStage.BODY, StreamStage.PROVIDER_DONE):
        return StreamOutcome.INCOMPLETE if status_code == 200 else StreamOutcome.UNKNOWN
    return StreamOutcome.FAILED_BEFORE_HEADERS if error_code is not None else StreamOutcome.UNKNOWN


def log_outcome(
    scope: Scope, context: RequestContext, status_code: int | None, duration_ms: float
) -> None:
    error_code = context.error_code
    if error_code is None:
        if status_code is None:
            error_code = ErrorCode.INTERNAL_ERROR.name
        elif not 200 <= status_code < 300:
            error_code, _ = http_status_details(status_code)

    stream_outcome = None
    if context.stream_requested:
        stream_outcome = classify_stream_outcome(context, status_code, error_code)
        if error_code is None and stream_outcome is not StreamOutcome.COMPLETED:
            error_code = ErrorCode.INTERNAL_ERROR.name

    method = scope["method"]
    route = scope.get("route")
    event = "request.completed" if error_code is None else "request.failed"
    metadata: dict[str, object] = {
        "event": event,
        "request_id": context.request_id,
        "method": method if method in HTTPMethod.__members__ else "OTHER",
        "route": route.path if isinstance(route, Route) else None,
        "status_code": status_code,
        "duration_ms": duration_ms,
    }
    if error_code is not None:
        metadata["error_code"] = error_code
    if stream_outcome is not None:
        metadata["stream_outcome"] = stream_outcome
        metadata["chunks_forwarded"] = context.chunks_forwarded
    for field in INFERENCE_FIELDS:
        value = getattr(context, field)
        if value is not None:
            metadata[field] = value
    if context.usage is not None:
        for field in USAGE_FIELDS:
            metadata[field] = getattr(context.usage, field)

    level = logging.INFO
    if error_code is not None:
        server_error = (status_code is not None and status_code >= 500) or (
            error_code == ErrorCode.INTERNAL_ERROR.name
        )
        level = logging.ERROR if server_error else logging.WARNING
    logger.log(level, event, extra=metadata)
