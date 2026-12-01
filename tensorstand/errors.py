from collections.abc import Mapping
from enum import Enum
from http import HTTPMethod, HTTPStatus
from typing import Literal

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from fastapi.utils import is_body_allowed_for_status_code
from starlette.exceptions import HTTPException

from .models import FailurePhase, RequestContext

type ErrorType = Literal[
    "authentication_error", "invalid_request_error", "upstream_error", "internal_error"
]


class ErrorCode(Enum):
    INVALID_API_KEY = (
        401,
        "authentication_error",
        "Invalid or missing API key.",
        FailurePhase.AUTHENTICATION,
    )
    INVALID_REQUEST = (
        422,
        "invalid_request_error",
        "Request validation failed.",
        FailurePhase.REQUEST_VALIDATION,
    )
    UNSUPPORTED_FEATURE = (
        422,
        "invalid_request_error",
        "This chat feature is not supported.",
        FailurePhase.REQUEST_VALIDATION,
    )
    MODEL_NOT_CONFIGURED = (
        400,
        "invalid_request_error",
        "The requested model is not configured.",
        FailurePhase.MODEL_RESOLUTION,
    )
    UPSTREAM_REJECTED_REQUEST = (
        400,
        "upstream_error",
        "The configured AI provider rejected the request.",
        FailurePhase.UPSTREAM_RESPONSE,
    )
    UPSTREAM_AUTHENTICATION_FAILED = (
        502,
        "upstream_error",
        "The configured AI provider rejected the gateway credential.",
        FailurePhase.UPSTREAM_RESPONSE,
    )
    UPSTREAM_RATE_LIMITED = (
        429,
        "upstream_error",
        "The configured AI provider rate-limited the request.",
        FailurePhase.UPSTREAM_RESPONSE,
    )
    UPSTREAM_UNAVAILABLE = (
        502,
        "upstream_error",
        "The configured AI provider is unavailable.",
        FailurePhase.UPSTREAM_RESPONSE,
    )
    UPSTREAM_CONNECTION_FAILED = (
        502,
        "upstream_error",
        "The connection to the configured AI provider failed.",
    )
    UPSTREAM_TIMEOUT = (
        504,
        "upstream_error",
        "The configured AI provider did not respond before the timeout.",
    )
    UPSTREAM_INVALID_RESPONSE = (
        502,
        "upstream_error",
        "The configured AI provider returned an invalid response.",
        FailurePhase.UPSTREAM_RESPONSE,
    )
    UPSTREAM_UNSUPPORTED_RESPONSE = (
        502,
        "upstream_error",
        "The configured AI provider returned a response outside the supported chat subset.",
        FailurePhase.UPSTREAM_RESPONSE,
    )
    INTERNAL_ERROR = (500, "internal_error", "Internal server error.", FailurePhase.INTERNAL)

    def __init__(
        self,
        status_code: int,
        error_type: ErrorType,
        message: str,
        phase: FailurePhase | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_type = error_type
        self.message = message
        self.phase = phase


class GatewayError(Exception):
    """A classified gateway failure containing only safe error metadata."""

    def __init__(
        self, code: ErrorCode, *, retry_after: str | None = None, phase: FailurePhase | None = None
    ) -> None:
        super().__init__(code.name)
        self.code = code
        self.retry_after = retry_after
        self.phase = phase


class InvalidAPIKey(Exception):
    """The request did not authenticate to the gateway."""


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: Mapping[str, str] | None = None,
    *,
    error_type: ErrorType = "invalid_request_error",
    phase: FailurePhase | None = None,
) -> JSONResponse:
    context: RequestContext = request.state.request_context
    context.error_code = code
    context.phase = phase
    content = {
        "error": {
            "type": error_type,
            "code": code,
            "message": message,
            "request_id": context.request_id,
        }
    }
    return JSONResponse(status_code=status_code, content=content, headers=headers)


def classified_error(
    request: Request,
    code: ErrorCode,
    headers: Mapping[str, str] | None = None,
    *,
    phase: FailurePhase | None = None,
) -> JSONResponse:
    return error_response(
        request,
        code.status_code,
        code.name,
        code.message,
        headers,
        error_type=code.error_type,
        phase=phase or code.phase,
    )


async def gateway_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, GatewayError)
    headers = None
    if exc.code is ErrorCode.UPSTREAM_RATE_LIMITED and exc.retry_after is not None:
        headers = {"Retry-After": exc.retry_after}
    return classified_error(request, exc.code, headers, phase=exc.phase)


async def authentication_error(request: Request, _exc: Exception) -> JSONResponse:
    return classified_error(request, ErrorCode.INVALID_API_KEY, {"WWW-Authenticate": "Bearer"})


def http_status_details(status_code: int) -> tuple[str, str]:
    try:
        status = HTTPStatus(status_code)
    except ValueError:
        return "http_error", "HTTP request failed."
    return status.name.lower(), status.phrase


async def http_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    headers = {}
    for name, value in (exc.headers or {}).items():
        if (
            exc.status_code == 401
            and name.lower() == "www-authenticate"
            and value.lower() == "bearer"
        ):
            headers["WWW-Authenticate"] = "Bearer"
        elif exc.status_code == 405 and name.lower() == "allow":
            methods = [method.strip() for method in value.split(",")]
            if all(method in HTTPMethod.__members__ for method in methods):
                headers["Allow"] = ", ".join(methods)
    if not is_body_allowed_for_status_code(exc.status_code):
        return Response(status_code=exc.status_code, headers=headers)
    code, message = http_status_details(exc.status_code)
    error_type: ErrorType = "invalid_request_error"
    if exc.status_code >= 500:
        error_type = "internal_error"
    elif exc.status_code == 401:
        error_type = "authentication_error"
    return error_response(request, exc.status_code, code, message, headers, error_type=error_type)


async def validation_error(request: Request, _exc: Exception) -> JSONResponse:
    return classified_error(request, ErrorCode.INVALID_REQUEST)


def internal_error(request: Request) -> JSONResponse:
    return classified_error(request, ErrorCode.INTERNAL_ERROR)
