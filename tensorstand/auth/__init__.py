"""Boundary for gateway authentication and API key verification."""

import re
from collections.abc import Callable, Coroutine, Iterable
from hashlib import sha256
from hmac import compare_digest
from typing import Any

from fastapi import Request, Response
from fastapi.routing import APIRoute

from ..errors import InvalidAPIKey

MAX_AUTHORIZATION_BYTES = 512
BEARER_HEADER = re.compile(rb"Bearer +([A-Za-z0-9_-]{43,256})", re.IGNORECASE)


def valid_gateway_key(
    headers: Iterable[tuple[bytes, bytes]], expected_digest: bytes | None
) -> bool:
    if expected_digest is None:
        return False

    authorization = None
    for name, value in headers:
        if name.lower() != b"authorization":
            continue
        if authorization is not None or len(value) > MAX_AUTHORIZATION_BYTES:
            return False
        authorization = value

    match = BEARER_HEADER.fullmatch(authorization) if authorization is not None else None
    return match is not None and compare_digest(sha256(match[1]).digest(), expected_digest)


class GatewayAuthenticatedRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def authenticate(request: Request) -> Response:
            # FastAPI reads the request body before it runs dependencies.
            if not valid_gateway_key(
                request.scope["headers"], request.app.state.gateway_key_sha256
            ):
                raise InvalidAPIKey
            return await handle(request)

        return authenticate
