import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from httpx2 import AsyncBaseTransport
from starlette.exceptions import HTTPException

from . import chat, diagnostics
from .config import ANTHROPIC_MODEL_ALIAS, Settings
from .errors import (
    GatewayError,
    InvalidAPIKey,
    authentication_error,
    gateway_error,
    http_error,
    validation_error,
)
from .inference import ChatProvider, InferenceService, ModelRoute
from .models import ProviderName
from .providers.anthropic import AnthropicProvider
from .providers.openai import OpenAIProvider
from .providers.transport import upstream_client
from .request_logging import RequestLoggingMiddleware

logger = logging.getLogger("tensorstand.lifecycle")


def create_app(
    settings: Settings | None = None, *, provider_transport: AsyncBaseTransport | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings if settings is not None else Settings.from_environment()
        async with upstream_client(config, provider_transport) as client:
            models = {config.model_alias: ModelRoute("openai", config.openai_model)}
            providers: dict[ProviderName, ChatProvider] = {
                "openai": OpenAIProvider(client, config.openai_api_key, config.total_deadline_s)
            }
            if config.anthropic is not None:
                models[ANTHROPIC_MODEL_ALIAS] = ModelRoute("anthropic", config.anthropic.model)
                providers["anthropic"] = AnthropicProvider(
                    client, config.anthropic, config.total_deadline_s
                )
            app.state.inference_service = InferenceService(models, providers)
            app.state.gateway_key_sha256 = bytes.fromhex(
                config.gateway_key_sha256.get_secret_value()
            )
            try:
                logger.info("Application ready", extra={"event": "service.started"})
                yield
            finally:
                app.state.gateway_key_sha256 = None
                app.state.inference_service = None

    app = FastAPI(
        title="Tensorstand AI", openapi_url=None, redirect_slashes=False, lifespan=lifespan
    )
    app.state.gateway_key_sha256 = None
    app.state.inference_service = None
    app.add_middleware(RequestLoggingMiddleware)
    app.add_exception_handler(InvalidAPIKey, authentication_error)
    app.add_exception_handler(GatewayError, gateway_error)
    app.add_exception_handler(HTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.include_router(diagnostics.router)
    app.include_router(chat.router)
    return app
