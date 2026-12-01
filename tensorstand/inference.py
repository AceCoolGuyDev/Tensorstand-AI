from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .errors import ErrorCode, GatewayError
from .models import ChatCompletion, ChatRequest, ProviderName, RequestContext
from .providers.openai import OpenAIProvider, OpenAIStream


class ChatProvider(Protocol):
    async def complete(
        self, request: ChatRequest, *, model: str, context: RequestContext
    ) -> ChatCompletion: ...


@dataclass(frozen=True, slots=True)
class ModelRoute:
    provider: ProviderName
    upstream_model: str


class InferenceService:
    def __init__(
        self, models: Mapping[str, ModelRoute], providers: Mapping[ProviderName, ChatProvider]
    ) -> None:
        self._models = dict(models)
        self._providers = dict(providers)

    async def complete(self, request: ChatRequest, context: RequestContext) -> ChatCompletion:
        route = self._resolve(request.model, context)
        if request.stream:
            raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE)
        completion = await self._providers[route.provider].complete(
            request, model=route.upstream_model, context=context
        )
        context.usage = completion.usage
        return completion.model_copy(update={"model": request.model})

    def stream(self, request: ChatRequest, context: RequestContext) -> OpenAIStream:
        route = self._resolve(request.model, context)
        if route.provider != "openai":
            raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE)
        provider = self._providers[route.provider]
        if not isinstance(provider, OpenAIProvider):
            raise GatewayError(ErrorCode.INTERNAL_ERROR)
        return provider.stream(request, model=route.upstream_model, context=context)

    def _resolve(self, alias: str, context: RequestContext) -> ModelRoute:
        route = self._models.get(alias)
        if route is None:
            raise GatewayError(ErrorCode.MODEL_NOT_CONFIGURED)

        context.model_alias = alias
        context.upstream_model = route.upstream_model
        context.provider = route.provider
        return route
