"""Stable provider interface shared by all model backends."""

from abc import ABC, abstractmethod
import asyncio
from inspect import isawaitable
from typing import ClassVar

from ...models.LLMInput import LLMInput
from ...models.LLMResult import LLMResult


class ProviderBase(ABC):
    """Base contract for synchronous and asynchronous provider calls."""

    name: ClassVar[str] = ""
    defaultModel: ClassVar[str] = ""
    defaultConfig: ClassVar[dict] = {}
    studio_output_token_key: ClassVar[str] = "max_tokens"
    studio_native_context: ClassVar[bool] = False
    studio_api_key_env: ClassVar[str] = ""

    @abstractmethod
    def generate(self, inputs: LLMInput) -> LLMResult:
        """Generate one assistant response through the synchronous API."""

    async def agenerate(self, inputs: LLMInput) -> LLMResult:
        """Async compatibility for synchronous adapters.

        Providers with native async transports should override this method.
        """
        result = await asyncio.to_thread(self.generate, inputs)
        # Compatibility for adapters that historically exposed async generate().
        if isawaitable(result):
            result = await result
        return result

    def __repr__(self) -> str:
        return f"<provider name='{self.name}'>"
