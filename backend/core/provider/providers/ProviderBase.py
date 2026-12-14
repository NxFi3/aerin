"""Stable provider interface shared by all model backends."""

from abc import ABC, abstractmethod
from typing import ClassVar

from core.models.LLMInput import LLMInput
from core.models.LLMResult import LLMResult


class ProviderBase(ABC):
    """Base contract for a synchronous provider generation call."""

    name: ClassVar[str] = ""
    defaultModel: ClassVar[str] = ""
    defaultConfig: ClassVar[dict] = {}
    studio_output_token_key: ClassVar[str] = "max_tokens"
    studio_native_context: ClassVar[bool] = False
    studio_api_key_env: ClassVar[str] = ""

    @abstractmethod
    def generate(self, inputs: LLMInput) -> LLMResult:
        """Generate one assistant response from normalized input."""

    def __repr__(self) -> str:
        return f"<provider name='{self.name}'>"
