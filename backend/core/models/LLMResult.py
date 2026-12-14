"""Canonical result returned by every LLM provider."""

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class LLMResult:
    response: str
    message: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    thinking: str | None
    usage: int
    raw: Any = None
