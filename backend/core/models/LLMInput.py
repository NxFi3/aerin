"""Normalized request passed from the engine to a provider adapter."""

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(slots=True)
class LLMInput:
    model_name: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    images: list[Any] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)
    stream_callback: Callable[[dict[str, Any]], None] | None = None
    stop_event: Any | None = None
