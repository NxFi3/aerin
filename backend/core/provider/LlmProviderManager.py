"""Provider selection, per-provider settings, and normalized generation calls."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from inspect import isawaitable
from typing import Any, Callable

from ..models.LLMInput import LLMInput
from ..models.LLMResult import LLMResult
from ..provider.providers.Registry import ProviderRegistry
from ..provider.transport import run_sync
from ..utils.logger import get_logger

logger = get_logger("LLM")


class LlmProvider:
    """Stable facade over the configured LLM provider."""

    def __init__(self, config: dict[str, Any]) -> None:
        if not isinstance(config, dict) or not isinstance(config.get("llm", {}), dict):
            raise ValueError("config and config['llm'] must be dictionaries")

        llm_config = config.get("llm") or {}
        provider_config = llm_config.get("provider_config", {})
        if provider_config is None:
            provider_config = {}
        if not isinstance(provider_config, dict):
            raise ValueError("llm.provider_config must be an object")

        self.registry = ProviderRegistry()
        self.discovered_providers = self.registry.discover()
        self.provider_name = str(llm_config.get("provider", "ollama")).strip().lower()
        self.model = None
        self.llm_config = deepcopy(provider_config)

        generation = self.llm_config.get("generation_config", {})
        if generation is None:
            generation = {}
        if not isinstance(generation, dict):
            raise ValueError("provider_config.generation_config must be an object")
        self.generation_config = deepcopy(generation)
        self._profiles: dict[str, dict[str, Any]] = {}
        self._load_model(self.provider_name)

    def _load_model(self, provider_name: str) -> None:
        provider = self.registry.get(provider_name)
        if provider is None:
            available = ", ".join(self.discovered_providers) or "(none)"
            raise ValueError(
                f"Provider {provider_name!r} is unavailable. Available providers: {available}"
            )
        self.model = provider

    def switch_provider(self, name: str) -> None:
        name = str(name).strip().lower()
        if not name:
            raise ValueError("Provider name must be a non-empty string")
        if name == self.provider_name:
            return
        if not self.registry.is_available(name):
            raise ValueError(
                f"Provider {name!r} is unavailable. Available: {self.discovered_providers}"
            )

        self._profiles[self.provider_name] = {
            **deepcopy(self.llm_config),
            "generation_config": deepcopy(self.generation_config),
        }
        new_model = self.registry.get(name)
        profile = deepcopy(self._profiles.get(name, {}))
        if not profile:
            profile = {
                "model_name": new_model.defaultModel,
                "generation_config": deepcopy(new_model.defaultConfig),
            }

        generation = profile.get("generation_config", {})
        if generation is None:
            generation = {}
        if not isinstance(generation, dict):
            raise ValueError(
                f"Saved profile for {name!r} has invalid generation_config"
            )

        # Commit only after all candidate settings have passed validation.
        self.model = new_model
        self.provider_name = name
        self.llm_config = profile
        self.generation_config = deepcopy(generation)

    def _build_input(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        options: dict[str, Any] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        stop_event: Any | None = None,
    ) -> LLMInput:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("LLM generation interrupted before start")
        if not isinstance(messages, list):
            raise TypeError("messages must be a list")
        valid_roles = {"system", "user", "assistant", "tool"}
        if tools is not None and not isinstance(tools, list):
            raise TypeError("tools must be a list")
        if images is not None and not isinstance(images, list):
            raise TypeError("images must be a list")
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise TypeError(f"messages[{index}] must be a dictionary")
            role = message.get("role")
            if not isinstance(role, str) or role not in valid_roles:
                if "role:" in message:
                    raise ValueError(
                        f"messages[{index}] uses the key 'role:'; use 'role' instead"
                    )
                raise ValueError(
                    f"messages[{index}] must contain a valid 'role' field "
                    f"(one of: {', '.join(sorted(valid_roles))})"
                )
        if options is not None and not isinstance(options, dict):
            raise TypeError("options must be a dictionary")

        model_name = self.llm_config.get("model_name") or self.model.defaultModel
        generation_options = deepcopy(self.generation_config)
        if self.llm_config.get("base_url"):
            generation_options["base_url"] = self.llm_config["base_url"]
        if options:
            generation_options.update(options)

        if callable(on_event):
            try:
                on_event(
                    {
                        "type": "generation_requested",
                        "model": model_name,
                        "provider": self.provider_name,
                        "streaming": True,
                        "think": generation_options.get(
                            "think", getattr(self.model, "DEFAULT_THINK", None)
                        ),
                    }
                )
            except Exception as exc:
                logger.debug(
                    "Generation callback failed (%s): %s", type(exc).__name__, exc
                )

        return LLMInput(
            model_name=model_name,
            messages=messages,
            tools=tools or [],
            images=images or [],
            options=generation_options,
            stream_callback=on_event,
            stop_event=stop_event,
        )

    @staticmethod
    def _validate_result(result: Any, provider_name: str) -> LLMResult:
        if not isinstance(result, LLMResult):
            raise TypeError(
                f"Provider {provider_name!r} returned {type(result).__name__}, expected LLMResult"
            )
        return result

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        options: dict[str, Any] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        stop_event: Any | None = None,
    ) -> LLMResult:
        """Blocking API for synchronous callers.

        Calls from a thread with an active event loop are rejected. Async
        callers (including Jupyter) must use agenerate() instead.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "LlmProvider.generate() is synchronous and cannot be awaited. "
                "Inside an async function or Jupyter notebook, use "
                "'await llm.agenerate(messages, ...)' instead."
            )

        inputs = self._build_input(
            messages, tools, images, options, on_event, stop_event
        )
        result = self.model.generate(inputs)
        # Tolerate legacy adapters that implemented generate() as async def.
        # The public generate() API remains synchronous; async callers should
        # use agenerate(). run_sync also handles callers already in an event loop.
        if isawaitable(result):
            result = run_sync(result)
        return self._validate_result(result, self.provider_name)

    async def agenerate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        options: dict[str, Any] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        stop_event: Any | None = None,
    ) -> LLMResult:
        """Non-blocking API for notebooks and asynchronous application code."""
        inputs = self._build_input(
            messages, tools, images, options, on_event, stop_event
        )
        result = await self.model.agenerate(inputs)
        return self._validate_result(result, self.provider_name)
