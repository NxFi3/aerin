"""Provider selection, per-provider settings, and normalized generation calls."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from core.models.LLMInput import LLMInput
from core.models.LLMResult import LLMResult
from core.provider.providers.Registry import ProviderRegistry
from core.utils.logger import get_logger

logger = get_logger("LLM")


class LlmProvider:
    """Facade used by the engine; provider adapters share one input/result API."""

    def __init__(self, config: dict[str, Any]) -> None:
        if not isinstance(config, dict) or not isinstance(config.get("llm", {}), dict):
            raise ValueError("config and config['llm'] must be dictionaries")
        llm_config = config.get("llm") or {}
        provider_config = llm_config.get("provider_config") or {}
        if not isinstance(provider_config, dict):
            raise ValueError("llm.provider_config must be an object")

        self.registry = ProviderRegistry()
        self.discovered_providers = self.registry.discover()
        self.provider_name = str(llm_config.get("provider", "ollama")).strip().lower()
        self.model = None
        self.llm_config = deepcopy(provider_config)
        generation = self.llm_config.get("generation_config") or {}
        if not isinstance(generation, dict):
            raise ValueError("provider_config.generation_config must be an object")
        self.generation_config = deepcopy(generation)
        self._profiles: dict[str, dict[str, Any]] = {}
        self._load_model(self.provider_name)

    def _load_model(self, provider_name: str) -> None:
        provider = self.registry.get(provider_name)
        if provider is None:
            raise ValueError(
                f"Provider {provider_name!r} is unavailable. Available providers: "
                f"{', '.join(self.discovered_providers) or '(none)'}"
            )
        self.model = provider

    def switch_provider(self, name: str) -> None:
        name = str(name).strip().lower()
        if not name:
            raise ValueError("Provider name must be a non-empty string")
        if name == self.provider_name:
            return
        if not self.registry.is_available(name):
            raise ValueError(f"Provider {name!r} is unavailable. Available: {self.discovered_providers}")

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
        generation = profile.get("generation_config") or {}
        if not isinstance(generation, dict):
            raise ValueError(f"Saved profile for {name!r} has invalid generation_config")

        # Commit only after all candidate settings have passed validation.
        self.model = new_model
        self.provider_name = name
        self.llm_config = profile
        self.generation_config = deepcopy(generation)

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        options: dict[str, Any] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        stop_event: Any | None = None,
    ) -> LLMResult:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("LLM generation interrupted before start")
        if not isinstance(messages, list):
            raise TypeError("messages must be a list")

        model_name = self.llm_config.get("model_name") or self.model.defaultModel
        generation_options = deepcopy(self.generation_config)
        if self.llm_config.get("base_url"):
            generation_options["base_url"] = self.llm_config["base_url"]
        if options:
            if not isinstance(options, dict):
                raise TypeError("options must be a dictionary")
            generation_options.update(options)

        if callable(on_event):
            try:
                on_event({
                    "type": "generation_requested",
                    "model": model_name,
                    "provider": self.provider_name,
                    "streaming": True,
                    "think": generation_options.get("think", getattr(self.model, "DEFAULT_THINK", None)),
                })
            except Exception as exc:
                logger.debug("Generation callback failed (%s): %s", type(exc).__name__, exc)

        result = self.model.generate(LLMInput(
            model_name=model_name,
            messages=messages,
            tools=tools or [],
            images=images or [],
            options=generation_options,
            stream_callback=on_event,
            stop_event=stop_event,
        ))
        if not isinstance(result, LLMResult):
            raise TypeError(f"Provider {self.provider_name!r} returned {type(result).__name__}, expected LLMResult")
        return result
