"""Discovery and registration of built-in LLM provider adapters."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

from core.provider.providers.ProviderBase import ProviderBase
from core.utils.logger import get_logger


class ProviderRegistry:
    """Discover provider packages exposing a ProviderBase subclass in __all__."""

    def __init__(self, providers_path: Path | str | None = None) -> None:
        self.providers_path = Path(providers_path) if providers_path else Path(__file__).parent / "builtin"
        self.logger = get_logger("PROVIDERREGISTRY")
        self.providers: dict[str, ProviderBase] = {}

    def _discover_providers(self) -> list[ProviderBase]:
        discovered: list[ProviderBase] = []
        if not self.providers_path.is_dir():
            self.logger.warning("Provider directory does not exist: %s", self.providers_path)
            return discovered

        for item in sorted(self.providers_path.iterdir()):
            if not item.is_dir() or item.name.startswith("_") or not (item / "__init__.py").is_file():
                continue
            module_name = f"core.provider.providers.builtin.{item.name}"
            try:
                module = importlib.import_module(module_name)
            except Exception:
                self.logger.exception("Failed to import provider package %s", item.name)
                continue

            exports = getattr(module, "__all__", None)
            if not isinstance(exports, (list, tuple)):
                self.logger.warning("Skipping %s: package must define __all__", item.name)
                continue

            for export_name in exports:
                obj = getattr(module, export_name, None)
                if not inspect.isclass(obj) or not issubclass(obj, ProviderBase) or inspect.isabstract(obj):
                    self.logger.warning("Skipping invalid provider export %s.%s", item.name, export_name)
                    continue
                try:
                    provider = obj()
                except Exception:
                    self.logger.exception("Could not instantiate provider %s", export_name)
                    continue
                if not isinstance(provider.name, str) or not provider.name.strip():
                    self.logger.warning("Skipping provider with empty name: %s", export_name)
                    continue
                discovered.append(provider)
        return discovered

    def discover(self) -> list[str]:
        """Rebuild registry; duplicate provider names are rejected explicitly."""
        self.providers.clear()
        for provider in self._discover_providers():
            name = provider.name.strip().lower()
            if name in self.providers:
                self.logger.error("Duplicate provider name %r; ignoring %s", name, type(provider).__name__)
                continue
            provider.name = name
            self.providers[name] = provider
        self.logger.info("Discovered %d provider(s): %s", len(self.providers), sorted(self.providers))
        return sorted(self.providers)

    def is_available(self, providername: str) -> bool:
        return str(providername).strip().lower() in self.providers

    def get(self, providername: str) -> ProviderBase | None:
        return self.providers.get(str(providername).strip().lower())
