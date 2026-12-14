"""Provider registry smoke tests. Run with PYTHONPATH=backend pytest backend/tests."""

from backend.core.provider.providers.Registry import ProviderRegistry
from backend.core.provider.providers.ProviderBase import ProviderBase


def test_builtin_provider_discovery_is_complete_and_stable():
    registry = ProviderRegistry()
    names = registry.discover()
    assert names == ["gemini", "groq", "ollama", "openrouter"]
    assert set(registry.providers) == set(names)
    assert all(isinstance(provider, ProviderBase) for provider in registry.providers.values())
    assert registry.discover() == names


def test_provider_lookup_is_case_insensitive():
    registry = ProviderRegistry()
    registry.discover()
    assert registry.get("OLLAMA") is registry.get("ollama")
    assert registry.is_available(" OpenRouter ")
    assert registry.get("missing") is None


def test_manager_switches_provider_and_keeps_independent_profiles():
    from backend.core.provider.LlmProviderManager import LlmProvider

    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {
        "model_name": "local-test-model", "generation_config": {"temperature": 0.1}
    }}})
    manager.switch_provider("openrouter")
    assert manager.provider_name == "openrouter"
    assert manager.llm_config["model_name"] == manager.model.defaultModel
    manager.switch_provider("ollama")
    assert manager.llm_config["model_name"] == "local-test-model"
    assert manager.generation_config["temperature"] == 0.1
