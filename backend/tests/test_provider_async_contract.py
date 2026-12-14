import asyncio

from backend.core.context.builder import DEFAULT_INSTRUCTION, SYSTEM_PROMPT_PATH, SystemPromptReader
from backend.core.models.LLMInput import LLMInput
from backend.core.models.LLMResult import LLMResult
from backend.core.provider.LlmProviderManager import LlmProvider
from backend.core.provider.providers.ProviderBase import ProviderBase
from backend.core.provider.providers.builtin.ollama.ollama import OllamaProvider
from backend.core.provider.transport import run_sync


class _FakeProvider(ProviderBase):
    name = "fake"
    defaultModel = "fake-model"
    defaultConfig = {"temperature": 0.1}

    def generate(self, inputs):
        return LLMResult("sync", {"role": "assistant", "content": "sync"}, [], None, 1)





class _LegacyAsyncGenerateProvider(ProviderBase):
    """Models a third-party adapter with async def generate() from an older API."""

    name = "legacy-async"
    defaultModel = "legacy-model"

    async def generate(self, inputs):
        await asyncio.sleep(0)
        return LLMResult(
            "async legacy",
            {"role": "assistant", "content": "async legacy"},
            [],
            None,
            1,
        )


def test_provider_base_async_fallback_awaits_legacy_async_generate():
    provider = _LegacyAsyncGenerateProvider()
    inputs = LLMInput(
        model_name="legacy-model",
        messages=[{"role": "user", "content": "hello"}],
    )

    result = asyncio.run(provider.agenerate(inputs))

    assert result.response == "async legacy"


def test_manager_sync_api_bridges_legacy_async_provider_inside_running_loop():
    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})
    manager.model = _LegacyAsyncGenerateProvider()
    manager.provider_name = "legacy-async"

    async def caller():
        # generate() is deliberately blocking; its bridge must not nest asyncio.run.
        result = manager.generate([{"role": "user", "content": "hello"}])
        assert result.response == "async legacy"

    asyncio.run(caller())


def test_manager_async_api_supports_legacy_async_generate_provider():
    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})
    manager.model = _LegacyAsyncGenerateProvider()
    manager.provider_name = "legacy-async"

    result = asyncio.run(
        manager.agenerate([{"role": "user", "content": "hello"}])
    )

    assert result.response == "async legacy"


def test_run_sync_is_safe_when_caller_has_running_event_loop():
    async def operation():
        await asyncio.sleep(0)
        return "ok"

    async def caller():
        # The sync facade must not try to nest asyncio.run in this loop.
        return run_sync(operation())

    assert asyncio.run(caller()) == "ok"


def test_ollama_exposes_sync_and_native_async_entry_points(monkeypatch):
    provider = OllamaProvider()
    expected = LLMResult(
        "answer", {"role": "assistant", "content": "answer"}, [], None, 1
    )

    async def fake_request(inputs):
        return expected

    monkeypatch.setattr(provider, "_request", fake_request)
    inputs = LLMInput(model_name="test-model", messages=[{"role": "user", "content": "hi"}])

    async def caller():
        assert provider.generate(inputs) is expected
        assert await provider.agenerate(inputs) is expected

    asyncio.run(caller())


def test_manager_async_api_supports_sync_provider_adapters():
    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})
    manager.model = _FakeProvider()
    manager.provider_name = "fake"

    result = asyncio.run(
        manager.agenerate([{"role": "user", "content": "hello"}])
    )

    assert result.response == "sync"


def test_manager_rejects_misspelled_role_key_before_provider_call():
    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})

    try:
        manager.generate([{"role:": "user", "content": "hello"}])
    except ValueError as exc:
        assert "role:" in str(exc)
    else:
        raise AssertionError("Expected validation to reject the misspelled role key")


def test_system_prompt_path_is_independent_of_current_working_directory():
    assert SYSTEM_PROMPT_PATH.is_absolute()
    assert SystemPromptReader()
    assert DEFAULT_INSTRUCTION


def test_manager_uses_native_async_ollama_path(monkeypatch):
    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})
    expected = LLMResult(
        "answer", {"role": "assistant", "content": "answer"}, [], None, 1
    )

    async def fake_request(inputs):
        return expected

    monkeypatch.setattr(manager.model, "_request", fake_request)

    async def caller():
        result = await manager.agenerate(
            [{"role": "user", "content": "hello"}]
        )
        assert result is expected

    asyncio.run(caller())


def test_manager_sync_api_rejects_running_event_loop_with_async_guidance():
    import pytest

    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})

    async def caller():
        with pytest.raises(RuntimeError, match=r"await llm\.agenerate"):
            manager.generate([{"role": "user", "content": "hello"}])

    asyncio.run(caller())


def test_manager_sync_api_still_works_outside_running_event_loop():
    manager = LlmProvider({"llm": {"provider": "ollama", "provider_config": {}}})
    manager.model = _FakeProvider()
    manager.provider_name = "fake"

    result = manager.generate([{"role": "user", "content": "hello"}])

    assert result.response == "sync"


def test_explicit_completion_protocol_is_only_added_when_finish_tool_is_available():
    from backend.core.context.builder import Builder
    from backend.core.context.window import Window

    builder = Builder.__new__(Builder)
    builder.system_instruction = "Base assistant instruction"
    builder.config = {"runtime": {"completion_protocol": "explicit"}}
    builder.runtime_instruction_source = None
    builder.skill_registry = None
    builder.window = Window()
    builder._build_conversation = lambda events, task: []

    builder._populate_window([], None, None, None, available_tool_names=set())
    assert "task_finish" not in builder.window.system_instruction

    builder._populate_window(
        [], None, None, None, available_tool_names={"task_finish"}
    )
    assert "task_finish" in builder.window.system_instruction
    assert "ordinary conversational questions" in builder.window.system_instruction


def test_manager_rejects_malformed_provider_configuration():
    import pytest

    with pytest.raises(ValueError, match="provider_config must be an object"):
        LlmProvider(
            {"llm": {"provider": "ollama", "provider_config": []}}
        )

    with pytest.raises(ValueError, match="generation_config must be an object"):
        LlmProvider(
            {
                "llm": {
                    "provider": "ollama",
                    "provider_config": {"generation_config": []},
                }
            }
        )
