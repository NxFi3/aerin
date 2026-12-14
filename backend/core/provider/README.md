# Aerin Provider Core

This folder contains the provider adapter interface, built-in provider registry,
provider manager, common transport helpers, and normalized LLM request/result models.

## Import and run

Run from the repository root with `backend` on Python's import path:

```bash
export PYTHONPATH="$PWD/backend"
python -c 'from core.provider.providers.Registry import ProviderRegistry; print(ProviderRegistry().discover())'
```

Built-in provider packages are discovered from `providers/builtin/*` and must
export their concrete `ProviderBase` implementation in package `__all__`.

## Optional dependencies and credentials

- Ollama: install the `ollama` Python client and run an Ollama server. Provider
  discovery works even if this optional client is not installed; generation then
  returns an explicit dependency error.
- OpenRouter: `httpx` and `OPENROUTER_API_KEY`.
- Groq: `httpx` and `GROQ_API_KEY`.
- Gemini: `google-genai` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).

Provider-specific settings are passed through `LLMInput.options`. Common local
settings are stripped by `remote_options` before OpenAI-compatible remote calls.
The facade is synchronous; adapters use async I/O internally and return a single
canonical `LLMResult`. Streaming progress is sent through `stream_callback`.

## Smoke tests

```bash
PYTHONPATH=backend pytest backend/tests/test_provider_registry.py
python -m compileall -q backend/core
```

Live API tests require provider credentials and are intentionally not part of
these offline smoke tests.
