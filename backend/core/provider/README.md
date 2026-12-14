# Provider Core

This package contains the provider adapter interface, built-in provider registry,
provider manager, shared transport helpers, and normalized LLM request/result models.

## Import and run

Run commands from the repository root; no manual `sys.path` edits are required:

```bash
python -c 'from backend.core.provider.providers.Registry import ProviderRegistry; print(ProviderRegistry().discover())'
```

Built-in provider packages are discovered from `providers/builtin/*`. Each package
must export its concrete `ProviderBase` subclass in `__all__`.

## Generation APIs

The provider manager exposes two equivalent entry points:

```python
# Synchronous application code
result = llm.generate(messages)

# Jupyter notebooks and async application code
result = await llm.agenerate(messages)

# Do not write: await llm.generate(messages)
# generate() is blocking and rejects calls from an active event loop.
# In Jupyter or async code, use:
result = await llm.agenerate(messages)
```

Both return the same canonical `LLMResult`. The async API uses native async
transports where available and runs synchronous adapters in a worker thread.
Incremental `thinking_delta`, `content_delta`, and lifecycle events are delivered
through the `on_event` callback; this is the streaming interface used by the
current runtime.

## Optional dependencies and credentials

- Ollama: install the optional `ollama` Python package and run an Ollama server.
  Provider discovery works without the SDK; generation then returns an explicit
  dependency error.
- Provider HTTP transports: `httpx` (required by the built-in HTTP adapters).
- OpenRouter: `OPENROUTER_API_KEY`.
- Groq: `GROQ_API_KEY`.
- Gemini: `google-genai` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).
- Embeddings/reranking: `sentence-transformers`, loaded only when those adapters
  are instantiated.

Provider-specific settings are passed through `LLMInput.options`. Shared local
settings are removed or translated by `remote_options` before OpenAI-compatible
remote calls. Secrets are read from environment variables rather than stored in
provider configuration.

## Smoke tests

```bash
python -m pytest -q backend/tests
python -m compileall -q backend/core
```

Live API tests require provider credentials and an available provider server;
they are intentionally not part of the offline smoke tests.
