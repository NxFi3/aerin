from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, Callable, ClassVar

import httpx

try:
    import ollama
except ImportError:
    ollama = None

from backend.core.provider.providers.ProviderBase import ProviderBase
from backend.core.provider.errors import OutputTokenLimitError
from backend.core.models.LLMInput import LLMInput
from backend.core.models.LLMResult import LLMResult
from backend.core.utils.logger import get_logger
from backend.core.provider.transport import run_sync

logger = get_logger("[OLLAMA]")


class OllamaProvider(ProviderBase):
    """Async Ollama provider with streaming, cancellation and timeouts."""

    name = "ollama"
    defaultModel = "qwen3.6:35b-a3b-q4_K_M"
    studio_output_token_key = "num_predict"
    studio_native_context = True

    defaultConfig: ClassVar[dict] = {
        "temperature": 0.3,
        "num_ctx": 32768,
        "num_predict": 8192,
    }

    DEFAULT_THINK: ClassVar[Any] = None

    @staticmethod
    def _prepare_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []

        for message in messages:
            if not isinstance(message, dict):
                continue

            item = dict(message)
            tool_calls = item.get("tool_calls")

            if isinstance(tool_calls, list):
                prepared_tool_calls = []

                for tool_call in tool_calls:
                    if not isinstance(tool_call, dict):
                        continue

                    call = dict(tool_call)
                    function = call.get("function")

                    if isinstance(function, dict):
                        function = dict(function)
                        arguments = function.get("arguments", {})

                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except (json.JSONDecodeError, TypeError, ValueError):
                                logger.warning(
                                    "Invalid Ollama tool arguments; using empty dict."
                                )
                                arguments = {}

                        if not isinstance(arguments, dict):
                            arguments = {}

                        function["arguments"] = arguments
                        call["function"] = function

                    prepared_tool_calls.append(call)

                item["tool_calls"] = prepared_tool_calls

            prepared.append(item)

        return prepared

    @classmethod
    def _resolve_think(cls, options: dict[str, Any]) -> Any:
        if "think" in options:
            return options.pop("think")

        return cls.DEFAULT_THINK

    @staticmethod
    def _emit_stream_event(
        callback: Callable[[dict[str, Any]], None] | None,
        event_type: str,
        **payload: Any,
    ) -> None:
        if not callable(callback):
            return

        try:
            callback({"type": event_type, **payload})
        except Exception as exc:
            logger.debug(f"Stream callback failed: {type(exc).__name__}: {exc}")

    def generate(self, inputs: LLMInput) -> LLMResult:
        """Synchronous facade retained for the context/runtime layer."""
        if inputs.stop_event is not None and inputs.stop_event.is_set():
            raise InterruptedError("Generation cancelled")
        return run_sync(self._request(inputs))

    async def agenerate(self, inputs: LLMInput) -> LLMResult:
        """Native async entry point for notebook and async application callers."""
        if inputs.stop_event is not None and inputs.stop_event.is_set():
            raise InterruptedError("Generation cancelled")
        return await self._request(inputs)

    async def _request(self, inputs: LLMInput) -> LLMResult:
        if ollama is None:
            raise RuntimeError(
                "Install the optional 'ollama' Python package to use this provider."
            )

        options = {**self.defaultConfig, **(inputs.options or {})}
        think = self._resolve_think(options)

        def seconds(key: str, default: Any, optional: bool = False):
            value = options.pop(key, default)

            if optional and value is None:
                return None

            if isinstance(value, bool):
                raise ValueError(f"{key} must be positive seconds")

            value = float(value)

            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite positive seconds")

            return value

        read_timeout = seconds("request_timeout_seconds", None, optional=True)
        connect_timeout = seconds("connect_timeout_seconds", 10)
        total_timeout = seconds("total_timeout_seconds", None, optional=True)

        host = options.pop("base_url", None)

        client = ollama.AsyncClient(
            host=host,
            timeout=httpx.Timeout(
                connect=connect_timeout,
                read=read_timeout,
                write=30,
                pool=10,
            ),
        )

        started = time.monotonic()

        progress = {
            "last_chunk": started,
            "chunks": 0,
            "phase": "waiting for response",
        }

        callback = inputs.stream_callback
        model = inputs.model_name or self.defaultModel

        async def consume():
            self._emit_stream_event(
                callback,
                "generation_start",
                model=model,
                think=think,
                streaming=True,
            )

            stream = await client.chat(
                model=model,
                messages=self._prepare_messages(inputs.messages),
                tools=inputs.tools or [],
                think=think,
                options=options,
                stream=True,
            )

            content = []
            thinking = []
            calls = []

            final = None
            chunks = 0

            try:
                async for chunk in stream:
                    final = chunk
                    chunks += 1

                    progress.update(
                        last_chunk=time.monotonic(),
                        chunks=chunks,
                        phase="streaming",
                    )

                    message = chunk.message

                    if message is None:
                        continue

                    if message.thinking:
                        thinking.append(message.thinking)

                        self._emit_stream_event(
                            callback,
                            "thinking_delta",
                            text=message.thinking,
                        )

                    if message.content:
                        content.append(message.content)

                        self._emit_stream_event(
                            callback,
                            "content_delta",
                            text=message.content,
                        )

                    calls.extend(message.tool_calls or [])

            finally:
                await stream.aclose()

            if final is None or not final.done:
                raise RuntimeError("Ollama stream ended without completion marker.")

            if getattr(final, "done_reason", None) == "length":
                raise OutputTokenLimitError(
                    "Ollama reached its output token limit.",
                    recovery_hint=(
                        "Continue the same task in smaller steps "
                        "and avoid repeating completed work."
                    ),
                )

            serialized = [
                call.model_dump() if hasattr(call, "model_dump") else dict(call)
                for call in calls
            ]

            message = {
                "role": "assistant",
                "content": "".join(content),
            }

            if serialized:
                message["tool_calls"] = serialized

            reasoning = "".join(thinking) or None

            usage = int(final.prompt_eval_count or 0) + int(final.eval_count or 0)

            self._emit_stream_event(
                callback,
                "generation_done",
                usage=usage,
                stream_chunks=chunks,
            )

            return LLMResult(
                message["content"],
                message,
                serialized,
                reasoning,
                usage,
                raw=final,
            )

        request = asyncio.create_task(consume())
        next_heartbeat = started + 2

        try:
            while not request.done():
                if inputs.stop_event is not None and inputs.stop_event.is_set():
                    self._emit_stream_event(callback, "generation_stopped")
                    raise InterruptedError("Generation cancelled")

                now = time.monotonic()

                if total_timeout is not None and now - started >= total_timeout:
                    raise TimeoutError(
                        f"Ollama total timeout elapsed for model {model}."
                    )

                if now >= next_heartbeat:
                    self._emit_stream_event(
                        callback,
                        "generation_wait",
                        elapsed_seconds=round(now - started, 1),
                        idle_seconds=round(
                            now - progress["last_chunk"],
                            1,
                        ),
                        stream_chunks=progress["chunks"],
                        phase=progress["phase"],
                    )

                    next_heartbeat = now + 2

                await asyncio.wait({request}, timeout=0.05)

            if inputs.stop_event is not None and inputs.stop_event.is_set():
                raise InterruptedError("Generation cancelled")

            return await request

        except httpx.TimeoutException as exc:
            raise TimeoutError(
                f"Ollama {type(exc).__name__} for model {model}."
            ) from exc

        except (httpx.ConnectError, ConnectionError) as exc:
            raise ConnectionError(
                f"Cannot reach Ollama for model {model}. "
                "Check the server and OLLAMA_HOST."
            ) from exc

        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            await client.close()
