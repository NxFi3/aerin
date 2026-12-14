from __future__ import annotations

import json
from dataclasses import replace
from threading import Event
from typing import Any
from uuid import UUID, uuid4

from backend.core.context.builder import Builder
from backend.core.memory.ShortTerm.STM import STM
from backend.core.models.ContextEvent import (
    ContextEvent,
    ContextRole,
    ContextType,
)
from backend.core.provider.LlmProviderManager import LlmProvider
from backend.core.tools.ToolManager import ToolManager


class AgentLoop:
    """Minimal async agent loop connecting context, provider, tools, and STM."""

    DEFAULT_MAX_ITERATIONS = 20
    DEFAULT_RECENT_CONTEXT_LIMIT = 160
    DEFAULT_SEARCH_CONTEXT_TOP_K = 3

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = {} if config is None else config
        if not isinstance(self.config, dict):
            raise TypeError("Agent config must be a dictionary")

        self.provider = LlmProvider(self.config)
        self.builder = Builder(self.config, self.provider)

        memory_config = self.config.get("memory") or {}
        if not isinstance(memory_config, dict):
            raise TypeError("config['memory'] must be a dictionary")
        self.memory = STM(db_path=memory_config.get("stm_path", "data/stm.db"))

        self.toolmanager = ToolManager(self.config)
        self.security = self.toolmanager.security

        self.session_id: UUID | str = uuid4()
        self.stop_event = Event()
        self.tools: list[dict[str, Any]] = []

        self.toolmanager.set_llm_provider(self.provider)
        self.toolmanager.set_context_store(self.memory, lambda: self.session_id)
        self.toolmanager.stop_event = self.stop_event

        runtime_config = self.config.get("runtime") or {}
        if not isinstance(runtime_config, dict):
            raise TypeError("config['runtime'] must be a dictionary")
        try:
            configured_limit = int(
                runtime_config.get(
                    "max_agent_iterations", self.DEFAULT_MAX_ITERATIONS
                )
            )
        except (TypeError, ValueError):
            configured_limit = self.DEFAULT_MAX_ITERATIONS
        self.max_iterations = max(1, min(configured_limit, 100))

    def set_uuid(self, value: UUID | str) -> None:
        """Set the persistent STM session identifier."""
        if not isinstance(value, (UUID, str)) or not str(value).strip():
            raise ValueError("session id must be a non-empty UUID or string")
        self.session_id = value

    def _tool_discovery(self) -> list[dict[str, Any]]:
        self.tools = self.toolmanager.get_tools()
        return self.tools

    def _get_events(self) -> list[ContextEvent]:
        return self.memory.get_recent(
            self.session_id,
            self.DEFAULT_RECENT_CONTEXT_LIMIT,
        )

    def _next_step(self) -> int:
        return max((event.step for event in self._get_events()), default=0) + 1

    @staticmethod
    def _task_payload(task: ContextEvent) -> dict[str, Any]:
        return {
            "id": str(task.id),
            "content": task.content,
            "step": task.step,
            "timestamp": task.timestamp.isoformat(),
        }

    def _make_messages(self, task: ContextEvent) -> list[dict[str, Any]]:
        events = self._get_events()
        similar_memories = self.memory.search(
            self.session_id,
            task.content,
            self.DEFAULT_SEARCH_CONTEXT_TOP_K,
        )
        # The current request is already present in recent events; do not
        # duplicate it as a retrieved memory.
        similar_memories = [
            item for item in similar_memories if str(item.id) != str(task.id)
        ]
        return self.builder.build_context(
            events,
            self._task_payload(task),
            similar_memories=similar_memories,
        )

    def _execute_tools(self, raw_tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
        dispatched = self.toolmanager.dispatcher.dispatch(raw_tool_calls)
        return self.toolmanager.execute(dispatched)

    def _store_assistant_message(
        self,
        result: Any,
        step: int,
    ) -> None:
        message = result.message if isinstance(result.message, dict) else {}
        content = str(result.response or message.get("content") or "")
        self.memory.add(
            self.session_id,
            ContextEvent(
                role=ContextRole.ASSISTANT,
                type=ContextType.MESSAGE,
                content=content,
                step=step,
                metadata={"llm_message": message},
            ),
        )

    def _store_tool_results(
        self,
        execution: dict[str, Any],
        step: int,
    ) -> None:
        for result in execution.get("results", []):
            payload = {
                "name": result.name,
                "success": result.success,
                "tool_call_id": result.metadata.get("tool_call_id"),
                "summary": result.summary,
                "evidence": result.evidence,
                "effects": result.effects,
                "content": result.content,
            }
            self.memory.add(
                self.session_id,
                ContextEvent(
                    role=ContextRole.TOOL,
                    type=ContextType.TOOL_RESULT,
                    content=json.dumps(payload, ensure_ascii=False, default=str),
                    step=step,
                    metadata={"tool_call_id": result.metadata.get("tool_call_id")},
                ),
            )

    async def run(self, task: ContextEvent | str) -> str:
        """Run one user request until the model answers or the step limit is hit."""
        if isinstance(task, str):
            task = ContextEvent(
                role=ContextRole.USER,
                type=ContextType.MESSAGE,
                content=task.strip(),
            )
        elif not isinstance(task, ContextEvent):
            raise TypeError("task must be a string or ContextEvent")

        if task.role != ContextRole.USER or task.type != ContextType.MESSAGE:
            raise ValueError("task must be a user message ContextEvent")
        if not task.content.strip():
            raise ValueError("task content must not be empty")

        step = self._next_step()
        if task.step <= 0:
            task = replace(task, step=step)
        self.memory.add(self.session_id, task)

        self.stop_event = Event()
        self.toolmanager.stop_event = self.stop_event

        for iteration in range(self.max_iterations):
            messages = self._make_messages(task)
            tools = self._tool_discovery()
            result = await self.provider.agenerate(
                messages,
                tools=tools,
                stop_event=self.stop_event,
            )

            self._store_assistant_message(result, task.step + iteration)

            tool_calls = result.tool_calls or []
            if not tool_calls:
                return result.response or ""

            execution = self._execute_tools(tool_calls)
            self._store_tool_results(execution, task.step + iteration)

        raise RuntimeError(
            f"Agent stopped after reaching the {self.max_iterations}-iteration limit"
        )

    def cancel(self) -> None:
        """Request cancellation of the active generation/tool execution."""
        self.stop_event.set()

    def close(self) -> None:
        """Release resources owned by this loop."""
        try:
            self.toolmanager.close()
        finally:
            self.memory.close()


# Backwards-compatible import for the earlier lowercase class name.
loop = AgentLoop
