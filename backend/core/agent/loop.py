from __future__ import annotations

import json
import queue
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from threading import Event
from typing import Any
from backend.core.context.builder import Builder
from backend.core.provider.LlmProviderManager import LlmProvider
from backend.core.tools.ToolManager import ToolManager
from backend.core.security.securityService import security
from backend.core.memory.ShortTerm.STM import STM
from backend.core.models.LLMInput import LLMInput
from backend.core.models.LLMResult import LLMResult
from backend.core.models.MemoryItem import MemoryItem
from backend.core.models.ContextEvent import (
    ContextRole,
    ContextEvent,
    ContextPriority,
    ContextType,
)
from backend.core.models.ToolCall import ToolCall
from backend.core.models.ToolResult import ToolResult


class loop:
    DEFAULT_MAX_ITERATIONS = 100
    DEFAULT_RECENT_CONTEXT_LIMIT = 160
    DEFAULT_SEARCH_CONTEXT_TOP_K = 3

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

        if not isinstance(self.config, dict):
            raise TypeError("Agent config must be a dictionary")
        # LLM Provider
        self.provider = LlmProvider(self.config)

        # Context Builder
        self.builder = Builder(
            self.config,
            self.provider,
        )
        self.memory = STM()
        
        # Tools + Security
        self.toolmanager = ToolManager(self.config)
        self.tools = {}
        self._tool_discovery()

        self.security = self.toolmanager.security
        
    def _tool_discovery(self):
        self.tools = self.toolmanager.get_tools()
    def set_uuid(self,value):
        self.uuid = value 
    def _get_events(self):
        return self.memory.get_recent(self.uuid,self.DEFAULT_RECENT_CONTEXT_LIMIT)
    def _execute_tools(self,tool_calls):
        dispatched = self.toolmanager.dispatcher.dispatch(tool_calls)
        return self.toolmanager.execute(dispatched)     
    def _make_messages(self,task):
        similar_memories = self.memory.search(self.uuid,task.content,self.DEFAULT_SEARCH_CONTEXT_TOP_K)
        events = self._get_events()
        return self.builder.build_context(events,task,similar_memories=similar_memories)
    def _convert_tools_to_contextEvent(self,tool_calls,tool_results):
    
    def run(self,task:ContextEvent):
        for step in range(self.DEFAULT_MAX_ITERATIONS):

            context = self._make_messages(task)
            model_result = await self.provider.agenerate(context,self.tools)
            
            if model_result.tool_calls is None:
                return model_result.response
            tool_calls = model_result.tool_calls
            tool_result = self._execute_tools(tool_calls)
            self.memory.add(self.uuid,)
