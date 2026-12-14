from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

Message = dict[str, Any]


class Window:
    """
    Builds the final model-visible context.
    """

    def __init__(self) -> None:

        self.os_name = platform.system()

        self.system_instruction: str = ""
        self.execution_state: str = ""
        self.runtime: dict[str, Any] = self._base_runtime()

        self.conversation: list[Message] = []

    def _base_runtime(self) -> dict[str, Any]:

        return {
            "os": self.os_name,
            "cwd": str(Path.cwd()),
            "date": datetime.now().strftime("%Y-%m-%d (%A)"),
        }

    def set_system(
        self,
        instruction: str,
    ) -> None:
        self.system_instruction = str(instruction or "").strip()

    def set_execution_state(
        self,
        state: str | None,
    ) -> None:
        self.execution_state = str(state or "").strip()

    def set_runtime(
        self,
        workspace: str | None = None,
    ) -> None:
        self.runtime = self._base_runtime()

        if workspace:
            self.runtime["workspace"] = str(Path(workspace).expanduser().resolve())

    def set_conversation(
        self,
        content: list[Message],
    ) -> None:
        self.conversation = list(content or [])

    @staticmethod
    def _serialize(
        content: Any,
    ) -> str:
        if isinstance(content, str):
            return content

        return json.dumps(
            content,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    @classmethod
    def _section(
        cls,
        name: str,
        content: Any,
    ) -> str:
        return f"<{name}>\n{cls._serialize(content)}\n</{name}>"

    def build_system_content(self) -> str:

        sections: list[str] = []

        if self.system_instruction:
            sections.append(self.system_instruction)
        if self.execution_state:
            sections.append(self._section("execution_state", self.execution_state))

        sections.append(self._section("runtime", self.runtime))

        return "\n\n".join(sections)

    def get_prompt(self) -> list[Message]:

        messages: list[Message] = []

        system_content = self.build_system_content()

        if system_content:
            messages.append(
                {
                    "role": "system",
                    "content": system_content,
                }
            )

        messages.extend(self.conversation)

        return messages
