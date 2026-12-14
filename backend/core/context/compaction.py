from backend.core.context.prompts.compactor import BuildCompactorPrompt
from backend.core.provider.LlmProviderManager import LlmProvider
from backend.core.provider.invoke import invoke
from backend.core.utils.logger import get_logger


class compaction:
    def __init__(
        self,
        llm_provider: LlmProvider,
    ) -> None:
        self.llm_provider = llm_provider
        self.logger = get_logger("[compaction]")

    def compact(
        self,
        context: str,
        max_length: int,
        stop_event=None,
    ) -> str:

        if not context or not context.strip():
            return ""

        try:
            prompt = BuildCompactorPrompt(
                "",
                max_length,
            )

            # Compaction is a summarization job, not an agent-thinking turn.
            # Reasoning models can otherwise spend the whole turn thinking
            # and return an empty response, which used to make compaction fail.
            result = invoke(
                self.llm_provider,
                messages=[
                    {
                        "role": "system",
                        "content": prompt,
                    },
                    {"role": "user", "content": context},
                ],
                options={"think": False},
                stop_event=stop_event,
            )

            if result is None:
                self.logger.error("Compactor received no LLM result.")
                return ""

            compacted = str(result.response or "").strip()

            if not compacted:
                self.logger.error("Compactor returned empty response.")
                return ""

            return compacted

        except InterruptedError:
            raise
        except Exception as exc:
            self.logger.error(f"Compaction error: {exc}")
            return ""
