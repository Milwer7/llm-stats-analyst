from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import Field

from stats_analyst.llm import ConfiguredModel


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed sequence of assistant turns and records what it was sent."""

    turns: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, AIMessage]:
        self.bound_tools = list(tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.turns.pop(0))])


def scripted(turns: Iterable[AIMessage]) -> ScriptedChatModel:
    return ScriptedChatModel(turns=list(turns))


def configured(chat: BaseChatModel) -> ConfiguredModel:
    return ConfiguredModel(provider="fake", model="scripted", chat=chat)


def tool_turn(name: str, **arguments: object) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": f"call-{name}", "name": name, "args": arguments, "type": "tool_call"}],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


def final_turn(text: str) -> AIMessage:
    return AIMessage(content=text)
