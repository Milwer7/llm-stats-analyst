"""Run the agent graph on one dataset and turn its message history into a result."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from stats_analyst.agent.graph import DATASET_KEY, build_graph
from stats_analyst.llm import ConfiguredModel


@dataclass(frozen=True)
class AnalysisStep:
    tool: str
    arguments: dict[str, Any]
    output: dict[str, Any]
    is_error: bool


@dataclass
class AnalysisResult:
    answer: str
    steps: list[AnalysisStep] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0.0
    completed: bool = True


_INCOMPLETE_ANSWER = (
    "The analysis hit the step limit before reaching a conclusion. "
    "The tool results below are still valid."
)


class StatisticalAnalyst:
    def __init__(self, llm: ConfiguredModel, max_steps: int = 8) -> None:
        self._llm = llm
        self._max_steps = max_steps
        self._graph = build_graph(llm, max_steps)

    def analyze(self, df: pd.DataFrame, question: str) -> AnalysisResult:
        started = time.perf_counter()
        state = self._graph.invoke(
            {"messages": [HumanMessage(question)], "model_turns": 0},
            config={
                "configurable": {DATASET_KEY: df},
                # Each model turn is two graph steps (model + tools), plus slack.
                "recursion_limit": 2 * self._max_steps + 4,
            },
        )
        result = summarize(state["messages"])
        result.provider = self._llm.provider
        result.model = self._llm.model
        result.duration_seconds = round(time.perf_counter() - started, 3)
        return result


def summarize(messages: list[BaseMessage]) -> AnalysisResult:
    """Collect the final answer, the tool trace and token usage from a finished run."""
    result = AnalysisResult(answer="")
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"] or call["name"]] = (call["name"], call["args"])
            if message.usage_metadata:
                result.input_tokens += message.usage_metadata["input_tokens"]
                result.output_tokens += message.usage_metadata["output_tokens"]
        elif isinstance(message, ToolMessage):
            name, arguments = calls.get(message.tool_call_id, (message.name or "", {}))
            output = message.artifact if isinstance(message.artifact, dict) else {}
            result.steps.append(AnalysisStep(name, arguments, output, message.status == "error"))

    last = messages[-1]
    if isinstance(last, AIMessage) and not last.tool_calls:
        result.answer = last.text.strip()
    else:
        result.completed = False
        result.answer = _INCOMPLETE_ANSWER
    return result
