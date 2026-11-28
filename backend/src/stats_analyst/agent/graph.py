"""The agent as a LangGraph state machine: model -> tools -> model ... -> final answer.

    START -> model --(tool calls)--> tools --(turns left)--> model
               |                       |
               +--(no tool calls)--> END <--(step limit)--+

The graph is built by hand rather than with a prebuilt ReAct agent so that the step limit,
error handling and the dataset binding stay explicit and testable.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict, cast

import pandas as pd
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from stats_analyst.agent.prompts import SYSTEM_PROMPT
from stats_analyst.agent.tools import run_tool, tool_specs
from stats_analyst.llm import ConfiguredModel, LLMError, to_llm_error

DATASET_KEY = "dataset"


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    model_turns: int


def build_graph(llm: ConfiguredModel, max_steps: int) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the agent graph. The dataset is passed per run via `config["configurable"]`."""
    model = llm.chat.bind_tools([spec.to_openai() for spec in tool_specs()], **llm.bind_kwargs)
    system = SystemMessage(SYSTEM_PROMPT)

    def call_model(state: AgentState) -> dict[str, Any]:
        try:
            reply = model.invoke([system, *state["messages"]])
        except LLMError:
            raise
        except Exception as exc:
            error = to_llm_error(exc)
            if error is None:
                raise
            raise error from exc
        if reply.response_metadata.get("stop_reason") == "refusal":
            raise LLMError("The model declined this request.")
        return {"messages": [reply], "model_turns": state["model_turns"] + 1}

    def call_tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        df = cast(pd.DataFrame, config.get("configurable", {})[DATASET_KEY])
        request = cast(AIMessage, state["messages"][-1])
        results = []
        for call in request.tool_calls:
            outcome = run_tool(call["name"], call["args"], df)
            results.append(
                ToolMessage(
                    content=outcome.to_json(),
                    tool_call_id=call["id"] or call["name"],
                    name=call["name"],
                    status="error" if outcome.is_error else "success",
                    artifact=outcome.output,
                )
            )
        return {"messages": results}

    def after_model(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "__end__"

    def after_tools(state: AgentState) -> Literal["model", "__end__"]:
        return "model" if state["model_turns"] < max_steps else "__end__"

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model)
    graph.add_conditional_edges("tools", after_tools)
    return graph.compile()
