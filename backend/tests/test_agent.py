from __future__ import annotations

import pandas as pd
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from stats_analyst.agent import StatisticalAnalyst
from stats_analyst.agent.tools import run_tool, tool_specs
from tests.fakes import configured, final_turn, scripted, tool_turn


def test_agent_runs_tools_and_returns_final_answer(experiment: pd.DataFrame) -> None:
    llm = scripted(
        [
            tool_turn("describe_dataset"),
            tool_turn(
                "ab_test_proportions",
                outcome_column="converted",
                group_column="group",
                control="control",
                treatment="treatment",
            ),
            final_turn("**Answer**: treatment converts better."),
        ]
    )
    result = StatisticalAnalyst(configured(llm)).analyze(
        experiment, "Does treatment convert better?"
    )

    assert result.completed
    assert result.answer.startswith("**Answer**")
    assert [step.tool for step in result.steps] == ["describe_dataset", "ab_test_proportions"]
    assert result.steps[1].output["significant"] is True
    # The tool result must be fed back to the model on the following turn.
    last_sent = llm.calls[-1][-1]
    assert isinstance(last_sent, ToolMessage) and last_sent.name == "ab_test_proportions"
    assert isinstance(llm.calls[0][0], SystemMessage)
    assert len(llm.bound_tools) == len(tool_specs())
    assert result.input_tokens == 200 and result.output_tokens == 20


def test_tool_errors_are_returned_to_the_model(experiment: pd.DataFrame) -> None:
    llm = scripted([tool_turn("describe_column", column="does_not_exist"), final_turn("Sorry.")])
    result = StatisticalAnalyst(configured(llm)).analyze(experiment, "Describe a column")
    assert result.steps[0].is_error
    assert "Unknown column" in result.steps[0].output["error"]


def test_step_limit_marks_result_incomplete(experiment: pd.DataFrame) -> None:
    llm = scripted([tool_turn("describe_dataset") for _ in range(3)])
    result = StatisticalAnalyst(configured(llm), max_steps=3).analyze(experiment, "Loop forever")
    assert not result.completed
    assert len(result.steps) == 3


def test_run_tool_rejects_unknown_tools_and_arguments(experiment: pd.DataFrame) -> None:
    assert run_tool("drop_table", {}, experiment).is_error
    outcome = run_tool("describe_dataset", {"sql": "x"}, experiment)
    assert outcome.is_error and "Unexpected" in outcome.output["error"]


def test_power_tool_plans_from_a_baseline_and_reports_bad_arguments(
    experiment: pd.DataFrame,
) -> None:
    outcome = run_tool(
        "power_analysis",
        {"design": "two_proportions", "baseline_rate": 0.1, "relative_lift": 0.2},
        experiment,
    )
    assert not outcome.is_error
    assert outcome.output["sample_size"]["group_1"] > 0

    missing_lift = run_tool(
        "power_analysis", {"design": "two_proportions", "baseline_rate": 0.1}, experiment
    )
    assert missing_lift.is_error and "relative_lift" in missing_lift.output["error"]


def test_parallel_tool_calls_in_one_turn_are_all_executed(experiment: pd.DataFrame) -> None:
    parallel = AIMessage(
        content="",
        tool_calls=[
            {"id": "1", "name": "describe_dataset", "args": {}, "type": "tool_call"},
            {
                "id": "2",
                "name": "describe_column",
                "args": {"column": "value"},
                "type": "tool_call",
            },
        ],
    )
    llm = scripted([parallel, final_turn("Done.")])
    result = StatisticalAnalyst(configured(llm)).analyze(experiment, "Describe the data")
    assert [step.tool for step in result.steps] == ["describe_dataset", "describe_column"]
    assert result.steps[1].arguments == {"column": "value"}


def test_answer_from_content_blocks_is_flattened(experiment: pd.DataFrame) -> None:
    blocks = AIMessage(
        content=[{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Two."}]
    )
    result = StatisticalAnalyst(configured(scripted([blocks]))).analyze(experiment, "Hi there")
    assert result.answer == "Part one. Two."
