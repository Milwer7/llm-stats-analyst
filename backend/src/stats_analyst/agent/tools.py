"""Tools the agent can call. Each tool wraps a pure function bound to one dataset."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from stats_analyst import stats
from stats_analyst.datasets import profile_column, profile_dataset
from stats_analyst.stats.power import ALTERNATIVES, DESIGNS, SOLVE_FOR
from stats_analyst.stats.validation import StatisticalInputError


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments object

    def to_openai(self) -> dict[str, Any]:
        """OpenAI-style function schema, accepted by every LangChain chat model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


ToolHandler = Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any]]

_ALPHA = {"type": "number", "description": "Significance level, default 0.05.", "default": 0.05}


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _str(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    handler: ToolHandler


def _num(description: str) -> dict[str, str]:
    return {"type": "number", "description": description}


def _power(_: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    # Planning does not read the dataset; baselines and SDs come from other tools' outputs.
    return stats.power_analysis(**args).to_dict()


def _test(func: Callable[..., stats.TestResult]) -> ToolHandler:
    return lambda df, args: func(df, **args).to_dict()


TOOLS: dict[str, Tool] = {
    tool.spec.name: tool
    for tool in [
        Tool(
            ToolSpec(
                name="describe_dataset",
                description="List columns with their type, missing values and levels. Call first.",
                parameters=_schema({}, []),
            ),
            lambda df, _: profile_dataset(df),
        ),
        Tool(
            ToolSpec(
                name="describe_column",
                description="Detailed profile of one column: quantiles, skewness and outliers "
                "for numeric columns, level counts for categorical ones.",
                parameters=_schema({"column": _str("Column name.")}, ["column"]),
            ),
            lambda df, args: profile_column(df, **args),
        ),
        Tool(
            ToolSpec(
                name="compare_means",
                description="Compare a numeric outcome between two groups. method='auto' checks "
                "normality and picks Welch's t-test or Mann-Whitney U. Returns effect sizes.",
                parameters=_schema(
                    {
                        "value_column": _str("Numeric outcome column."),
                        "group_column": _str("Column that defines the groups."),
                        "group_a": _str("First group label."),
                        "group_b": _str("Second group label."),
                        "method": {"type": "string", "enum": ["auto", "welch", "mann_whitney"]},
                        "alpha": _ALPHA,
                    },
                    ["value_column", "group_column", "group_a", "group_b"],
                ),
            ),
            _test(stats.compare_means),
        ),
        Tool(
            ToolSpec(
                name="compare_many_groups",
                description="Compare a numeric outcome across 3+ groups (one-way ANOVA with "
                "Levene check, plus Kruskal-Wallis).",
                parameters=_schema(
                    {
                        "value_column": _str("Numeric outcome column."),
                        "group_column": _str("Column that defines the groups."),
                        "alpha": _ALPHA,
                    },
                    ["value_column", "group_column"],
                ),
            ),
            _test(stats.compare_many_groups),
        ),
        Tool(
            ToolSpec(
                name="ab_test_proportions",
                description="A/B test for a binary outcome (e.g. conversion): two-proportion "
                "z-test with absolute and relative lift and a CI for the difference.",
                parameters=_schema(
                    {
                        "outcome_column": _str("Binary outcome column (0/1, true/false, yes/no)."),
                        "group_column": _str("Column with the variant label."),
                        "control": _str("Control group label."),
                        "treatment": _str("Treatment group label."),
                        "alpha": _ALPHA,
                    },
                    ["outcome_column", "group_column", "control", "treatment"],
                ),
            ),
            _test(stats.two_proportion_test),
        ),
        Tool(
            ToolSpec(
                name="bootstrap_difference",
                description="Distribution-free comparison of two groups: bootstrap CI for the "
                "difference in mean or median, and a permutation-test p-value. Use when data "
                "is skewed or has outliers.",
                parameters=_schema(
                    {
                        "value_column": _str("Numeric outcome column."),
                        "group_column": _str("Column that defines the groups."),
                        "group_a": _str("First group label."),
                        "group_b": _str("Second group label."),
                        "statistic": {"type": "string", "enum": ["mean", "median"]},
                        "n_resamples": {"type": "integer", "minimum": 100, "maximum": 20000},
                        "alpha": _ALPHA,
                    },
                    ["value_column", "group_column", "group_a", "group_b"],
                ),
            ),
            _test(stats.bootstrap_difference),
        ),
        Tool(
            ToolSpec(
                name="chi_square_independence",
                description="Chi-square test of independence between two categorical columns, "
                "with Cramer's V.",
                parameters=_schema(
                    {
                        "column_a": _str("First categorical column."),
                        "column_b": _str("Second categorical column."),
                        "alpha": _ALPHA,
                    },
                    ["column_a", "column_b"],
                ),
            ),
            _test(stats.chi_square_independence),
        ),
        Tool(
            ToolSpec(
                name="correlation",
                description="Pearson (linear) or Spearman (monotonic, robust) correlation "
                "between two numeric columns.",
                parameters=_schema(
                    {
                        "column_x": _str("First numeric column."),
                        "column_y": _str("Second numeric column."),
                        "method": {"type": "string", "enum": ["pearson", "spearman"]},
                        "alpha": _ALPHA,
                    },
                    ["column_x", "column_y"],
                ),
            ),
            _test(stats.correlation),
        ),
        Tool(
            ToolSpec(
                name="power_analysis",
                description="Plan an experiment or judge its sensitivity: solve for the sample "
                "size, the power, or the minimum detectable effect (mde) of a two-means t-test, "
                "a two-proportions z-test or a one-way ANOVA. Give the other two quantities. "
                "Never use it to compute 'observed power' from a finished test's effect.",
                parameters=_schema(
                    {
                        "design": {"type": "string", "enum": list(DESIGNS)},
                        "solve_for": {
                            "type": "string",
                            "enum": list(SOLVE_FOR),
                            "description": "Unknown to solve for, default sample_size.",
                        },
                        "alpha": _ALPHA,
                        "power": _num("Target power, default 0.8. Omit when solve_for=power."),
                        "alternative": {
                            "type": "string",
                            "enum": list(ALTERNATIVES),
                            "description": "Default two-sided.",
                        },
                        "n_per_group": {
                            "type": "integer",
                            "minimum": 2,
                            "description": "Size of the first (control) group. Required when "
                            "solve_for is power or mde.",
                        },
                        "ratio": _num("n_group_2 / n_group_1, default 1."),
                        "effect_size": _num("Cohen's d (two_means) or Cohen's f (anova)."),
                        "mean_difference": _num("two_means: raw difference to detect."),
                        "std_dev": _num("two_means: outcome standard deviation."),
                        "baseline_rate": _num("two_proportions: control rate in (0, 1)."),
                        "target_rate": _num("two_proportions: treatment rate to detect."),
                        "absolute_lift": _num("two_proportions: e.g. 0.02 for +2 points."),
                        "relative_lift": _num("two_proportions: e.g. 0.1 for +10%."),
                        "k_groups": {"type": "integer", "minimum": 2, "description": "anova."},
                        "eta_squared": _num("anova: alternative to effect_size."),
                    },
                    ["design"],
                ),
            ),
            _power,
        ),
    ]
}


def tool_specs() -> list[ToolSpec]:
    return [tool.spec for tool in TOOLS.values()]


@dataclass(frozen=True)
class ToolOutcome:
    output: dict[str, Any]
    is_error: bool

    def to_json(self) -> str:
        return json.dumps(self.output, default=str)


def run_tool(name: str, arguments: dict[str, Any], df: pd.DataFrame) -> ToolOutcome:
    """Execute a tool, turning bad arguments into an error the model can recover from."""
    tool = TOOLS.get(name)
    if tool is None:
        return ToolOutcome({"error": f"Unknown tool '{name}'. Available: {list(TOOLS)}"}, True)
    allowed = set(tool.spec.parameters["properties"])
    unexpected = set(arguments) - allowed
    if unexpected:
        return ToolOutcome(
            {"error": f"Unexpected arguments {sorted(unexpected)} for '{name}'."}, True
        )
    try:
        return ToolOutcome(tool.handler(df, arguments), False)
    except (StatisticalInputError, TypeError) as exc:
        return ToolOutcome({"error": str(exc)}, True)
