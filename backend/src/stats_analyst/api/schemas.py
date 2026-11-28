from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    provider: str
    model: str


class DatasetResponse(BaseModel):
    id: str
    name: str
    profile: dict[str, Any]
    preview: list[dict[str, Any]]


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class StepResponse(BaseModel):
    tool: str
    arguments: dict[str, Any]
    output: dict[str, Any]
    is_error: bool


class AnalyzeResponse(BaseModel):
    answer: str
    steps: list[StepResponse]
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    duration_seconds: float
    completed: bool


class PowerRequest(BaseModel):
    """Inputs of a power calculation; see `stats.power_analysis` for the semantics."""

    design: Literal["two_means", "two_proportions", "anova"]
    solve_for: Literal["sample_size", "power", "mde"] = "sample_size"
    alpha: float = Field(default=0.05, gt=0, lt=1)
    power: float | None = Field(default=None, gt=0, lt=1)
    alternative: Literal["two-sided", "one-sided"] = "two-sided"
    n_per_group: int | None = Field(default=None, ge=2)
    ratio: float = Field(default=1.0, gt=0)
    effect_size: float | None = None
    mean_difference: float | None = None
    std_dev: float | None = Field(default=None, gt=0)
    baseline_rate: float | None = Field(default=None, gt=0, lt=1)
    target_rate: float | None = Field(default=None, gt=0, lt=1)
    absolute_lift: float | None = None
    relative_lift: float | None = None
    k_groups: int | None = Field(default=None, ge=2)
    eta_squared: float | None = Field(default=None, gt=0, lt=1)


class PowerResponse(BaseModel):
    design: str
    solve_for: str
    method: str
    alpha: float
    power: float
    alternative: str
    effect_size: dict[str, float | None]
    sample_size: dict[str, float]
    assumptions: list[str]
    warnings: list[str]
