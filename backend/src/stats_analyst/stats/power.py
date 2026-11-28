"""Power analysis and sample-size planning for the tests the agent can run.

Exactly one of sample size, power or minimum detectable effect (MDE) is solved for, given the
other two and the significance level. Effects are expressed on a standardized scale (Cohen's
d, h or f) and translated back to the raw scale whenever the inputs allow it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower

from stats_analyst.stats.results import json_safe
from stats_analyst.stats.validation import StatisticalInputError, require_alpha

Design = Literal["two_means", "two_proportions", "anova"]
SolveFor = Literal["sample_size", "power", "mde"]
Alternative = Literal["two-sided", "one-sided"]

DESIGNS: tuple[str, ...] = ("two_means", "two_proportions", "anova")
SOLVE_FOR: tuple[str, ...] = ("sample_size", "power", "mde")
ALTERNATIVES: tuple[str, ...] = ("two-sided", "one-sided")

_MIN_EXPECTED_COUNT = 10
_CONVENTIONAL_POWER = 0.8


@dataclass(frozen=True)
class PowerResult:
    """Outcome of a power calculation, ready to be serialized for the LLM or the UI."""

    design: str
    solve_for: str
    method: str
    alpha: float
    power: float
    alternative: str
    effect_size: dict[str, float]
    sample_size: dict[str, float]
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        cleaned: dict[str, Any] = json_safe(asdict(self))
        return cleaned


def power_analysis(
    design: Design,
    solve_for: SolveFor = "sample_size",
    *,
    alpha: float = 0.05,
    power: float | None = None,
    alternative: Alternative = "two-sided",
    n_per_group: int | None = None,
    ratio: float = 1.0,
    effect_size: float | None = None,
    mean_difference: float | None = None,
    std_dev: float | None = None,
    baseline_rate: float | None = None,
    target_rate: float | None = None,
    absolute_lift: float | None = None,
    relative_lift: float | None = None,
    k_groups: int | None = None,
    eta_squared: float | None = None,
) -> PowerResult:
    """Solve for sample size, power or MDE of a two-means, two-proportions or ANOVA design.

    `n_per_group` is the size of the first (control) group; the second group has `ratio` times
    as many observations. For ANOVA all `k_groups` groups have `n_per_group` observations.
    `power` defaults to 0.8 when it is an input.
    """
    require_alpha(alpha)
    _require_choice("design", design, DESIGNS)
    _require_choice("solve_for", solve_for, SOLVE_FOR)
    _require_choice("alternative", alternative, ALTERNATIVES)
    if solve_for != "power":
        power = _CONVENTIONAL_POWER if power is None else power
        if not alpha < power < 1:
            raise StatisticalInputError("power must be between alpha and 1.")
    elif power is not None:
        raise StatisticalInputError("Do not pass power when solving for power.")
    if solve_for == "sample_size" and n_per_group is not None:
        raise StatisticalInputError("Do not pass n_per_group when solving for sample_size.")
    if solve_for != "sample_size" and (n_per_group is None or n_per_group < 2):
        raise StatisticalInputError("n_per_group (>= 2) is required unless solving sample_size.")
    if not 0 < ratio <= 100:
        raise StatisticalInputError("ratio must be positive (n_group_2 / n_group_1).")

    problem = _Problem(alpha, power, alternative, n_per_group, ratio, solve_for)
    if design == "two_means":
        return _two_means(problem, effect_size, mean_difference, std_dev)
    if design == "two_proportions":
        return _two_proportions(problem, baseline_rate, target_rate, absolute_lift, relative_lift)
    return _anova(problem, k_groups, effect_size, eta_squared)


@dataclass(frozen=True)
class _Problem:
    alpha: float
    power: float | None
    alternative: str
    n_per_group: int | None
    ratio: float
    solve_for: str

    @property
    def sm_alternative(self) -> str:
        # Effects are passed as magnitudes, so a one-sided test is always "larger".
        return "two-sided" if self.alternative == "two-sided" else "larger"


# --- Designs -----------------------------------------------------------------------------------


def _two_means(
    problem: _Problem,
    effect_size: float | None,
    mean_difference: float | None,
    std_dev: float | None,
) -> PowerResult:
    if std_dev is not None and std_dev <= 0:
        raise StatisticalInputError("std_dev must be positive.")
    d: float | None = None
    if problem.solve_for != "mde":
        if (effect_size is None) == (mean_difference is None):
            raise StatisticalInputError(
                "Give either effect_size (Cohen's d) or mean_difference with std_dev."
            )
        if mean_difference is not None:
            if std_dev is None:
                raise StatisticalInputError("mean_difference needs std_dev to compute Cohen's d.")
            d = mean_difference / std_dev
        else:
            d = effect_size
        d = _nonzero_magnitude(d, "Cohen's d")

    engine = TTestIndPower()
    d, power, achieved, n1, n2 = _solve_two_group(problem, d, engine.solve_power, engine.power)
    effect = {"cohens_d": d}
    if std_dev is not None:
        effect["mean_difference"] = d * std_dev
        effect["std_dev"] = std_dev

    return PowerResult(
        design="two_means",
        solve_for=problem.solve_for,
        method="Independent two-sample t-test (pooled variance), noncentral t distribution",
        alpha=problem.alpha,
        power=power,
        alternative=problem.alternative,
        effect_size=effect,
        sample_size=_two_group_sizes(n1, n2, achieved),
        assumptions=[
            "Cohen's d = mean difference / pooled standard deviation; estimate the SD from "
            "historical data or the control group.",
            "Roughly normal outcome or large enough samples; for skewed data a Welch or "
            "rank-based test needs somewhat more observations.",
            "Independent observations; with equal group sizes the pooled t-test and Welch's "
            "t-test have practically the same power.",
        ],
        warnings=_power_warnings(problem, power),
    )


def _two_proportions(
    problem: _Problem,
    baseline_rate: float | None,
    target_rate: float | None,
    absolute_lift: float | None,
    relative_lift: float | None,
) -> PowerResult:
    if baseline_rate is None or not 0 < baseline_rate < 1:
        raise StatisticalInputError("baseline_rate (control conversion rate) must be in (0, 1).")
    p1 = baseline_rate
    h: float | None = None
    p2: float | None = None
    if problem.solve_for != "mde":
        given = [v for v in (target_rate, absolute_lift, relative_lift) if v is not None]
        if len(given) != 1:
            raise StatisticalInputError(
                "Give exactly one of target_rate, absolute_lift or relative_lift."
            )
        if target_rate is not None:
            p2 = target_rate
        elif absolute_lift is not None:
            p2 = p1 + absolute_lift
        else:
            p2 = p1 * (1 + (relative_lift or 0.0))
        if not 0 < p2 < 1 or math.isclose(p1, p2):
            raise StatisticalInputError(
                f"The target rate must be in (0, 1) and differ from the baseline (got {p2:.4g})."
            )
        h = _nonzero_magnitude(cohens_h(p1, p2), "Cohen's h")

    engine = NormalIndPower()
    h, power, achieved, n1, n2 = _solve_two_group(problem, h, engine.solve_power, engine.power)
    if p2 is None:
        p2 = rate_from_cohens_h(p1, h)
    effect = {"cohens_h": h, "baseline_rate": p1}
    if p2 is not None:
        effect |= {
            "target_rate": p2,
            "absolute_lift": p2 - p1,
            "relative_lift": (p2 - p1) / p1,
        }

    warnings = _power_warnings(problem, power)
    if p2 is None:
        warnings.append(
            "No increase from this baseline reaches the detectable effect; "
            "only a decrease could be detected."
        )
    expected = min(n1 * p1, n1 * (1 - p1), n2 * (p2 or p1), n2 * (1 - (p2 or p1)))
    if expected < _MIN_EXPECTED_COUNT:
        warnings.append(
            "Fewer than 10 expected successes or failures in a group; the normal approximation "
            "is unreliable. Prefer an exact test (e.g. Fisher) and a simulation-based power."
        )

    return PowerResult(
        design="two_proportions",
        solve_for=problem.solve_for,
        method="Two-proportion z-test, normal approximation on Cohen's h (arcsine transform)",
        alpha=problem.alpha,
        power=power,
        alternative=problem.alternative,
        effect_size=effect,
        sample_size=_two_group_sizes(n1, n2, achieved),
        assumptions=[
            "Cohen's h = 2·asin(√p2) - 2·asin(√p1); the arcsine transform stabilizes the "
            "variance, so the same absolute lift needs more data near 50% than near 0% or 100%.",
            "Effects are reported as an increase over the baseline; a decrease of the same h "
            "is detected with the same power.",
            "Independent units randomized to each variant; one observation per unit.",
        ],
        warnings=warnings,
    )


def _anova(
    problem: _Problem,
    k_groups: int | None,
    effect_size: float | None,
    eta_squared: float | None,
) -> PowerResult:
    if k_groups is None or k_groups < 2:
        raise StatisticalInputError("k_groups (>= 2) is required for an ANOVA design.")
    if problem.alternative != "two-sided":
        raise StatisticalInputError("The ANOVA F-test has no one-sided version.")
    if problem.ratio != 1:
        raise StatisticalInputError("The ANOVA design assumes equal group sizes (ratio = 1).")
    f: float | None = None
    if problem.solve_for != "mde":
        if (effect_size is None) == (eta_squared is None):
            raise StatisticalInputError("Give either effect_size (Cohen's f) or eta_squared.")
        if eta_squared is not None:
            if not 0 < eta_squared < 1:
                raise StatisticalInputError("eta_squared must be in (0, 1).")
            f = math.sqrt(eta_squared / (1 - eta_squared))
        else:
            f = effect_size
        f = _nonzero_magnitude(f, "Cohen's f")

    engine = FTestAnovaPower()
    k = k_groups

    # statsmodels works with the total sample size for ANOVA.
    def solve(**kwargs: Any) -> float:
        if kwargs.get("nobs1") is not None:
            kwargs["nobs"] = kwargs.pop("nobs1") * k
        else:
            kwargs.pop("nobs1", None)
            kwargs["nobs"] = None
        kwargs.pop("ratio", None)
        kwargs.pop("alternative", None)
        value = float(engine.solve_power(k_groups=k, **kwargs))
        return value / k if kwargs["nobs"] is None else value

    def power_at(effect: float, nobs1: float, alpha: float, **_: Any) -> float:
        return float(engine.power(effect, nobs1 * k, alpha, k_groups=k))

    f, power, achieved, n1, _ = _solve_two_group(problem, f, solve, power_at)
    effect = {"cohens_f": f, "eta_squared": f**2 / (1 + f**2)}

    return PowerResult(
        design="anova",
        solve_for=problem.solve_for,
        method="One-way ANOVA F-test, noncentral F distribution",
        alpha=problem.alpha,
        power=power,
        alternative="two-sided",
        effect_size=effect,
        sample_size={
            "per_group": n1,
            "k_groups": k,
            "total": n1 * k,
            "achieved_power": achieved,
        },
        assumptions=[
            "Cohen's f = SD of the group means / within-group SD, and eta² = f² / (1 + f²).",
            "Equal group sizes, normal residuals and equal variances; the overall F-test "
            "says nothing about which pairs differ, so plan for post-hoc comparisons too.",
        ],
        warnings=_power_warnings(problem, power),
    )


# --- Shared solver -----------------------------------------------------------------------------


def _solve_two_group(
    problem: _Problem,
    effect: float | None,
    solve_power: Callable[..., Any],
    power_fn: Callable[..., Any],
) -> tuple[float, float, float, int, int]:
    """Return (effect, power, achieved power at the rounded n, n group 1, n group 2)."""
    common = {"alpha": problem.alpha, "ratio": problem.ratio, "alternative": problem.sm_alternative}
    try:
        if problem.solve_for == "sample_size":
            raw_n = float(
                solve_power(effect_size=effect, nobs1=None, power=problem.power, **common)
            )
            n1 = _ceil(raw_n)
        elif problem.solve_for == "power":
            n1 = int(problem.n_per_group or 0)
        else:
            n1 = int(problem.n_per_group or 0)
            effect = float(solve_power(effect_size=None, nobs1=n1, power=problem.power, **common))
    except (ValueError, RuntimeError, ZeroDivisionError) as exc:
        raise StatisticalInputError(f"The power equation could not be solved: {exc}") from exc

    if effect is None or not math.isfinite(effect) or effect <= 0:
        raise StatisticalInputError("The power equation could not be solved for these inputs.")
    achieved = float(
        power_fn(effect, n1, problem.alpha, ratio=problem.ratio, alternative=problem.sm_alternative)
    )
    power = achieved if problem.solve_for == "power" else float(problem.power or 0.0)
    n2 = _ceil(n1 * problem.ratio)
    return effect, power, achieved, n1, n2


def _two_group_sizes(n1: int, n2: int, achieved: float) -> dict[str, float]:
    return {"group_1": n1, "group_2": n2, "total": n1 + n2, "achieved_power": achieved}


def _power_warnings(problem: _Problem, power: float) -> list[str]:
    warnings = []
    if problem.solve_for == "power" and power < _CONVENTIONAL_POWER:
        warnings.append(
            f"Power is {power:.0%}, below the conventional 80%: a real effect of this size "
            "would often be missed, and significant estimates would tend to exaggerate it."
        )
    if problem.alternative == "one-sided":
        warnings.append(
            "One-sided test: only valid if the direction was fixed before seeing the data "
            "and an effect in the other direction would lead to the same decision."
        )
    return warnings


# --- Effect size helpers -----------------------------------------------------------------------


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h for the change from proportion p1 to proportion p2."""
    return 2 * math.asin(math.sqrt(p2)) - 2 * math.asin(math.sqrt(p1))


def rate_from_cohens_h(p1: float, h: float) -> float | None:
    """Proportion reached by increasing p1 by Cohen's h, or None if it would exceed 1."""
    angle = math.asin(math.sqrt(p1)) + h / 2
    if angle >= math.pi / 2:
        return None
    return math.sin(angle) ** 2


def _nonzero_magnitude(value: float | None, name: str) -> float:
    if value is None or not math.isfinite(value) or value == 0:
        raise StatisticalInputError(f"{name} must be a non-zero finite number.")
    return abs(value)


def _ceil(value: float) -> int:
    # Guard against floating-point noise such as 64.00000000001 -> 65.
    return math.ceil(round(value, 6))


def _require_choice(name: str, value: str, options: tuple[str, ...]) -> None:
    if value not in options:
        raise StatisticalInputError(f"{name} must be one of {list(options)} (got '{value}').")
