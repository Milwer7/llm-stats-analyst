from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sp

from stats_analyst.stats import power_analysis
from stats_analyst.stats.power import cohens_h, rate_from_cohens_h
from stats_analyst.stats.validation import StatisticalInputError


class TestReferenceValues:
    """Sample sizes from Cohen's (1988) power tables, alpha = 0.05 two-sided, power = 0.8."""

    @pytest.mark.parametrize(("d", "expected"), [(0.2, 394), (0.5, 64), (0.8, 26)])
    def test_two_means(self, d: float, expected: int) -> None:
        result = power_analysis("two_means", effect_size=d)
        assert result.sample_size["group_1"] == expected

    def test_anova(self) -> None:
        result = power_analysis("anova", k_groups=4, effect_size=0.25)
        assert result.sample_size["per_group"] == 45
        assert result.sample_size["total"] == 180

    def test_two_proportions_matches_closed_form(self) -> None:
        h = cohens_h(0.10, 0.12)
        z = sp.norm.ppf(0.975) + sp.norm.ppf(0.8)
        expected = math.ceil(2 * (z / h) ** 2)
        result = power_analysis("two_proportions", baseline_rate=0.10, target_rate=0.12)
        assert result.sample_size["group_1"] == expected


class TestTwoProportions:
    def test_lift_specifications_are_equivalent(self) -> None:
        sizes = {
            power_analysis("two_proportions", baseline_rate=0.1, **spec).sample_size["group_1"]
            for spec in ({"target_rate": 0.12}, {"absolute_lift": 0.02}, {"relative_lift": 0.2})
        }
        assert len(sizes) == 1

    def test_power_matches_simulated_z_test(self) -> None:
        """The arcsine plan should deliver its power when the pooled z-test is actually run."""
        plan = power_analysis("two_proportions", baseline_rate=0.10, target_rate=0.12)
        n = int(plan.sample_size["group_1"])
        rng = np.random.default_rng(7)
        sims = 4000
        x_c, x_t = rng.binomial(n, 0.10, sims), rng.binomial(n, 0.12, sims)
        pooled = (x_c + x_t) / (2 * n)
        z = (x_t - x_c) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)
        rejection_rate = np.mean(2 * sp.norm.sf(np.abs(z)) < 0.05)
        assert rejection_rate == pytest.approx(0.8, abs=0.03)

    def test_mde_round_trips_to_the_requested_power(self) -> None:
        mde = power_analysis("two_proportions", "mde", baseline_rate=0.1, n_per_group=5000)
        target = mde.effect_size["target_rate"]
        check = power_analysis(
            "two_proportions", "power", baseline_rate=0.1, target_rate=target, n_per_group=5000
        )
        assert check.power == pytest.approx(0.8, abs=1e-3)

    def test_mde_unreachable_upwards_is_reported(self) -> None:
        result = power_analysis("two_proportions", "mde", baseline_rate=0.98, n_per_group=20)
        assert "target_rate" not in result.effect_size
        assert any("decrease" in warning for warning in result.warnings)

    def test_small_expected_counts_warn(self) -> None:
        result = power_analysis("two_proportions", baseline_rate=0.01, target_rate=0.2)
        assert any("expected successes" in warning for warning in result.warnings)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_rate": 0.12},  # missing baseline
            {"baseline_rate": 0.1},  # missing lift
            {"baseline_rate": 0.1, "target_rate": 0.12, "absolute_lift": 0.02},
            {"baseline_rate": 0.1, "absolute_lift": 0.95},
            {"baseline_rate": 0.1, "target_rate": 0.1},
        ],
    )
    def test_invalid_inputs(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(StatisticalInputError):
            power_analysis("two_proportions", **kwargs)  # type: ignore[arg-type]


class TestTwoMeans:
    def test_raw_difference_is_standardized(self) -> None:
        result = power_analysis("two_means", mean_difference=2.0, std_dev=4.0)
        assert result.effect_size["cohens_d"] == pytest.approx(0.5)
        assert result.sample_size["group_1"] == 64

    def test_achieved_power_at_rounded_n_meets_target(self) -> None:
        result = power_analysis("two_means", effect_size=0.3)
        assert result.sample_size["achieved_power"] >= 0.8

    def test_one_sided_needs_fewer_observations(self) -> None:
        two = power_analysis("two_means", effect_size=0.5)
        one = power_analysis("two_means", effect_size=0.5, alternative="one-sided")
        assert one.sample_size["group_1"] < two.sample_size["group_1"]
        assert any("One-sided" in warning for warning in one.warnings)

    def test_unequal_allocation_costs_more_in_total(self) -> None:
        equal = power_analysis("two_means", effect_size=0.5)
        unequal = power_analysis("two_means", effect_size=0.5, ratio=3.0)
        assert unequal.sample_size["group_2"] == pytest.approx(
            3 * unequal.sample_size["group_1"], abs=1
        )
        assert unequal.sample_size["total"] > equal.sample_size["total"]

    def test_low_power_warns(self) -> None:
        result = power_analysis("two_means", "power", effect_size=0.2, n_per_group=50)
        assert result.power < 0.3
        assert any("below the conventional" in warning for warning in result.warnings)

    def test_mde_reports_raw_scale_when_sd_is_known(self) -> None:
        result = power_analysis("two_means", "mde", n_per_group=64, std_dev=10.0)
        assert result.effect_size["cohens_d"] == pytest.approx(0.5, abs=0.01)
        assert result.effect_size["mean_difference"] == pytest.approx(5.0, abs=0.1)

    def test_negative_effect_is_treated_as_magnitude(self) -> None:
        result = power_analysis("two_means", effect_size=-0.5)
        assert result.effect_size["cohens_d"] == 0.5


class TestAnova:
    def test_eta_squared_converts_to_cohens_f(self) -> None:
        result = power_analysis("anova", k_groups=4, eta_squared=0.0588235)
        assert result.effect_size["cohens_f"] == pytest.approx(0.25, abs=1e-4)
        assert result.sample_size["per_group"] == 45

    def test_mde_round_trip(self) -> None:
        mde = power_analysis("anova", "mde", k_groups=3, n_per_group=50)
        check = power_analysis(
            "anova", "power", k_groups=3, n_per_group=50, effect_size=mde.effect_size["cohens_f"]
        )
        assert check.power == pytest.approx(0.8, abs=1e-3)

    def test_rejects_one_sided_and_unequal_groups(self) -> None:
        with pytest.raises(StatisticalInputError, match="one-sided"):
            power_analysis("anova", k_groups=3, effect_size=0.25, alternative="one-sided")
        with pytest.raises(StatisticalInputError, match="equal group sizes"):
            power_analysis("anova", k_groups=3, effect_size=0.25, ratio=2.0)


class TestArgumentRules:
    def test_power_is_not_an_input_when_solving_for_it(self) -> None:
        with pytest.raises(StatisticalInputError, match="Do not pass power"):
            power_analysis("two_means", "power", effect_size=0.5, n_per_group=50, power=0.9)

    def test_sample_size_is_required_for_mde(self) -> None:
        with pytest.raises(StatisticalInputError, match="n_per_group"):
            power_analysis("two_means", "mde")

    def test_power_must_exceed_alpha(self) -> None:
        with pytest.raises(StatisticalInputError, match="power"):
            power_analysis("two_means", effect_size=0.5, power=0.01)

    def test_unknown_design(self) -> None:
        with pytest.raises(StatisticalInputError, match="design"):
            power_analysis("survival", effect_size=0.5)  # type: ignore[arg-type]


def test_cohens_h_round_trip() -> None:
    h = cohens_h(0.3, 0.36)
    assert rate_from_cohens_h(0.3, h) == pytest.approx(0.36)
    assert rate_from_cohens_h(0.99, 1.0) is None
