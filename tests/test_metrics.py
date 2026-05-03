"""
Unit tests for scoring metrics.

Tests Winkler score formula against hand-calculated examples.
"""
import sys
import os
import pytest
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest.metrics import (
    winkler_score,
    winkler_score_series,
    coverage,
    mean_interval_width,
    mean_interval_width_pct,
    compute_all_metrics,
)


class TestWinklerScore:
    """Tests for the Winkler score function."""

    def test_inside_interval(self):
        """When actual is inside, score equals interval width."""
        score = winkler_score(100, 90, 110, alpha=0.05)
        assert score == 20.0

    def test_below_interval(self):
        """When actual is below, penalty = 2/α * (lower - actual)."""
        score = winkler_score(80, 90, 110, alpha=0.05)
        # Width = 20, penalty = (2/0.05) * (90 - 80) = 40 * 10 = 400
        expected = 20 + 400
        assert score == expected

    def test_above_interval(self):
        """When actual is above, penalty = 2/α * (actual - upper)."""
        score = winkler_score(120, 90, 110, alpha=0.05)
        # Width = 20, penalty = (2/0.05) * (120 - 110) = 40 * 10 = 400
        expected = 20 + 400
        assert score == expected

    def test_at_lower_boundary(self):
        """Actual exactly at lower bound is inside."""
        score = winkler_score(90, 90, 110, alpha=0.05)
        assert score == 20.0

    def test_at_upper_boundary(self):
        """Actual exactly at upper bound is inside."""
        score = winkler_score(110, 90, 110, alpha=0.05)
        assert score == 20.0

    def test_zero_width(self):
        """Point interval should have zero width but high penalty if missed."""
        score = winkler_score(101, 100, 100, alpha=0.05)
        # Width = 0, penalty = (2/0.05) * (101 - 100) = 40
        assert score == 40.0

    def test_narrow_interval_exact_hit(self):
        """Narrow interval with exact center hit."""
        score = winkler_score(100, 99.5, 100.5, alpha=0.05)
        assert score == 1.0

    def test_different_alpha(self):
        """Test with α = 0.10 (90% CI)."""
        score = winkler_score(80, 90, 110, alpha=0.10)
        # Width = 20, penalty = (2/0.10) * (90 - 80) = 20 * 10 = 200
        expected = 20 + 200
        assert score == expected

    def test_symmetric_penalty(self):
        """Equal distance below and above should give same penalty."""
        below = winkler_score(85, 90, 110, alpha=0.05)
        above = winkler_score(115, 90, 110, alpha=0.05)
        assert below == above


class TestWinklerScoreSeries:
    """Tests for vectorized Winkler score computation."""

    def test_basic_series(self):
        """Test series computation matches individual scores."""
        actuals = pd.Series([100, 80, 120])
        lowers = pd.Series([90, 90, 90])
        uppers = pd.Series([110, 110, 110])

        series_scores = winkler_score_series(actuals, lowers, uppers)

        for i in range(3):
            individual = winkler_score(actuals.iloc[i], lowers.iloc[i], uppers.iloc[i])
            assert series_scores.iloc[i] == pytest.approx(individual)

    def test_all_inside(self):
        """When all actuals are inside, scores equal widths."""
        actuals = pd.Series([95, 100, 105])
        lowers = pd.Series([90, 90, 90])
        uppers = pd.Series([110, 110, 110])

        scores = winkler_score_series(actuals, lowers, uppers)
        expected_width = 20.0
        assert all(scores == expected_width)


class TestCoverage:
    """Tests for coverage computation."""

    def test_perfect_coverage(self):
        """All actuals inside → coverage = 1.0."""
        actuals = pd.Series([95, 100, 105])
        lowers = pd.Series([90, 90, 90])
        uppers = pd.Series([110, 110, 110])
        assert coverage(actuals, lowers, uppers) == 1.0

    def test_zero_coverage(self):
        """All actuals outside → coverage = 0.0."""
        actuals = pd.Series([80, 120, 130])
        lowers = pd.Series([90, 90, 90])
        uppers = pd.Series([110, 110, 110])
        assert coverage(actuals, lowers, uppers) == 0.0

    def test_partial_coverage(self):
        """Some inside, some outside."""
        actuals = pd.Series([100, 80, 95, 120, 105])
        lowers = pd.Series([90, 90, 90, 90, 90])
        uppers = pd.Series([110, 110, 110, 110, 110])
        assert coverage(actuals, lowers, uppers) == pytest.approx(3 / 5)

    def test_boundary_values(self):
        """Values at boundaries should count as inside."""
        actuals = pd.Series([90, 110])
        lowers = pd.Series([90, 90])
        uppers = pd.Series([110, 110])
        assert coverage(actuals, lowers, uppers) == 1.0


class TestIntervalWidth:
    """Tests for interval width metrics."""

    def test_mean_width(self):
        """Basic mean width computation."""
        lowers = pd.Series([90, 85, 88])
        uppers = pd.Series([110, 115, 112])
        # Widths: 20, 30, 24 → mean = 24.67
        result = mean_interval_width(lowers, uppers)
        assert result == pytest.approx(74 / 3)

    def test_mean_width_pct(self):
        """Width as percentage of center price."""
        lowers = pd.Series([90.0])
        uppers = pd.Series([110.0])
        centers = pd.Series([100.0])
        result = mean_interval_width_pct(lowers, uppers, centers)
        assert result == pytest.approx(20.0)  # 20/100 * 100 = 20%


class TestComputeAllMetrics:
    """Tests for the aggregate metrics function."""

    def test_complete_output(self):
        """Verify all expected keys are present."""
        actuals = pd.Series([100, 95, 105])
        lowers = pd.Series([90, 90, 90])
        uppers = pd.Series([110, 110, 110])
        centers = pd.Series([100, 100, 100])

        metrics = compute_all_metrics(actuals, lowers, uppers, centers)

        expected_keys = {
            "coverage", "target_coverage", "mean_winkler_score",
            "median_winkler_score", "mean_interval_width",
            "n_observations", "n_misses", "n_below", "n_above",
            "mean_interval_width_pct",
        }
        assert expected_keys.issubset(set(metrics.keys()))

    def test_miss_counts(self):
        """Verify miss counting by direction."""
        actuals = pd.Series([80, 85, 100, 115, 120])
        lowers = pd.Series([90, 90, 90, 90, 90])
        uppers = pd.Series([110, 110, 110, 110, 110])

        metrics = compute_all_metrics(actuals, lowers, uppers)
        assert metrics["n_misses"] == 4
        assert metrics["n_below"] == 2
        assert metrics["n_above"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
