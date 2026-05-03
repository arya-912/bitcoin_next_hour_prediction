"""
Scoring metrics for prediction interval evaluation.

Primary: Winkler score (lower is better)
Secondary: Coverage, Mean Interval Width, Width %
"""
import numpy as np
import pandas as pd

from config.settings import ALPHA


def winkler_score(
    actual: float,
    lower: float,
    upper: float,
    alpha: float = ALPHA,
) -> float:
    """
    Compute the Winkler score for a single prediction interval.

    The Winkler score rewards narrow intervals and penalizes
    observations that fall outside the interval.

    W = (U - L)                          if L ≤ y ≤ U
    W = (U - L) + (2/α)(L - y)          if y < L
    W = (U - L) + (2/α)(y - U)          if y > U

    Parameters
    ----------
    actual : float
        The observed value.
    lower : float
        Lower bound of prediction interval.
    upper : float
        Upper bound of prediction interval.
    alpha : float
        Significance level (0.05 for 95% CI).

    Returns
    -------
    float
        Winkler score (lower is better).
    """
    width = upper - lower
    penalty_factor = 2.0 / alpha

    if actual < lower:
        return width + penalty_factor * (lower - actual)
    elif actual > upper:
        return width + penalty_factor * (actual - upper)
    else:
        return width


def winkler_score_series(
    actuals: pd.Series,
    lowers: pd.Series,
    uppers: pd.Series,
    alpha: float = ALPHA,
) -> pd.Series:
    """
    Compute Winkler scores for a series of prediction intervals.

    Parameters
    ----------
    actuals : pd.Series
        Observed values.
    lowers : pd.Series
        Lower bounds of prediction intervals.
    uppers : pd.Series
        Upper bounds of prediction intervals.
    alpha : float
        Significance level.

    Returns
    -------
    pd.Series
        Winkler scores for each observation.
    """
    widths = uppers - lowers
    penalty_factor = 2.0 / alpha

    scores = widths.copy()

    # Below lower bound
    below = actuals < lowers
    scores[below] += penalty_factor * (lowers[below] - actuals[below])

    # Above upper bound
    above = actuals > uppers
    scores[above] += penalty_factor * (actuals[above] - uppers[above])

    return scores


def coverage(
    actuals: pd.Series,
    lowers: pd.Series,
    uppers: pd.Series,
) -> float:
    """
    Compute the empirical coverage of prediction intervals.

    Coverage = fraction of actuals that fall within [lower, upper].

    Parameters
    ----------
    actuals : pd.Series
        Observed values.
    lowers : pd.Series
        Lower bounds.
    uppers : pd.Series
        Upper bounds.

    Returns
    -------
    float
        Coverage fraction (0 to 1). Target: 0.95 for 95% CI.
    """
    inside = (actuals >= lowers) & (actuals <= uppers)
    return float(inside.mean())


def mean_interval_width(
    lowers: pd.Series,
    uppers: pd.Series,
) -> float:
    """
    Compute mean interval width in absolute terms.

    Parameters
    ----------
    lowers : pd.Series
        Lower bounds.
    uppers : pd.Series
        Upper bounds.

    Returns
    -------
    float
        Mean width.
    """
    return float((uppers - lowers).mean())


def mean_interval_width_pct(
    lowers: pd.Series,
    uppers: pd.Series,
    centers: pd.Series,
) -> float:
    """
    Compute mean interval width as a percentage of center price.

    Parameters
    ----------
    lowers : pd.Series
        Lower bounds.
    uppers : pd.Series
        Upper bounds.
    centers : pd.Series
        Center prices (typically Close_{t-1}).

    Returns
    -------
    float
        Mean width percentage.
    """
    widths_pct = ((uppers - lowers) / centers) * 100
    return float(widths_pct.mean())


def compute_all_metrics(
    actuals: pd.Series,
    lowers: pd.Series,
    uppers: pd.Series,
    centers: pd.Series | None = None,
    alpha: float = ALPHA,
) -> dict:
    """
    Compute all evaluation metrics at once.

    Parameters
    ----------
    actuals : pd.Series
        Observed values.
    lowers : pd.Series
        Lower bounds.
    uppers : pd.Series
        Upper bounds.
    centers : pd.Series, optional
        Center prices for percentage width.
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Dictionary of all metrics.
    """
    winkler_scores = winkler_score_series(actuals, lowers, uppers, alpha)

    metrics = {
        "coverage": coverage(actuals, lowers, uppers),
        "target_coverage": 1 - alpha,
        "mean_winkler_score": float(winkler_scores.mean()),
        "median_winkler_score": float(winkler_scores.median()),
        "mean_interval_width": mean_interval_width(lowers, uppers),
        "n_observations": len(actuals),
        "n_misses": int(
            ((actuals < lowers) | (actuals > uppers)).sum()
        ),
        "n_below": int((actuals < lowers).sum()),
        "n_above": int((actuals > uppers).sum()),
    }

    if centers is not None:
        metrics["mean_interval_width_pct"] = mean_interval_width_pct(
            lowers, uppers, centers
        )

    return metrics


if __name__ == "__main__":
    # Quick test with known values
    print("=" * 50)
    print("Winkler Score Tests")
    print("=" * 50)

    # Test 1: Actual inside interval
    score = winkler_score(100, 90, 110, alpha=0.05)
    print(f"Inside:  actual=100, [90, 110] → W={score:.1f} (expected: 20)")

    # Test 2: Actual below interval
    score = winkler_score(80, 90, 110, alpha=0.05)
    print(f"Below:   actual=80,  [90, 110] → W={score:.1f} (expected: 420)")

    # Test 3: Actual above interval
    score = winkler_score(120, 90, 110, alpha=0.05)
    print(f"Above:   actual=120, [90, 110] → W={score:.1f} (expected: 420)")

    # Test 4: Series computation
    print(f"\n{'='*50}")
    print("Series test:")
    actuals = pd.Series([100, 80, 120, 95, 105])
    lowers = pd.Series([90, 90, 90, 90, 90])
    uppers = pd.Series([110, 110, 110, 110, 110])

    metrics = compute_all_metrics(actuals, lowers, uppers)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
