"""
Interval builder: converts volatility forecasts into price prediction intervals.

Uses Student-t quantiles (not Gaussian) to properly account for fat tails
in Bitcoin returns. For BTC hourly data, typical ν ≈ 4–6, making the
97.5th percentile ~2.78–3.18 instead of the Gaussian 1.96.
"""
import logging
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t, norm

from config.settings import ALPHA, CONFIDENCE_LEVEL
from models.ensemble import VolatilityForecast

logger = logging.getLogger(__name__)


@dataclass
class PredictionInterval:
    """Container for a price prediction interval."""
    lower: float          # Lower price bound
    upper: float          # Upper price bound
    center: float         # Center price (expected)
    width: float          # Interval width in USD
    width_pct: float      # Width as percentage of center price
    sigma: float          # Volatility used
    z_score: float        # Quantile multiplier used
    confidence: float     # Confidence level


def compute_quantile_multiplier(
    degrees_of_freedom: float,
    alpha: float = ALPHA,
) -> float:
    """
    Compute the quantile multiplier for the prediction interval.

    Uses Student-t quantile when ν is finite (fat tails),
    falls back to Gaussian when ν > 30.

    Parameters
    ----------
    degrees_of_freedom : float
        ν from the fitted GARCH-t model.
    alpha : float
        Significance level (0.05 for 95% CI).

    Returns
    -------
    float
        The z/t-score for the (1 - α/2) quantile.

    Examples
    --------
    >>> compute_quantile_multiplier(4.0, 0.05)   # ≈ 2.776
    >>> compute_quantile_multiplier(6.0, 0.05)   # ≈ 2.447
    >>> compute_quantile_multiplier(30.0, 0.05)  # ≈ 2.042 (≈ Gaussian)
    """
    if degrees_of_freedom > 30:
        # Effectively Gaussian
        return norm.ppf(1 - alpha / 2)

    # Student-t quantile — fatter tails than Gaussian
    # Need to adjust for the variance of Student-t: Var = ν/(ν-2)
    # The GARCH model already estimates variance, so we use the
    # raw t-quantile scaled by sqrt(ν-2)/ν) to get a unit-variance t
    raw_quantile = student_t.ppf(1 - alpha / 2, df=degrees_of_freedom)

    # Scale adjustment: Student-t has Var = ν/(ν-2), but GARCH already
    # models the conditional variance. So we use the quantile of a
    # standardized t (variance = 1), which is: t_quantile * sqrt((ν-2)/ν)
    if degrees_of_freedom > 2:
        scale = np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)
        adjusted_quantile = raw_quantile * scale
    else:
        # ν ≤ 2: infinite variance, use raw quantile as-is
        adjusted_quantile = raw_quantile

    return adjusted_quantile


def build_interval(
    current_price: float,
    vol_forecast: VolatilityForecast,
    alpha: float = ALPHA,
) -> PredictionInterval:
    """
    Build a price prediction interval from a volatility forecast.

    Uses the log-normal price model:
        P_{t+1} = P_t · exp(μ ± z · σ)

    where μ ≈ 0 for hourly returns and z is the Student-t quantile.

    Parameters
    ----------
    current_price : float
        Current (last known) close price.
    vol_forecast : VolatilityForecast
        Volatility forecast from the ensemble.
    alpha : float
        Significance level (0.05 for 95%).

    Returns
    -------
    PredictionInterval
        The prediction interval with price bounds.
    """
    sigma = vol_forecast.sigma
    dof = vol_forecast.degrees_of_freedom

    # Get the appropriate quantile multiplier
    z = compute_quantile_multiplier(dof, alpha)

    # Log-normal interval construction
    # E[r] ≈ 0 for hourly returns (drift is negligible)
    mu = 0.0

    lower = current_price * np.exp(mu - z * sigma)
    upper = current_price * np.exp(mu + z * sigma)
    center = current_price * np.exp(mu)

    width = upper - lower
    width_pct = (width / center) * 100 if center > 0 else 0.0

    return PredictionInterval(
        lower=lower,
        upper=upper,
        center=center,
        width=width,
        width_pct=width_pct,
        sigma=sigma,
        z_score=z,
        confidence=1 - alpha,
    )


def build_interval_simple(
    current_price: float,
    sigma: float,
    degrees_of_freedom: float = 30.0,
    alpha: float = ALPHA,
) -> PredictionInterval:
    """
    Simplified interval builder for direct sigma input.

    Parameters
    ----------
    current_price : float
        Current close price.
    sigma : float
        Volatility forecast (in return scale).
    degrees_of_freedom : float
        Student-t ν parameter.
    alpha : float
        Significance level.

    Returns
    -------
    PredictionInterval
        The prediction interval.
    """
    z = compute_quantile_multiplier(degrees_of_freedom, alpha)

    lower = current_price * np.exp(-z * sigma)
    upper = current_price * np.exp(z * sigma)
    center = current_price
    width = upper - lower
    width_pct = (width / center) * 100 if center > 0 else 0.0

    return PredictionInterval(
        lower=lower,
        upper=upper,
        center=center,
        width=width,
        width_pct=width_pct,
        sigma=sigma,
        z_score=z,
        confidence=1 - alpha,
    )


if __name__ == "__main__":
    # Demonstrate how fat tails affect interval width
    print("=" * 60)
    print("Impact of Student-t Degrees of Freedom on Intervals")
    print("=" * 60)

    price = 60000.0
    sigma = 0.01  # 1% hourly vol

    for nu in [3, 4, 5, 6, 10, 30]:
        z = compute_quantile_multiplier(nu, 0.05)
        interval = build_interval_simple(price, sigma, nu)
        print(
            f"  ν={nu:3d}  |  z={z:.3f}  |  "
            f"[${interval.lower:,.0f}, ${interval.upper:,.0f}]  |  "
            f"width: ${interval.width:,.0f} ({interval.width_pct:.2f}%)"
        )

    print(f"\n  Gaussian z (for reference): {norm.ppf(0.975):.3f}")
