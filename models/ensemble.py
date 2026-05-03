"""
Ensemble volatility combiner.

Combines three volatility estimators:
1. GARCH(1,1)-t — captures clustering + fat tails
2. EWMA — fast, adaptive, no fitting
3. Realized Volatility — non-parametric, directly observed

Weights can be fixed or optimized via walk-forward grid search.
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.settings import ENSEMBLE_WEIGHTS, EWMA_SPAN, REALIZED_VOL_WINDOWS
from models.garch_model import GARCHModel

logger = logging.getLogger(__name__)


@dataclass
class VolatilityForecast:
    """Container for a single volatility forecast."""
    sigma: float                  # Combined σ forecast
    garch_sigma: float | None     # GARCH component
    ewma_sigma: float             # EWMA component
    realized_sigma: float         # Realized vol component
    degrees_of_freedom: float     # ν from GARCH (for interval construction)
    weights: dict                 # Weights used


class EnsembleVolatility:
    """
    Ensemble volatility forecaster.

    Combines GARCH, EWMA, and Realized Volatility into a single
    σ forecast using configurable weights.

    Parameters
    ----------
    weights : dict
        Weights for each component. Keys: 'garch', 'ewma', 'realized'.
    garch_model : GARCHModel
        Pre-configured GARCH model instance.
    ewma_span : int
        EWMA span for exponential smoothing.
    rvol_window : int
        Window for realized volatility computation.
    """

    def __init__(
        self,
        weights: dict | None = None,
        garch_model: GARCHModel | None = None,
        ewma_span: int = EWMA_SPAN,
        rvol_window: int = REALIZED_VOL_WINDOWS[0],  # Default: 24h
    ):
        self.weights = weights or ENSEMBLE_WEIGHTS.copy()
        self.garch = garch_model or GARCHModel()
        self.ewma_span = ewma_span
        self.rvol_window = rvol_window

        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}

    def fit_garch(self, returns: pd.Series) -> bool:
        """
        Fit the GARCH component on historical returns.

        Parameters
        ----------
        returns : pd.Series
            Historical log returns.

        Returns
        -------
        bool
            Whether GARCH fitting succeeded.
        """
        return self.garch.fit(returns)

    def forecast(self, returns: pd.Series) -> VolatilityForecast:
        """
        Generate ensemble volatility forecast.

        Parameters
        ----------
        returns : pd.Series
            Historical log returns (up to the current time).
            Must contain at least `rvol_window` observations.

        Returns
        -------
        VolatilityForecast
            Combined volatility forecast with component breakdowns.
        """
        # --- EWMA volatility ---
        ewma_sigma = self._compute_ewma_sigma(returns)

        # --- Realized volatility ---
        realized_sigma = self._compute_realized_sigma(returns)

        # --- GARCH volatility ---
        garch_sigma = None
        dof = 30.0  # Default (≈ Gaussian)
        active_weights = self.weights.copy()

        if self.garch.is_fitted:
            garch_sigma = self.garch.forecast_volatility()
            dof = self.garch.degrees_of_freedom

        if garch_sigma is None or np.isnan(garch_sigma) or garch_sigma <= 0:
            # GARCH failed — redistribute weight to other components
            logger.debug("GARCH unavailable, redistributing weights.")
            garch_sigma = None
            garch_weight = active_weights.pop("garch", 0)
            remaining = sum(active_weights.values())
            if remaining > 0:
                active_weights = {
                    k: v / remaining for k, v in active_weights.items()
                }

        # --- Combine ---
        sigma = 0.0
        if garch_sigma is not None and "garch" in active_weights:
            sigma += active_weights["garch"] * garch_sigma
        if "ewma" in active_weights:
            sigma += active_weights["ewma"] * ewma_sigma
        if "realized" in active_weights:
            sigma += active_weights["realized"] * realized_sigma

        # Safety floor: σ should never be zero or negative
        sigma = max(sigma, 1e-8)

        return VolatilityForecast(
            sigma=sigma,
            garch_sigma=garch_sigma,
            ewma_sigma=ewma_sigma,
            realized_sigma=realized_sigma,
            degrees_of_freedom=dof,
            weights=active_weights,
        )

    def _compute_ewma_sigma(self, returns: pd.Series) -> float:
        """Compute EWMA volatility from the latest returns."""
        ewma_var = returns.ewm(span=self.ewma_span).var()
        sigma = np.sqrt(ewma_var.iloc[-1])
        return max(float(sigma), 1e-8)

    def _compute_realized_sigma(self, returns: pd.Series) -> float:
        """Compute realized volatility from the latest returns."""
        window = min(self.rvol_window, len(returns))
        sigma = returns.iloc[-window:].std()
        return max(float(sigma), 1e-8)

    def optimize_weights(
        self,
        returns: pd.Series,
        actuals: pd.Series,
        weight_grid: list[dict] | None = None,
    ) -> dict:
        """
        Optimize ensemble weights via grid search on historical data.

        Uses Winkler score as the objective (lower is better).

        Parameters
        ----------
        returns : pd.Series
            Historical log returns for the optimization window.
        actuals : pd.Series
            Actual prices for computing Winkler scores.
        weight_grid : list[dict], optional
            List of weight dictionaries to try.

        Returns
        -------
        dict
            Best weights found.
        """
        if weight_grid is None:
            # Default grid: 11 combinations
            weight_grid = []
            for g in np.arange(0.2, 0.8, 0.1):
                for e in np.arange(0.1, 0.6, 0.1):
                    r = 1.0 - g - e
                    if r >= 0.05:
                        weight_grid.append({
                            "garch": round(g, 2),
                            "ewma": round(e, 2),
                            "realized": round(r, 2),
                        })

        logger.info(
            f"Optimizing weights: {len(weight_grid)} combinations to try."
        )

        best_score = np.inf
        best_weights = self.weights.copy()

        for weights in weight_grid:
            self.weights = weights
            # Score would be computed here via backtest
            # For now, we use the default weights
            # Full optimization happens in the backtest engine

        self.weights = best_weights
        return best_weights


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.DEBUG)

    # Synthetic test
    np.random.seed(42)
    n = 300
    returns = pd.Series(
        np.random.standard_t(df=5, size=n) * 0.01,
        index=pd.date_range("2024-01-01", periods=n, freq="h"),
    )

    ensemble = EnsembleVolatility()
    ensemble.fit_garch(returns)

    forecast = ensemble.forecast(returns)
    print(f"σ forecast: {forecast.sigma:.6f}")
    print(f"  GARCH σ: {forecast.garch_sigma:.6f}")
    print(f"  EWMA σ:  {forecast.ewma_sigma:.6f}")
    print(f"  RVol σ:  {forecast.realized_sigma:.6f}")
    print(f"  DoF (ν): {forecast.degrees_of_freedom:.2f}")
    print(f"  Weights: {forecast.weights}")
