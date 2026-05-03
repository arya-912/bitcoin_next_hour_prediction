"""
GARCH(1,1) with Student-t innovations for volatility forecasting.

Wraps the `arch` library with:
- Automatic fitting with convergence handling
- 1-step-ahead variance forecasting
- Degrees-of-freedom extraction for interval construction
- Graceful fallback on fit failures
"""
import logging
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult

from config.settings import (
    GARCH_P,
    GARCH_Q,
    GARCH_DIST,
    GARCH_MEAN,
    GARCH_VOL,
)

logger = logging.getLogger(__name__)


class GARCHModel:
    """
    GARCH(p,q) volatility model with Student-t distribution.

    Attributes
    ----------
    p : int
        GARCH lag order for conditional variance.
    q : int
        ARCH lag order for squared residuals.
    dist : str
        Error distribution ('t' for Student-t, 'normal' for Gaussian).
    result : ARCHModelResult or None
        Fitted model result.
    """

    def __init__(
        self,
        p: int = GARCH_P,
        q: int = GARCH_Q,
        dist: str = GARCH_DIST,
        mean: str = GARCH_MEAN,
        vol: str = GARCH_VOL,
    ):
        self.p = p
        self.q = q
        self.dist = dist
        self.mean = mean
        self.vol = vol
        self.result: ARCHModelResult | None = None
        self._last_fit_index: pd.Timestamp | None = None

    def fit(
        self,
        returns: pd.Series,
        update_freq: int = 0,
        show_warning: bool = False,
    ) -> bool:
        """
        Fit the GARCH model on historical returns.

        Parameters
        ----------
        returns : pd.Series
            Log returns series (should be scaled to percentage for
            numerical stability: returns * 100).
        update_freq : int
            Display frequency during optimization (0 = silent).
        show_warning : bool
            Whether to show convergence warnings.

        Returns
        -------
        bool
            True if fitting succeeded, False otherwise.
        """
        try:
            # Scale returns to percentage for numerical stability
            scaled_returns = returns.dropna() * 100

            if len(scaled_returns) < 50:
                logger.warning(
                    f"Too few observations ({len(scaled_returns)}) for GARCH."
                )
                return False

            model = arch_model(
                scaled_returns,
                mean=self.mean,
                vol=self.vol,
                p=self.p,
                q=self.q,
                dist=self.dist,
            )

            with warnings.catch_warnings():
                if not show_warning:
                    warnings.simplefilter("ignore")
                self.result = model.fit(
                    disp="off",
                    update_freq=update_freq,
                    show_warning=show_warning,
                )

            self._last_fit_index = returns.index[-1]

            # Log key parameters
            params = self.result.params
            logger.debug(
                f"GARCH fit: ω={params.get('omega', 'N/A'):.6f}, "
                f"α={params.get('alpha[1]', 'N/A'):.4f}, "
                f"β={params.get('beta[1]', 'N/A'):.4f}, "
                f"ν={params.get('nu', 'N/A'):.2f}"
            )

            return True

        except Exception as e:
            logger.warning(f"GARCH fitting failed: {e}")
            self.result = None
            return False

    def forecast_variance(self, horizon: int = 1) -> float | None:
        """
        Forecast conditional variance h steps ahead.

        Parameters
        ----------
        horizon : int
            Forecast horizon (default: 1 step = 1 hour).

        Returns
        -------
        float or None
            Forecasted variance (in percentage-squared scale).
            Returns None if model is not fitted.
        """
        if self.result is None:
            logger.warning("Model not fitted, cannot forecast.")
            return None

        try:
            forecast = self.result.forecast(horizon=horizon)
            # Get the last row's variance forecast
            variance = forecast.variance.iloc[-1, 0]
            return variance
        except Exception as e:
            logger.warning(f"Variance forecast failed: {e}")
            return None

    def forecast_volatility(self, horizon: int = 1) -> float | None:
        """
        Forecast conditional volatility (σ) h steps ahead.

        Returns volatility in the ORIGINAL return scale (not percentage).

        Parameters
        ----------
        horizon : int
            Forecast horizon.

        Returns
        -------
        float or None
            Forecasted σ in original return scale.
        """
        variance = self.forecast_variance(horizon=horizon)
        if variance is None:
            return None
        # Convert from percentage scale back to decimal
        return np.sqrt(variance) / 100.0

    @property
    def degrees_of_freedom(self) -> float:
        """
        Extract the estimated degrees-of-freedom (ν) from the Student-t
        distribution. Higher ν → thinner tails → closer to Gaussian.

        Returns
        -------
        float
            Degrees of freedom. Returns 30.0 (≈ Gaussian) if not fitted
            or if using a non-t distribution.
        """
        if self.result is None or self.dist != "t":
            return 30.0  # Effectively Gaussian

        try:
            return float(self.result.params.get("nu", 30.0))
        except (KeyError, AttributeError):
            return 30.0

    @property
    def persistence(self) -> float | None:
        """
        GARCH persistence: α + β.

        Values close to 1.0 indicate high volatility persistence
        (slow mean reversion). Must be < 1.0 for stationarity.

        Returns
        -------
        float or None
            Persistence value, or None if not fitted.
        """
        if self.result is None:
            return None

        try:
            alpha = self.result.params.get("alpha[1]", 0)
            beta = self.result.params.get("beta[1]", 0)
            return float(alpha + beta)
        except (KeyError, AttributeError):
            return None

    @property
    def is_fitted(self) -> bool:
        """Whether the model has been successfully fitted."""
        return self.result is not None

    def summary_dict(self) -> dict:
        """
        Return a dictionary of key model parameters.

        Returns
        -------
        dict
            Model parameter summary.
        """
        if not self.is_fitted:
            return {"fitted": False}

        params = self.result.params
        return {
            "fitted": True,
            "omega": float(params.get("omega", 0)),
            "alpha": float(params.get("alpha[1]", 0)),
            "beta": float(params.get("beta[1]", 0)),
            "nu": self.degrees_of_freedom,
            "persistence": self.persistence,
            "log_likelihood": float(self.result.loglikelihood),
            "aic": float(self.result.aic),
            "bic": float(self.result.bic),
            "n_obs": int(self.result.nobs),
        }


if __name__ == "__main__":
    # Quick test
    import logging
    logging.basicConfig(level=logging.DEBUG)

    # Generate synthetic GARCH-like returns
    np.random.seed(42)
    n = 500
    returns = pd.Series(
        np.random.standard_t(df=5, size=n) * 0.01,
        index=pd.date_range("2024-01-01", periods=n, freq="h"),
        name="log_return",
    )

    model = GARCHModel()
    success = model.fit(returns)
    print(f"\nFit success: {success}")
    print(f"Summary: {model.summary_dict()}")
    print(f"1h-ahead σ: {model.forecast_volatility():.6f}")
    print(f"Degrees of freedom: {model.degrees_of_freedom:.2f}")
    print(f"Persistence: {model.persistence:.4f}")
