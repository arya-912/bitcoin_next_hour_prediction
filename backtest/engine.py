"""
Walk-forward backtesting engine.

Strictly prevents future data leakage:
- At each step t, only data [0, ..., t-1] is used
- GARCH is refit every REFIT_CADENCE_HOURS using the expanding/rolling window
- Predictions are made BEFORE observing the actual Close_t

Outputs a DataFrame with predictions, actuals, and scores for every hour.
"""
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.settings import (
    TRAIN_WINDOW_HOURS,
    REFIT_CADENCE_HOURS,
    MIN_TRAIN_HOURS,
    ALPHA,
    ENSEMBLE_WEIGHTS,
)
from data.features import compute_log_returns
from models.garch_model import GARCHModel
from models.ensemble import EnsembleVolatility
from models.interval_builder import build_interval, PredictionInterval

from backtest.metrics import compute_all_metrics, winkler_score

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""
    train_window: int = TRAIN_WINDOW_HOURS
    refit_cadence: int = REFIT_CADENCE_HOURS
    min_train: int = MIN_TRAIN_HOURS
    alpha: float = ALPHA
    use_expanding_window: bool = False  # False = rolling, True = expanding
    ensemble_weights: dict | None = None


class BacktestEngine:
    """
    Walk-forward backtesting engine for prediction intervals.

    Protocol
    --------
    For each hour t in the test period:
        1. Select training data: returns[t - window : t - 1] (inclusive)
        2. Fit/update volatility model if needed (every refit_cadence hours)
        3. Generate σ forecast for hour t
        4. Build prediction interval [lower_t, upper_t]
        5. Record prediction
        6. After hour t closes: compare Close_t vs interval, compute Winkler score

    No future data is ever visible during step 1–4.
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()
        self.results: pd.DataFrame | None = None

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full walk-forward backtest.

        Parameters
        ----------
        df : pd.DataFrame
            Raw OHLCV data with at least 'Close', 'High', 'Low' columns.
            Must have a datetime index sorted chronologically.

        Returns
        -------
        pd.DataFrame
            Backtest results with columns:
            - timestamp: forecast hour
            - actual_close: observed Close_t
            - predicted_lower: interval lower bound
            - predicted_upper: interval upper bound
            - predicted_center: interval center
            - sigma: forecasted σ
            - winkler_score: Winkler score for this hour
            - is_hit: whether actual was inside the interval
            - garch_sigma, ewma_sigma, realized_sigma: components
        """
        # Compute log returns
        log_returns = compute_log_returns(df)

        n = len(df)
        start_idx = self.config.min_train
        results = []

        # Initialize ensemble
        weights = self.config.ensemble_weights or ENSEMBLE_WEIGHTS.copy()
        ensemble = EnsembleVolatility(weights=weights)

        last_refit_idx = -np.inf
        n_test = n - start_idx
        fit_success = False

        logger.info(
            f"Starting backtest: {n_test} test hours, "
            f"train_window={self.config.train_window}, "
            f"refit_cadence={self.config.refit_cadence}"
        )
        t_start = time.time()

        for i in range(start_idx, n):
            # Progress logging
            step = i - start_idx
            if step % 100 == 0 and step > 0:
                elapsed = time.time() - t_start
                rate = step / elapsed
                remaining = (n_test - step) / rate if rate > 0 else 0
                logger.info(
                    f"  Step {step}/{n_test} "
                    f"({step/n_test*100:.1f}%) — "
                    f"{rate:.0f} steps/sec — "
                    f"ETA {remaining:.0f}s"
                )

            # ── Step 1: Select training data (STRICTLY past only) ──
            if self.config.use_expanding_window:
                train_start = 0
            else:
                train_start = max(0, i - self.config.train_window)

            train_returns = log_returns.iloc[train_start:i]  # Up to i-1

            if len(train_returns.dropna()) < 50:
                continue

            # ── Step 2: Refit GARCH if needed ──
            if i - last_refit_idx >= self.config.refit_cadence:
                fit_success = ensemble.fit_garch(train_returns.dropna())
                last_refit_idx = i
                if fit_success:
                    logger.debug(
                        f"GARCH refit at step {i}, "
                        f"persistence={ensemble.garch.persistence:.4f}"
                    )

            # ── Step 3: Generate volatility forecast ──
            vol_forecast = ensemble.forecast(train_returns.dropna())

            # ── Step 4: Build prediction interval ──
            current_price = float(df["Close"].iloc[i - 1])  # Last known price
            interval = build_interval(
                current_price=current_price,
                vol_forecast=vol_forecast,
                alpha=self.config.alpha,
            )

            # ── Step 5–6: Record prediction + actual ──
            actual_close = float(df["Close"].iloc[i])
            timestamp = df.index[i]
            ws = winkler_score(
                actual_close,
                interval.lower,
                interval.upper,
                alpha=self.config.alpha,
            )

            results.append({
                "timestamp": timestamp,
                "actual_close": actual_close,
                "prev_close": current_price,
                "predicted_lower": interval.lower,
                "predicted_upper": interval.upper,
                "predicted_center": interval.center,
                "sigma": vol_forecast.sigma,
                "z_score": interval.z_score,
                "winkler_score": ws,
                "is_hit": interval.lower <= actual_close <= interval.upper,
                "garch_sigma": vol_forecast.garch_sigma,
                "ewma_sigma": vol_forecast.ewma_sigma,
                "realized_sigma": vol_forecast.realized_sigma,
                "dof": vol_forecast.degrees_of_freedom,
            })

        elapsed = time.time() - t_start
        logger.info(
            f"Backtest complete: {len(results)} predictions in {elapsed:.1f}s"
        )

        self.results = pd.DataFrame(results)
        if not self.results.empty:
            self.results = self.results.set_index("timestamp")

        return self.results

    def get_metrics(self) -> dict:
        """
        Compute aggregate metrics from backtest results.

        Returns
        -------
        dict
            All evaluation metrics.
        """
        if self.results is None or self.results.empty:
            return {"error": "No backtest results available."}

        return compute_all_metrics(
            actuals=self.results["actual_close"],
            lowers=self.results["predicted_lower"],
            uppers=self.results["predicted_upper"],
            centers=self.results["prev_close"],
            alpha=self.config.alpha,
        )

    def get_rolling_metrics(
        self,
        window: int = 24,
    ) -> pd.DataFrame:
        """
        Compute rolling metrics over a sliding window.

        Parameters
        ----------
        window : int
            Rolling window size in hours.

        Returns
        -------
        pd.DataFrame
            Rolling coverage, winkler score, and width.
        """
        if self.results is None or self.results.empty:
            return pd.DataFrame()

        r = self.results
        rolling = pd.DataFrame(index=r.index)

        rolling["coverage_24h"] = r["is_hit"].rolling(window).mean()
        rolling["winkler_24h"] = r["winkler_score"].rolling(window).mean()
        rolling["width_24h"] = (
            r["predicted_upper"] - r["predicted_lower"]
        ).rolling(window).mean()

        return rolling

    def save_results(self, path: str | None = None) -> str:
        """
        Save backtest results to parquet.

        Parameters
        ----------
        path : str, optional
            Output path. Defaults to backtest/results/backtest_results.parquet.

        Returns
        -------
        str
            Path where results were saved.
        """
        from config.settings import BACKTEST_RESULTS_DIR

        if self.results is None:
            raise ValueError("No results to save. Run backtest first.")

        if path is None:
            path = str(BACKTEST_RESULTS_DIR / "backtest_results.parquet")

        self.results.to_parquet(path)
        logger.info(f"Results saved to {path}")
        return path


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    from data.fetcher import load_or_fetch

    # Fetch data and run backtest
    print("Fetching data...")
    df = load_or_fetch(hours=500)
    print(f"Got {len(df)} candles")

    print("\nRunning backtest...")
    config = BacktestConfig(
        train_window=168,  # 7 days for quick test
        refit_cadence=24,
        min_train=168,
    )
    engine = BacktestEngine(config)
    results = engine.run(df)

    print(f"\nResults: {len(results)} predictions")
    metrics = engine.get_metrics()
    print("\nMetrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
