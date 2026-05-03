#!/usr/bin/env python3
"""
CLI entry point for live predictions.

Fetches the latest data, fits models, and outputs the next-hour prediction interval.
Can run once or in a continuous loop.

Usage:
    python -m scripts.run_live
    python -m scripts.run_live --loop --interval 300
"""
import argparse
import logging
import sys
import os
import time
from datetime import datetime, timezone

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetcher import load_or_fetch
from data.features import compute_log_returns
from models.ensemble import EnsembleVolatility
from models.interval_builder import build_interval
from config.settings import TRAIN_WINDOW_HOURS, ENSEMBLE_WEIGHTS


def make_prediction(hours: int = TRAIN_WINDOW_HOURS + 48) -> dict:
    """
    Generate a single live prediction.

    Returns
    -------
    dict
        Prediction details.
    """
    # Fetch fresh data
    df = load_or_fetch(hours=hours, force_refresh=True)
    log_returns = compute_log_returns(df).dropna()

    # Fit ensemble
    ensemble = EnsembleVolatility(weights=ENSEMBLE_WEIGHTS.copy())
    ensemble.fit_garch(log_returns)

    # Forecast
    vol_forecast = ensemble.forecast(log_returns)
    current_price = float(df["Close"].iloc[-1])
    interval = build_interval(current_price, vol_forecast)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "last_close": current_price,
        "predicted_lower": interval.lower,
        "predicted_upper": interval.upper,
        "predicted_center": interval.center,
        "interval_width": interval.width,
        "interval_width_pct": interval.width_pct,
        "sigma": vol_forecast.sigma,
        "garch_sigma": vol_forecast.garch_sigma,
        "ewma_sigma": vol_forecast.ewma_sigma,
        "realized_sigma": vol_forecast.realized_sigma,
        "dof": vol_forecast.degrees_of_freedom,
        "z_score": interval.z_score,
    }


def print_prediction(pred: dict) -> None:
    """Pretty-print a prediction."""
    print("\n" + "=" * 60)
    print("  🔮 NEXT-HOUR BTC PREDICTION (95% Interval)")
    print("=" * 60)
    print(f"  Time:       {pred['timestamp']}")
    print(f"  Last Close: ${pred['last_close']:,.2f}")
    print(f"  ─────────────────────────────────────")
    print(f"  Upper:      ${pred['predicted_upper']:,.2f}")
    print(f"  Center:     ${pred['predicted_center']:,.2f}")
    print(f"  Lower:      ${pred['predicted_lower']:,.2f}")
    print(f"  ─────────────────────────────────────")
    print(f"  Width:      ${pred['interval_width']:,.2f} ({pred['interval_width_pct']:.3f}%)")
    print(f"  σ forecast: {pred['sigma']:.6f}")
    print(f"  z-score:    {pred['z_score']:.3f}")
    print(f"  DoF (ν):    {pred['dof']:.1f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Generate live BTC next-hour prediction intervals"
    )
    parser.add_argument(
        "--loop", action="store_true",
        help="Run in continuous loop mode"
    )
    parser.add_argument(
        "--interval", type=int, default=300,
        help="Seconds between predictions in loop mode (default: 300)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.loop:
        print("Starting live prediction loop (Ctrl+C to stop)...")
        while True:
            try:
                pred = make_prediction()
                print_prediction(pred)
                time.sleep(args.interval)
            except KeyboardInterrupt:
                print("\nStopped.")
                break
            except Exception as e:
                logging.error(f"Prediction failed: {e}")
                time.sleep(30)
    else:
        pred = make_prediction()
        print_prediction(pred)


if __name__ == "__main__":
    main()
