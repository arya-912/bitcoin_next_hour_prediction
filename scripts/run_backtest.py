#!/usr/bin/env python3
"""
CLI entry point for running backtests.

Usage:
    python -m scripts.run_backtest --days 30
    python -m scripts.run_backtest --days 60 --refit 12 --window 720
"""
import argparse
import logging
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetcher import load_or_fetch
from backtest.engine import BacktestEngine, BacktestConfig
from config.settings import TRAIN_WINDOW_HOURS, REFIT_CADENCE_HOURS, MIN_TRAIN_HOURS


def main():
    parser = argparse.ArgumentParser(
        description="Run walk-forward backtest for BTC prediction intervals"
    )
    parser.add_argument(
        "--days", type=int, default=30,
        help="Days of test data to backtest over (default: 30)"
    )
    parser.add_argument(
        "--window", type=int, default=TRAIN_WINDOW_HOURS,
        help=f"Training window in hours (default: {TRAIN_WINDOW_HOURS})"
    )
    parser.add_argument(
        "--refit", type=int, default=REFIT_CADENCE_HOURS,
        help=f"GARCH refit cadence in hours (default: {REFIT_CADENCE_HOURS})"
    )
    parser.add_argument(
        "--expanding", action="store_true",
        help="Use expanding window instead of rolling"
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Path to save results (default: backtest/results/)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("run_backtest")

    # Total hours needed: test period + training window
    total_hours = args.days * 24 + args.window + 48  # +48 buffer

    # Fetch data
    logger.info(f"Fetching {total_hours} hours of BTCUSDT data...")
    df = load_or_fetch(hours=total_hours)
    logger.info(f"Loaded {len(df)} candles")
    logger.info(
        f"Date range: {df.index.min()} → {df.index.max()}"
    )

    # Configure backtest
    config = BacktestConfig(
        train_window=args.window,
        refit_cadence=args.refit,
        min_train=MIN_TRAIN_HOURS,
        use_expanding_window=args.expanding,
    )

    # Run backtest
    logger.info("=" * 60)
    logger.info("Starting walk-forward backtest")
    logger.info(f"  Test period: ~{args.days} days")
    logger.info(f"  Train window: {args.window} hours")
    logger.info(f"  Refit cadence: {args.refit} hours")
    logger.info(f"  Window type: {'expanding' if args.expanding else 'rolling'}")
    logger.info("=" * 60)

    engine = BacktestEngine(config)
    results = engine.run(df)

    # Print results
    metrics = engine.get_metrics()

    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Predictions:          {metrics['n_observations']}")
    print(f"  Coverage:             {metrics['coverage']:.2%}  (target: 95%)")
    print(f"  Mean Winkler Score:   ${metrics['mean_winkler_score']:,.2f}")
    print(f"  Median Winkler Score: ${metrics['median_winkler_score']:,.2f}")
    print(f"  Mean Interval Width:  ${metrics['mean_interval_width']:,.2f}")
    if "mean_interval_width_pct" in metrics:
        print(f"  Mean Width (%):       {metrics['mean_interval_width_pct']:.3f}%")
    print(f"  Total Misses:         {metrics['n_misses']}")
    print(f"    Below Lower:        {metrics['n_below']}")
    print(f"    Above Upper:        {metrics['n_above']}")
    print("=" * 60)

    # Save results
    path = engine.save_results(args.save)
    print(f"\n  Results saved to: {path}")

    # Print last 5 predictions
    if not results.empty:
        print("\n  Last 5 predictions:")
        print("  " + "-" * 56)
        for _, row in results.tail(5).iterrows():
            hit = "✓" if row["is_hit"] else "✗"
            print(
                f"  {hit} Close=${row['actual_close']:,.0f}  "
                f"[${row['predicted_lower']:,.0f}, "
                f"${row['predicted_upper']:,.0f}]  "
                f"W=${row['winkler_score']:,.0f}"
            )


if __name__ == "__main__":
    main()
