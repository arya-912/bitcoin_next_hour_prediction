"""
Central configuration for the Bitcoin Next-Hour Prediction system.
All hyperparameters, API endpoints, and constants live here.
"""
import os
from pathlib import Path

# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
BACKTEST_RESULTS_DIR = PROJECT_ROOT / "backtest" / "results"

# Ensure directories exist
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Binance API
# ─────────────────────────────────────────────
BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
SYMBOL = "BTCUSDT"
INTERVAL = "1h"
BINANCE_MAX_LIMIT = 1000  # Max candles per API request

# ─────────────────────────────────────────────
# Data Parameters
# ─────────────────────────────────────────────
HISTORY_DAYS = 90           # Days of history to fetch for training
HISTORY_HOURS = HISTORY_DAYS * 24  # 2160 hours

# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────
REALIZED_VOL_WINDOWS = [24, 72, 168]  # 1 day, 3 days, 1 week
EWMA_SPAN = 24              # EWMA half-life in hours
PARKINSON_WINDOW = 24       # Parkinson vol estimator window

# ─────────────────────────────────────────────
# GARCH Model
# ─────────────────────────────────────────────
GARCH_P = 1
GARCH_Q = 1
GARCH_DIST = "t"            # Student-t for fat tails
GARCH_MEAN = "Zero"         # Zero-mean model (hourly returns ~ zero drift)
GARCH_VOL = "Garch"         # Standard GARCH volatility

# ─────────────────────────────────────────────
# Backtesting
# ─────────────────────────────────────────────
TRAIN_WINDOW_HOURS = 720    # 30 days rolling training window
REFIT_CADENCE_HOURS = 24    # Refit GARCH every 24 hours
MIN_TRAIN_HOURS = 168       # Minimum 7 days of data before first forecast

# ─────────────────────────────────────────────
# Prediction Interval
# ─────────────────────────────────────────────
CONFIDENCE_LEVEL = 0.95     # 95% prediction interval
ALPHA = 1.0 - CONFIDENCE_LEVEL  # 0.05

# ─────────────────────────────────────────────
# Ensemble Weights (initial — optimized during backtest)
# ─────────────────────────────────────────────
ENSEMBLE_WEIGHTS = {
    "garch": 0.50,
    "ewma": 0.30,
    "realized": 0.20,
}

# ─────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────
DASHBOARD_REFRESH_SECONDS = 60  # Auto-refresh interval
DASHBOARD_LOOKBACK_HOURS = 168  # Show last 7 days by default
