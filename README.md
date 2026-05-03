# Bitcoin Next-Hour 95% Prediction Interval System

Predicts the 95% price range for the next 1-hour BTCUSDT candle using public Binance data.
Built for the Polaris × AlphaI Bitcoin prediction challenge.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run a 30-day backtest
python scripts/run_backtest.py --days 30

# 3. Generate a live prediction
python scripts/run_live.py

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

## Architecture

```
Data Layer          →  Model Layer           →  Interval Builder  →  Output
─────────────         ─────────────             ──────────────       ──────
Binance API           GARCH(1,1)-t              Student-t quantiles  Backtest Engine
fetcher.py            EWMA volatility           Price interval       Live Predictions
features.py           Realized volatility       [Lower, Upper]       Streamlit Dashboard
                      Ensemble combiner
```

### Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Distribution | Student-t (not Gaussian) | BTC has fat tails; z₉₇.₅ ≈ 2.78 vs 1.96 |
| Volatility model | GARCH(1,1)-t | Captures clustering; `arch` library |
| Ensemble | GARCH + EWMA + RealVol | Robust to individual model failures |
| Backtesting | Strict walk-forward | No future data leak guarantee |
| Interval model | Log-normal | P_{t+1} = P_t · exp(±z·σ) |

### Scoring: Winkler Score

Lower is better. Rewards narrow intervals, penalizes misses:

```
W = width                          if actual ∈ [lower, upper]
W = width + (2/α)(lower - actual)  if actual < lower
W = width + (2/α)(actual - upper)  if actual > upper

α = 0.05 for a 95% interval
```

## Project Structure

```
bitcoin_next_hour_prediction/
├── config/settings.py          # All hyperparameters
├── data/
│   ├── fetcher.py              # Binance API + caching
│   └── features.py             # Log returns, realized vol, EWMA, Parkinson
├── models/
│   ├── garch_model.py          # GARCH(1,1)-t wrapper
│   ├── ensemble.py             # Multi-model combiner
│   └── interval_builder.py     # σ → [lower, upper] price interval
├── backtest/
│   ├── engine.py               # Walk-forward backtesting
│   └── metrics.py              # Winkler, coverage, width
├── dashboard/app.py            # Streamlit live dashboard
├── scripts/
│   ├── run_backtest.py         # CLI backtest
│   └── run_live.py             # CLI live predictions
├── tests/test_metrics.py       # Unit tests
├── requirements.txt
└── README.md
```

## Configuration

All hyperparameters are in `config/settings.py`:

| Parameter | Default | Description |
|---|---|---|
| `TRAIN_WINDOW_HOURS` | 720 | Training window (30 days) |
| `REFIT_CADENCE_HOURS` | 24 | GARCH refit frequency |
| `CONFIDENCE_LEVEL` | 0.95 | Prediction interval confidence |
| `GARCH_DIST` | `"t"` | Student-t distribution |
| `ENSEMBLE_WEIGHTS` | 0.5/0.3/0.2 | GARCH/EWMA/RVol weights |

## CLI Usage

```bash
# Full backtest with custom settings
python scripts/run_backtest.py --days 60 --window 720 --refit 12 --verbose

# Live prediction (single shot)
python scripts/run_live.py

# Live prediction (continuous loop, every 5 minutes)
python scripts/run_live.py --loop --interval 300
```

## Dashboard

```bash
streamlit run dashboard/app.py
```

Features:
- **Price chart** with prediction interval bands
- **Volatility panel** (GARCH σ vs EWMA vs Realized)
- **Backtest scorecard** (Coverage, Winkler, Width)
- **Rolling performance** (24h window coverage & Winkler)
- **Interactive controls** for all hyperparameters

## License

MIT
