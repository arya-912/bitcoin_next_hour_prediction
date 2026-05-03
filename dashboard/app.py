"""
Live Streamlit Dashboard for Bitcoin Next-Hour Prediction.

Features:
1. Price chart with prediction interval bands
2. Volatility panel (GARCH σ vs Realized vs EWMA)
3. Backtest scorecard (Coverage, Winkler, Width)
4. Rolling performance (24h/7d coverage and Winkler)

Run with:
    streamlit run dashboard/app.py
"""
import sys
import os
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from data.fetcher import load_or_fetch
from data.features import build_features, compute_log_returns
from models.ensemble import EnsembleVolatility
from models.interval_builder import build_interval
from backtest.engine import BacktestEngine, BacktestConfig
from backtest.metrics import compute_all_metrics
from config.settings import (
    DASHBOARD_REFRESH_SECONDS,
    DASHBOARD_LOOKBACK_HOURS,
    TRAIN_WINDOW_HOURS,
    REFIT_CADENCE_HOURS,
    ENSEMBLE_WEIGHTS,
)

logging.basicConfig(level=logging.WARNING)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="₿ BTC Prediction Dashboard",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS for premium dark theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(255, 165, 0, 0.15);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    div[data-testid="stMetric"] label {
        color: #8892b0 !important;
        font-weight: 500;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        font-size: 0.75rem !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e6f1ff !important;
        font-weight: 700;
        font-size: 1.6rem !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0f1a 0%, #111827 100%);
        border-right: 1px solid rgba(255, 165, 0, 0.1);
    }

    /* Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
    }

    /* Divider */
    hr {
        border-color: rgba(255, 165, 0, 0.15) !important;
    }

    /* Status indicators */
    .status-good { color: #00d4aa; font-weight: 600; }
    .status-warn { color: #ffa726; font-weight: 600; }
    .status-bad  { color: #ef5350; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Sidebar Controls
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    lookback_hours = st.slider(
        "📊 Lookback (hours)",
        min_value=48, max_value=720, value=DASHBOARD_LOOKBACK_HOURS, step=24,
        help="How many hours of history to display"
    )

    train_window = st.slider(
        "🎯 Train Window (hours)",
        min_value=168, max_value=1440, value=TRAIN_WINDOW_HOURS, step=24,
        help="Training window for volatility models"
    )

    refit_cadence = st.slider(
        "🔄 Refit Cadence (hours)",
        min_value=6, max_value=72, value=REFIT_CADENCE_HOURS, step=6,
        help="How often to refit GARCH model"
    )

    st.markdown("---")
    st.markdown("### 🎚️ Ensemble Weights")

    w_garch = st.slider("GARCH", 0.0, 1.0, ENSEMBLE_WEIGHTS["garch"], 0.05)
    w_ewma = st.slider("EWMA", 0.0, 1.0, ENSEMBLE_WEIGHTS["ewma"], 0.05)
    w_rvol = st.slider("Realized Vol", 0.0, 1.0, ENSEMBLE_WEIGHTS["realized"], 0.05)

    # Normalize
    w_total = w_garch + w_ewma + w_rvol
    if w_total > 0:
        weights = {
            "garch": w_garch / w_total,
            "ewma": w_ewma / w_total,
            "realized": w_rvol / w_total,
        }
    else:
        weights = ENSEMBLE_WEIGHTS.copy()

    st.markdown("---")
    run_backtest = st.button("🚀 Run Backtest", use_container_width=True)
    refresh_data = st.button("🔄 Refresh Data", use_container_width=True)


# ─────────────────────────────────────────────
# Title
# ─────────────────────────────────────────────
st.markdown("""
# ₿ Bitcoin Next-Hour Prediction
### 95% Prediction Interval Dashboard
""")


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────
@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_data(hours: int, force: bool = False):
    """Load BTCUSDT data with caching."""
    return load_or_fetch(hours=hours, force_refresh=force)


total_hours = lookback_hours + train_window + 48
force = refresh_data

with st.spinner("📡 Fetching BTCUSDT data from Binance..."):
    try:
        df = load_data(total_hours, force)
    except Exception as e:
        st.error(f"Failed to fetch data: {e}")
        st.stop()


# ─────────────────────────────────────────────
# Live Prediction
# ─────────────────────────────────────────────
log_returns = compute_log_returns(df).dropna()

ensemble = EnsembleVolatility(weights=weights)
ensemble.fit_garch(log_returns)
vol_forecast = ensemble.forecast(log_returns)

current_price = float(df["Close"].iloc[-1])
interval = build_interval(current_price, vol_forecast)

# ─────────────────────────────────────────────
# Scorecard Row
# ─────────────────────────────────────────────
st.markdown("---")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        label="Current Price",
        value=f"${current_price:,.0f}",
    )

with col2:
    st.metric(
        label="Predicted Lower",
        value=f"${interval.lower:,.0f}",
    )

with col3:
    st.metric(
        label="Predicted Upper",
        value=f"${interval.upper:,.0f}",
    )

with col4:
    st.metric(
        label="Interval Width",
        value=f"${interval.width:,.0f}",
        delta=f"{interval.width_pct:.2f}%",
    )

with col5:
    st.metric(
        label="σ Forecast",
        value=f"{vol_forecast.sigma:.5f}",
        delta=f"ν={vol_forecast.degrees_of_freedom:.1f}",
    )

st.markdown("---")


# ─────────────────────────────────────────────
# Run Backtest (if requested)
# ─────────────────────────────────────────────
if run_backtest:
    with st.spinner("⚡ Running walk-forward backtest..."):
        config = BacktestConfig(
            train_window=train_window,
            refit_cadence=refit_cadence,
            ensemble_weights=weights,
        )
        engine = BacktestEngine(config)
        bt_results = engine.run(df)
        bt_metrics = engine.get_metrics()
        bt_rolling = engine.get_rolling_metrics(window=24)

        # Store in session state
        st.session_state["bt_results"] = bt_results
        st.session_state["bt_metrics"] = bt_metrics
        st.session_state["bt_rolling"] = bt_rolling

# ─────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────
# Trim to lookback window for display
display_df = df.tail(lookback_hours)

# Panel 1: Price + Prediction Interval
st.markdown("### 📈 Price & Prediction Bands")

fig_price = go.Figure()

# Candlestick-style price
fig_price.add_trace(go.Scatter(
    x=display_df.index,
    y=display_df["Close"],
    mode="lines",
    name="BTC Close",
    line=dict(color="#f7931a", width=2),
    fill=None,
))

# If backtest results exist, show prediction bands
if "bt_results" in st.session_state and not st.session_state["bt_results"].empty:
    bt = st.session_state["bt_results"]
    bt_display = bt[bt.index >= display_df.index.min()]

    # Upper band
    fig_price.add_trace(go.Scatter(
        x=bt_display.index,
        y=bt_display["predicted_upper"],
        mode="lines",
        name="Upper Band",
        line=dict(color="rgba(0, 212, 170, 0.4)", width=1, dash="dot"),
    ))

    # Lower band (with fill between)
    fig_price.add_trace(go.Scatter(
        x=bt_display.index,
        y=bt_display["predicted_lower"],
        mode="lines",
        name="Lower Band",
        line=dict(color="rgba(0, 212, 170, 0.4)", width=1, dash="dot"),
        fill="tonexty",
        fillcolor="rgba(0, 212, 170, 0.08)",
    ))

    # Mark misses
    misses = bt_display[~bt_display["is_hit"]]
    if not misses.empty:
        fig_price.add_trace(go.Scatter(
            x=misses.index,
            y=misses["actual_close"],
            mode="markers",
            name="Misses",
            marker=dict(
                color="#ef5350",
                size=8,
                symbol="x",
                line=dict(width=2, color="#ef5350"),
            ),
        ))
else:
    # Show current prediction as horizontal lines
    fig_price.add_hline(
        y=interval.upper, line_dash="dot",
        line_color="rgba(0, 212, 170, 0.6)",
        annotation_text=f"Upper: ${interval.upper:,.0f}",
    )
    fig_price.add_hline(
        y=interval.lower, line_dash="dot",
        line_color="rgba(0, 212, 170, 0.6)",
        annotation_text=f"Lower: ${interval.lower:,.0f}",
    )

fig_price.update_layout(
    template="plotly_dark",
    height=450,
    margin=dict(l=50, r=30, t=30, b=40),
    paper_bgcolor="rgba(10, 15, 26, 0.8)",
    plot_bgcolor="rgba(10, 15, 26, 0.8)",
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Price (USD)"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    font=dict(family="Inter"),
)

st.plotly_chart(fig_price, use_container_width=True)

# Panel 2: Volatility Components
st.markdown("### 📊 Volatility Components")

features = build_features(display_df)
features_clean = features.dropna(subset=["ewma_vol"])

fig_vol = go.Figure()

fig_vol.add_trace(go.Scatter(
    x=features_clean.index,
    y=features_clean["ewma_vol"],
    name="EWMA σ",
    line=dict(color="#42a5f5", width=2),
))

if "rvol_24h" in features_clean.columns:
    fig_vol.add_trace(go.Scatter(
        x=features_clean.index,
        y=features_clean["rvol_24h"],
        name="Realized σ (24h)",
        line=dict(color="#ab47bc", width=2),
    ))

if "parkinson_vol" in features_clean.columns:
    fig_vol.add_trace(go.Scatter(
        x=features_clean.index,
        y=features_clean["parkinson_vol"],
        name="Parkinson σ",
        line=dict(color="#ffa726", width=1.5, dash="dash"),
    ))

# Add GARCH σ from backtest if available
if "bt_results" in st.session_state and not st.session_state["bt_results"].empty:
    bt = st.session_state["bt_results"]
    bt_display = bt[bt.index >= display_df.index.min()]
    garch_valid = bt_display[bt_display["garch_sigma"].notna()]
    if not garch_valid.empty:
        fig_vol.add_trace(go.Scatter(
            x=garch_valid.index,
            y=garch_valid["garch_sigma"],
            name="GARCH σ",
            line=dict(color="#00d4aa", width=2.5),
        ))

fig_vol.update_layout(
    template="plotly_dark",
    height=350,
    margin=dict(l=50, r=30, t=30, b=40),
    paper_bgcolor="rgba(10, 15, 26, 0.8)",
    plot_bgcolor="rgba(10, 15, 26, 0.8)",
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Volatility (σ)"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    font=dict(family="Inter"),
)

st.plotly_chart(fig_vol, use_container_width=True)


# Panel 3 & 4: Backtest Results (if available)
if "bt_metrics" in st.session_state:
    metrics = st.session_state["bt_metrics"]
    rolling = st.session_state.get("bt_rolling", pd.DataFrame())

    st.markdown("### 🏆 Backtest Scorecard")

    # Determine coverage quality
    cov = metrics["coverage"]
    if 0.93 <= cov <= 0.97:
        cov_status = "status-good"
        cov_emoji = "✅"
    elif 0.90 <= cov <= 0.98:
        cov_status = "status-warn"
        cov_emoji = "⚠️"
    else:
        cov_status = "status-bad"
        cov_emoji = "❌"

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Coverage", f"{metrics['coverage']:.1%}")
        st.markdown(
            f"<span class='{cov_status}'>{cov_emoji} Target: 95%</span>",
            unsafe_allow_html=True,
        )

    with col2:
        st.metric("Mean Winkler", f"${metrics['mean_winkler_score']:,.0f}")

    with col3:
        st.metric("Mean Width", f"${metrics['mean_interval_width']:,.0f}")

    with col4:
        st.metric("Misses", f"{metrics['n_misses']}")
        st.caption(f"↓{metrics['n_below']}  ↑{metrics['n_above']}")

    # Panel 4: Rolling Performance
    if not rolling.empty:
        st.markdown("### 📉 Rolling Performance (24h Window)")

        fig_rolling = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("Rolling Coverage", "Rolling Winkler Score"),
        )

        fig_rolling.add_trace(go.Scatter(
            x=rolling.index,
            y=rolling["coverage_24h"],
            name="Coverage (24h)",
            line=dict(color="#00d4aa", width=2),
        ), row=1, col=1)

        # Target line at 95%
        fig_rolling.add_hline(
            y=0.95, line_dash="dash",
            line_color="rgba(255, 165, 0, 0.5)",
            row=1, col=1,
        )

        fig_rolling.add_trace(go.Scatter(
            x=rolling.index,
            y=rolling["winkler_24h"],
            name="Winkler (24h)",
            line=dict(color="#42a5f5", width=2),
        ), row=2, col=1)

        fig_rolling.update_layout(
            template="plotly_dark",
            height=450,
            margin=dict(l=50, r=30, t=40, b=40),
            paper_bgcolor="rgba(10, 15, 26, 0.8)",
            plot_bgcolor="rgba(10, 15, 26, 0.8)",
            font=dict(family="Inter"),
            showlegend=False,
        )

        fig_rolling.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        fig_rolling.update_yaxes(gridcolor="rgba(255,255,255,0.05)")

        st.plotly_chart(fig_rolling, use_container_width=True)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #8892b0; font-size: 0.85rem;'>"
    "₿ BTC Next-Hour Prediction System · "
    f"Data: {len(df)} candles · "
    f"Last update: {df.index[-1].strftime('%Y-%m-%d %H:%M UTC')}"
    "</div>",
    unsafe_allow_html=True,
)
