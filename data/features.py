"""
Feature engineering for volatility prediction.

Computes:
- Hourly log returns
- Realized volatility (multiple windows)
- Parkinson (High-Low) volatility estimator
- EWMA volatility
- Volume features
- Volatility regime indicator
"""
import numpy as np
import pandas as pd

from config.settings import (
    REALIZED_VOL_WINDOWS,
    EWMA_SPAN,
    PARKINSON_WINDOW,
)


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Compute hourly log returns from Close prices.

    r_t = ln(P_t / P_{t-1})

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'Close' column.

    Returns
    -------
    pd.Series
        Log returns (first value is NaN).
    """
    return np.log(df["Close"] / df["Close"].shift(1))


def compute_realized_volatility(
    log_returns: pd.Series,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Compute realized volatility as rolling standard deviation of log returns.

    Parameters
    ----------
    log_returns : pd.Series
        Hourly log returns.
    windows : list[int]
        Rolling window sizes in hours.

    Returns
    -------
    pd.DataFrame
        Columns named 'rvol_{window}h' for each window.
    """
    if windows is None:
        windows = REALIZED_VOL_WINDOWS

    result = pd.DataFrame(index=log_returns.index)
    for w in windows:
        result[f"rvol_{w}h"] = log_returns.rolling(window=w).std()

    return result


def compute_parkinson_volatility(
    df: pd.DataFrame,
    window: int = PARKINSON_WINDOW,
) -> pd.Series:
    """
    Parkinson (1980) High-Low range volatility estimator.

    More efficient than close-to-close estimator because it uses
    intra-bar price range information.

    σ_P = sqrt( (1/4n·ln2) · Σ (ln(H_i/L_i))^2 )

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'High' and 'Low' columns.
    window : int
        Rolling window size.

    Returns
    -------
    pd.Series
        Parkinson volatility estimate.
    """
    log_hl = np.log(df["High"] / df["Low"])
    log_hl_sq = log_hl ** 2

    # Rolling Parkinson estimator
    factor = 1.0 / (4.0 * np.log(2))
    parkinson_var = factor * log_hl_sq.rolling(window=window).mean()

    return np.sqrt(parkinson_var).rename("parkinson_vol")


def compute_ewma_volatility(
    log_returns: pd.Series,
    span: int = EWMA_SPAN,
) -> pd.Series:
    """
    Exponentially Weighted Moving Average volatility.

    Fast, adaptive estimator that doesn't require model fitting.

    Parameters
    ----------
    log_returns : pd.Series
        Hourly log returns.
    span : int
        EWMA span (half-life ≈ span/2 hours).

    Returns
    -------
    pd.Series
        EWMA volatility estimate.
    """
    return log_returns.ewm(span=span).std().rename("ewma_vol")


def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute volume-based features.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'Volume' column.

    Returns
    -------
    pd.DataFrame
        Volume ratio and normalized volume.
    """
    result = pd.DataFrame(index=df.index)

    # Volume relative to 24h moving average
    vol_ma24 = df["Volume"].rolling(24).mean()
    result["volume_ratio_24h"] = df["Volume"] / vol_ma24

    # Log volume (normalizing transform)
    result["log_volume"] = np.log1p(df["Volume"])

    return result


def compute_return_regime(
    log_returns: pd.Series,
    lookback: int = 72,
) -> pd.Series:
    """
    Classify the current volatility regime.

    Uses rolling volatility percentile to assign:
    0 = low vol (< 33rd percentile)
    1 = medium vol (33rd-66th percentile)
    2 = high vol (> 66th percentile)

    Parameters
    ----------
    log_returns : pd.Series
        Hourly log returns.
    lookback : int
        Window for computing regime.

    Returns
    -------
    pd.Series
        Regime indicator (0, 1, or 2).
    """
    rolling_vol = log_returns.rolling(lookback).std()

    # Use expanding percentile ranks
    pct_rank = rolling_vol.rolling(window=720, min_periods=168).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False,
    )

    regime = pd.cut(
        pct_rank,
        bins=[-np.inf, 0.33, 0.66, np.inf],
        labels=[0, 1, 2],
    ).astype(float)

    return regime.rename("vol_regime")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature set from raw OHLCV data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data from fetcher.

    Returns
    -------
    pd.DataFrame
        Original OHLCV data enriched with all features.
        NaN rows at the start are dropped.
    """
    result = df.copy()

    # Log returns
    result["log_return"] = compute_log_returns(df)

    # Realized volatility (multiple windows)
    rvol = compute_realized_volatility(result["log_return"])
    result = pd.concat([result, rvol], axis=1)

    # Parkinson volatility
    result["parkinson_vol"] = compute_parkinson_volatility(df)

    # EWMA volatility
    result["ewma_vol"] = compute_ewma_volatility(result["log_return"])

    # Volume features
    vol_features = compute_volume_features(df)
    result = pd.concat([result, vol_features], axis=1)

    # Absolute return (for regime detection)
    result["abs_return"] = result["log_return"].abs()

    # Squared return (realized variance proxy)
    result["sq_return"] = result["log_return"] ** 2

    # Return regime
    result["vol_regime"] = compute_return_regime(result["log_return"])

    return result


if __name__ == "__main__":
    # Quick test with synthetic data
    from data.fetcher import load_or_fetch

    import logging
    logging.basicConfig(level=logging.INFO)

    df = load_or_fetch(hours=200)
    features = build_features(df)
    print(f"Feature columns: {list(features.columns)}")
    print(f"\nShape: {features.shape}")
    print(features.tail())
