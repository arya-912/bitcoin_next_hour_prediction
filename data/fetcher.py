"""
Binance API client for fetching historical BTCUSDT hourly klines.

Handles:
- Pagination for large requests (>1000 candles)
- Local parquet caching with incremental updates
- Rate limiting awareness
"""
import time
import logging
from datetime import datetime, timezone
from pathlib import Path

import requests
import pandas as pd
import numpy as np

from config.settings import (
    BINANCE_KLINES_URL,
    SYMBOL,
    INTERVAL,
    BINANCE_MAX_LIMIT,
    DATA_CACHE_DIR,
    HISTORY_HOURS,
)

logger = logging.getLogger(__name__)


def fetch_klines_raw(
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    start_time: int | None = None,
    end_time: int | None = None,
    limit: int = BINANCE_MAX_LIMIT,
) -> list[list]:
    """
    Fetch raw kline data from Binance API.

    Parameters
    ----------
    symbol : str
        Trading pair (e.g., 'BTCUSDT').
    interval : str
        Candle interval (e.g., '1h').
    start_time : int, optional
        Start time in milliseconds since epoch.
    end_time : int, optional
        End time in milliseconds since epoch.
    limit : int
        Max candles per request (Binance caps at 1000).

    Returns
    -------
    list[list]
        Raw kline data from Binance.
    """
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": min(limit, BINANCE_MAX_LIMIT),
    }
    if start_time is not None:
        params["startTime"] = start_time
    if end_time is not None:
        params["endTime"] = end_time

    response = requests.get(BINANCE_KLINES_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_historical_klines(
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    hours: int = HISTORY_HOURS,
    end_time: int | None = None,
) -> pd.DataFrame:
    """
    Fetch historical hourly klines with automatic pagination.

    Handles Binance's 1000-candle limit by making multiple requests
    and stitching the results together.

    Parameters
    ----------
    symbol : str
        Trading pair.
    interval : str
        Candle interval.
    hours : int
        Total hours of history to fetch.
    end_time : int, optional
        End time in ms. Defaults to now.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Open_time, Open, High, Low, Close, Volume,
        Close_time, and derived datetime index.
    """
    all_klines = []
    remaining = hours

    # Work backward from end_time
    current_end = end_time

    while remaining > 0:
        batch_size = min(remaining, BINANCE_MAX_LIMIT)
        logger.info(
            f"Fetching {batch_size} candles, {remaining} remaining..."
        )

        batch = fetch_klines_raw(
            symbol=symbol,
            interval=interval,
            end_time=current_end,
            limit=batch_size,
        )

        if not batch:
            logger.warning("Empty response from Binance API, stopping.")
            break

        all_klines = batch + all_klines  # Prepend (older data first)

        # Move end_time to just before the earliest candle in this batch
        current_end = batch[0][0] - 1  # 1ms before first open_time
        remaining -= len(batch)

        # Rate limiting: be polite to the API
        if remaining > 0:
            time.sleep(0.2)

    if not all_klines:
        raise ValueError("No data received from Binance API.")

    return _parse_klines(all_klines)


def _parse_klines(raw_klines: list[list]) -> pd.DataFrame:
    """
    Parse raw Binance kline data into a clean DataFrame.

    Returns
    -------
    pd.DataFrame
        Indexed by Close_time (datetime, UTC).
        Numeric columns: Open, High, Low, Close, Volume.
    """
    columns = [
        "Open_time", "Open", "High", "Low", "Close", "Volume",
        "Close_time", "Quote_asset_volume", "Number_of_trades",
        "Taker_buy_base_vol", "Taker_buy_quote_vol", "Ignore",
    ]

    df = pd.DataFrame(raw_klines, columns=columns)

    # Convert timestamps to datetime
    df["Open_time"] = pd.to_datetime(df["Open_time"], unit="ms", utc=True)
    df["Close_time"] = pd.to_datetime(df["Close_time"], unit="ms", utc=True)

    # Convert price/volume columns to numeric
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep only useful columns
    df = df[["Open_time", "Open", "High", "Low", "Close", "Volume", "Close_time"]]

    # Set Close_time as index (each row represents a completed candle)
    df = df.set_index("Close_time")
    df = df.sort_index()

    # Drop duplicates (can happen at pagination boundaries)
    df = df[~df.index.duplicated(keep="last")]

    return df


def load_or_fetch(
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    hours: int = HISTORY_HOURS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load cached data or fetch fresh data from Binance.

    Uses parquet caching for fast reloads. Incrementally updates
    the cache if it exists but is stale.

    Parameters
    ----------
    symbol : str
        Trading pair.
    interval : str
        Candle interval.
    hours : int
        Hours of history needed.
    force_refresh : bool
        If True, ignore cache and fetch fresh data.

    Returns
    -------
    pd.DataFrame
        Historical kline data.
    """
    cache_file = DATA_CACHE_DIR / f"{symbol}_{interval}_klines.parquet"

    if cache_file.exists() and not force_refresh:
        logger.info(f"Loading cached data from {cache_file}")
        df = pd.read_parquet(cache_file)

        # Check how stale the cache is
        latest = df.index.max()
        now = pd.Timestamp.now(tz="UTC")
        hours_stale = (now - latest).total_seconds() / 3600

        if hours_stale < 2:
            logger.info(f"Cache is fresh ({hours_stale:.1f}h old).")
            return df.tail(hours)

        # Fetch only the missing hours
        logger.info(f"Cache is {hours_stale:.1f}h stale, updating...")
        start_ms = int(latest.timestamp() * 1000) + 1
        new_data = fetch_historical_klines(
            symbol=symbol,
            interval=interval,
            hours=int(hours_stale) + 10,  # Small buffer
        )

        if not new_data.empty:
            df = pd.concat([df, new_data])
            df = df[~df.index.duplicated(keep="last")]
            df = df.sort_index()
            df.to_parquet(cache_file)
            logger.info(f"Cache updated: {len(df)} total candles.")

        return df.tail(hours)

    # No cache — full fetch
    logger.info(f"Fetching {hours} hours of {symbol} data from Binance...")
    df = fetch_historical_klines(
        symbol=symbol,
        interval=interval,
        hours=hours,
    )

    # Save to cache
    df.to_parquet(cache_file)
    logger.info(f"Cached {len(df)} candles to {cache_file}")

    return df


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)
    df = load_or_fetch(hours=48)
    print(f"Fetched {len(df)} candles")
    print(df.head())
    print(df.tail())
    print(f"\nColumns: {list(df.columns)}")
    print(f"Index: {df.index.name} ({df.index.dtype})")
