"""Price data: download from Yahoo Finance, cache to disk, or generate synthetic prices for testing.

All prices are split- and dividend-adjusted closes, one column per ticker, indexed by trading date.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_universe(path: str | Path) -> list[str]:
    """Read one ticker per line, ignoring blanks and lines starting with #."""
    lines = Path(path).read_text().splitlines()
    return [t.strip().upper() for t in lines if t.strip() and not t.startswith("#")]


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted daily closes with yfinance. Needs internet access."""
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads = False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices


def clean_prices(prices: pd.DataFrame, max_missing_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop tickers missing too much history and forward-fill short gaps (max 5 days).

    Returns the cleaned prices and a small data-quality report, so problems are documented
    rather than silently hidden.
    """
    missing = prices.isna().mean()
    dropped = missing[missing > max_missing_frac].index.tolist()
    kept = prices.drop(columns=dropped).ffill(limit=5)
    report = pd.DataFrame({
        "missing_frac": missing.round(4),
        "dropped": missing.index.isin(dropped),
    }).sort_values("missing_frac", ascending=False)
    return kept, report


def get_prices(tickers: list[str], start: str, end: str | None = None,
               cache: str | Path = DATA_DIR / "prices.parquet", refresh: bool = False) -> pd.DataFrame:
    """Load cached prices if present, otherwise download and cache them."""
    cache = Path(cache)
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    prices = download_prices(tickers, start, end)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache)
    return prices


def synthetic_prices(n_tickers: int = 50, start: str = "2010-01-01", end: str = "2025-12-31",
                     seed: int = 0, momentum_strength: float = 0.0) -> pd.DataFrame:
    """Random-walk prices for offline testing.

    momentum_strength > 0 makes each stock's drift persist over time, which plants a weak
    momentum effect the backtest should be able to find.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # Each stock has a slowly changing "trend" (half-life ~1.5 years); strong momentum_strength
    # makes past winners keep winning, so the momentum signal should detect it.
    drift = np.zeros((n, n_tickers))
    level = rng.normal(0, 0.001, n_tickers)
    for i in range(n):
        level = (1 - 0.002) * level + np.sqrt(1 - 0.998**2) * rng.normal(0, 0.001, n_tickers)
        drift[i] = level * momentum_strength
    shocks = rng.normal(0, 0.018, (n, n_tickers))
    log_ret = 0.0003 + drift + shocks
    prices = 100 * np.exp(np.cumsum(log_ret, axis=0))
    cols = [f"T{i:03d}" for i in range(n_tickers)]
    return pd.DataFrame(prices, index=dates, columns=cols)
