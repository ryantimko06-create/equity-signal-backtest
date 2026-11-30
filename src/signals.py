"""Point-in-time signals computed at each month end.

Rule: a signal dated month t may only use prices up to and including the close on month t.
Each function's comment says exactly which prices it touches.
"""
from __future__ import annotations

import pandas as pd


def month_end_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Last available close in each calendar month, labeled by that trading date's month end."""
    return prices.resample("ME").last()


def momentum_12_1(monthly: pd.DataFrame) -> pd.DataFrame:
    """Return from month t-12 to month t-1. Skips the latest month (short-term reversal)."""
    return monthly.shift(1) / monthly.shift(12) - 1


def reversal_1m(monthly: pd.DataFrame) -> pd.DataFrame:
    """Negative of the month t-1 -> t return. High score = last month's losers."""
    return -(monthly / monthly.shift(1) - 1)


def low_volatility(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Negative of trailing ~3-month daily volatility, sampled at month end."""
    daily_ret = prices.pct_change(fill_method=None)
    vol = daily_ret.rolling(window, min_periods=int(window * 0.8)).std()
    return -vol.resample("ME").last()


def build_signals(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    monthly = month_end_prices(prices)
    return {
        "momentum_12_1": momentum_12_1(monthly),
        "reversal_1m": reversal_1m(monthly),
        "low_volatility": low_volatility(prices),
    }


def forward_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return earned from month end t to month end t+1, stored on row t.

    This is the ONLY place future data appears, and it is used only to score
    a portfolio formed at t, never to build a signal.
    """
    monthly = month_end_prices(prices)
    return (monthly.shift(-1) / monthly - 1)
