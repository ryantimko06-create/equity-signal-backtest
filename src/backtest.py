"""monthly-rebalanced long-short backtest with transaction costs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass #defines everything below in the class
class BacktestResult:
    name: str
    returns: pd.Series        # net monthly returns, dated at the end of month
    gross_returns: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame     # weights chosen at each formation date
    ic: pd.Series             # rank correlation of signal vs next-month return


def quantile_weights(signal_row: pd.Series, quantile: float = 0.2, long_short: bool = True) -> pd.Series:
    """Equal-weight the top quantile (+) and, if long_short, the bottom quantile (-)."""
    s = signal_row.dropna()
    w = pd.Series(0.0, index=signal_row.index)


    if len(s) < 10:
        return w
    
    n = max(1, int(len(s) * quantile))
    ranked = s.sort_values()
    longs, shorts = ranked.index[-n:], ranked.index[:
                                                    n]
    w[longs] = 1.0 / n

    if long_short:
        w[shorts] = -1.0 / n
    return w


def run_backtest(name: str, signal: pd.DataFrame, fwd_ret: pd.DataFrame, cost_bps: float = 10.0,
                 quantile: float = 0.2, long_short: bool = True) -> BacktestResult:
    """Form portfolios at each month end t using signal[t]; earn fwd_ret[t] (t -> t+1)."""
    dates = signal.index.intersection(fwd_ret.index)
    weights = pd.DataFrame(
        [quantile_weights(signal.loc[d], quantile, long_short) for d in dates],
        index=dates, columns=signal.columns,
    )
    # dropping formation dates with no valid portfolio or no realized next-month return (the last month).
    valid = (weights.abs().sum(axis=1) > 0) & fwd_ret.loc[dates].notna().any(axis=1)
    weights = weights[valid]

    gross = (weights * fwd_ret.loc[weights.index].fillna(0.0)).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    net = gross - turnover * cost_bps / 10_000

    ic = pd.Series(
        [signal.loc[d].corr(fwd_ret.loc[d], method="spearman") for d in weights.index],
        index=weights.index,
    )

    # Shift labels so each return is dated at the end of the month it was earned in.
    hold_end = weights.index + pd.offsets.MonthEnd(1)
    return BacktestResult(
        name=name,
        returns=pd.Series(net.values, index=hold_end, name=name),
        gross_returns=pd.Series(gross.values, index=hold_end, name=name),
        turnover=pd.Series(turnover.values, index=hold_end),
        weights=weights,
        ic=pd.Series(ic.values, index=hold_end),
    )


def equal_weight_baseline(fwd_ret: pd.DataFrame) -> pd.Series:
    """buy-and-hold-style baseline: equal weight across all stocks, rebalanced monthly."""
    r = fwd_ret.mean(axis=1, skipna=True).dropna()
    return pd.Series(r.values, index=r.index + pd.offsets.MonthEnd(1), name="equal_weight")


def benchmark_returns(prices: pd.Series) -> pd.Series:
    """monthly returns of a single benchmark series dated at month end"""
    monthly = prices.resample("ME").last()
    return monthly.pct_change(fill_method=None).dropna().rename(prices.name or "benchmark")


def split(series: pd.Series, holdout_start: str) -> tuple[pd.Series, pd.Series]:
    cut = pd.Timestamp(holdout_start)
    return series[series.index < cut], series[series.index >= cut]
