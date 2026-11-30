import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import data, metrics, signals


@pytest.fixture(scope="module")
def prices():
    return data.synthetic_prices(n_tickers=30, start="2012-01-01", end="2020-12-31", seed=1)


def test_signals_do_not_use_future_prices(prices):
    """Changing prices AFTER a date must not change any signal ON or before that date."""
    cutoff = pd.Timestamp("2016-06-30")
    before = signals.build_signals(prices)
    tampered = prices.copy()
    tampered.loc[tampered.index > cutoff] *= 3.0
    after = signals.build_signals(tampered)
    for name in before:
        a = before[name].loc[:cutoff]
        b = after[name].loc[:cutoff]
        pd.testing.assert_frame_equal(a, b, obj=name)


def test_forward_return_is_next_month(prices):
    monthly = signals.month_end_prices(prices)
    fwd = signals.forward_returns(prices)
    t = monthly.index[20]
    expected = monthly.iloc[21] / monthly.iloc[20] - 1
    pd.testing.assert_series_equal(fwd.loc[t], expected, check_names=False)


def test_long_short_weights_are_dollar_neutral():
    row = pd.Series(np.arange(20, dtype=float), index=[f"S{i}" for i in range(20)])
    w = bt.quantile_weights(row, quantile=0.2)
    assert w.sum() == pytest.approx(0.0)
    assert w[w > 0].sum() == pytest.approx(1.0)
    assert set(w[w > 0].index) == {"S16", "S17", "S18", "S19"}


def test_costs_reduce_returns(prices):
    sigs = signals.build_signals(prices)
    fwd = signals.forward_returns(prices)
    free = bt.run_backtest("m", sigs["momentum_12_1"], fwd, cost_bps=0)
    costly = bt.run_backtest("m", sigs["momentum_12_1"], fwd, cost_bps=50)
    assert costly.returns.sum() < free.returns.sum()


def test_backtest_detects_a_planted_momentum_effect():
    """Positive control: if past winners really do keep winning, momentum must show a positive IC."""
    p = data.synthetic_prices(n_tickers=50, start="2010-01-01", end="2020-12-31", seed=3, momentum_strength=1.0)
    res = bt.run_backtest("m", signals.build_signals(p)["momentum_12_1"], signals.forward_returns(p), cost_bps=0)
    assert res.ic.mean() > 0.05
    assert res.returns.mean() > 0


def test_metrics_on_known_series():
    r = pd.Series([0.01] * 12)
    assert metrics.annual_return(r) == pytest.approx(0.12)
    assert metrics.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
