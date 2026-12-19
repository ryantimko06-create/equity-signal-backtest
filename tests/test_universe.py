import numpy as np
import pandas as pd
import pytest

from src import universe

SNAPS = pd.Series(
    [frozenset({"A", "B"}), frozenset({"A", "C"})],
    index=pd.DatetimeIndex(["2020-01-02", "2020-03-15"]),
)
MONTH_ENDS = pd.DatetimeIndex(["2019-12-31", "2020-01-31", "2020-02-29", "2020-03-31"])


def test_ticker_cleanup():
    assert universe.to_yahoo("BRK.B") == "BRK-B"
    assert universe.to_yahoo(" fb ") == "META"


def test_membership_is_point_in_time():
    m = universe.membership_mask(SNAPS, MONTH_ENDS, ["A", "B", "C"])
    assert not m.loc["2019-12-31"].any()                     # before the first snapshot
    assert m.loc["2020-02-29"].to_dict() == {"A": True, "B": True, "C": False}
    assert m.loc["2020-03-31"].to_dict() == {"A": True, "B": False, "C": True}


def test_future_index_changes_do_not_leak_into_the_past():
    """Same idea as the signal look-ahead test: adding a later index change must not
    change who was eligible before it."""
    later = pd.concat([SNAPS, pd.Series([frozenset({"Z"})], index=pd.DatetimeIndex(["2020-03-20"]))])
    cols = ["A", "B", "C", "Z"]
    before = universe.membership_mask(SNAPS, MONTH_ENDS[:3], cols)
    after = universe.membership_mask(later, MONTH_ENDS[:3], cols)
    pd.testing.assert_frame_equal(before, after)


def test_download_list_includes_members_at_the_start():
    assert universe.tickers_in_period(SNAPS, "2020-02-01") == ["A", "B", "C"]
    assert universe.tickers_in_period(SNAPS, "2020-02-01", "2020-02-28") == ["A", "B"]


def test_stock_that_stopped_trading_is_not_tradable_at_month_end():
    days = pd.bdate_range("2020-01-01", "2020-02-28")
    prices = pd.DataFrame({"LIVE": 100.0, "DEAD": 50.0}, index=days)
    prices.loc[prices.index > "2020-02-10", "DEAD"] = np.nan
    t = universe.tradable_mask(prices.ffill(limit=5))
    assert t.loc["2020-01-31"].all()
    assert t.loc["2020-02-29", "LIVE"] and not t.loc["2020-02-29", "DEAD"]


def test_coverage_counts_members_without_prices():
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    prices = pd.DataFrame({"A": 1.0, "B": 1.0}, index=days)   # no prices for C
    report, missed = universe.coverage(SNAPS, prices)
    assert report.loc["2020-02-29", "coverage"] == pytest.approx(1.0)
    assert report.loc["2020-03-31", "coverage"] == pytest.approx(0.5)
    assert missed.index.tolist() == ["C"]