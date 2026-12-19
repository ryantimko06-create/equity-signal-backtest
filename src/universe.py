"""Point-in-time universe: find what stocks existed when and where. 

Why this exists: universe.txt lists companies that are in the index TODAY. Backtesting on
that list means every stock you could ever pick is one we already know survived and grew
large -- this is survivorship bias.
Membership data: a free, community-maintained file (github.com/fja05680/sp500), built from
Andreas Clenow's 1996-2019 list plus documented index changes since. It has one row per date
the index changed: date, "AAPL,ABT,...". Each row is the full member list from that date on.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SP500_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
             "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")

# Same company, new ticker. The membership file uses the ticker in effect on each date, but
# Yahoo files a company's whole history under its CURRENT ticker. Without this map, Meta
# would have "no prices" for 2013-2022, when it traded as FB. E
# aEch pair was checked to hand  over on consecutive membership dates. 
# extend it with the "most-missed" list run.py prints.

###membership file to find ticket on effect at each date
TICKER_ALIASES = {
    "FB": "META",    # 2022
    "ANTM": "ELV",   # 2022
    "BLL": "BALL",   # 2022
    "WLTW": "WTW",   # 2022
    "COG": "CTRA",   # 2021
    "PKI": "RVTY",   # 2023
    "RE": "EG",      # 2023
    "ABC": "COR",    # 2023
    "FLT": "CPAY",   # 2024
    "FI": "FISV",    # Fiserv traded as FI 2023-2025, then went back to FISV
    "TMK": "GL",
}

#fix spelling
def to_yahoo(ticker: str) -> str:
    """Membership-file ticker -> the ticker Yahoo files its price history under."""
    t = ticker.strip().upper()
    t = TICKER_ALIASES.get(t, t)
    return t.replace(".", "-")  # BRK.B -> BRK-B, Yahoo's spelling for share classes


#downloads membership file and caches it in data/. each row becomes a frozenset. 
def load_membership(cache: str | Path = DATA_DIR / "sp500_membership.csv", refresh: bool = False) -> pd.Series:


    cache = Path(cache)
    if refresh or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(SP500_URL).to_csv(cache, index=False)
    raw = pd.read_csv(cache, parse_dates=["date"]).sort_values("date")
    members = [frozenset(to_yahoo(t) for t in row.split(",") if t.strip()) for row in raw["tickers"]]
    return pd.Series(members, index=pd.DatetimeIndex(raw["date"]), name="members")


#lookahead guard
def _snapshot_on(snapshots: pd.Series, dates) -> list[frozenset]:
    pos = snapshots.index.searchsorted(pd.DatetimeIndex(dates), side="right") - 1 #checks on or before that date
    return [snapshots.iloc[p] if p >= 0 else frozenset() for p in pos]


#build download list 
def tickers_in_period(snapshots: pd.Series, start: str, end: str | None = None) -> list[str]:
    """Every ticker that was a member at any time in [start, end]: the list to download."""
    lists = _snapshot_on(snapshots, [pd.Timestamp(start)])          # members AT the start
    later = snapshots[snapshots.index > pd.Timestamp(start)]        # plus every change after
    if end is not None:
        later = later[later.index <= pd.Timestamp(end)]
    return sorted(set().union(*lists, *later))


def membership_mask(snapshots: pd.Series, dates, columns) -> pd.DataFrame:
    """Boolean table (dates x tickers): True where the ticker was an index member on that date."""
    lists = _snapshot_on(snapshots, dates)
    return pd.DataFrame([[c in members for c in columns] for members in lists],
                        index=pd.DatetimeIndex(dates), columns=columns)


def tradable_mask(prices: pd.DataFrame) -> pd.DataFrame:
    """True where the stock has a price on the last trading day of the month.

    Monthly prices use resample("ME").last(), which takes the last price that EXISTS in the
    month. So a stock that stopped trading on the 10th still gets a "month-end" price and
    could be bought at month end, which is impossible. This mask rules that out (within the
    5-day forward-fill that clean_prices applies).
    """
    return prices.notna().resample("ME").last()


def eligible(prices: pd.DataFrame, snapshots: pd.Series | None = None) -> pd.DataFrame:
    """Who may be ranked at each month end: tradable, and an index member if snapshots are given."""
    ok = tradable_mask(prices)
    if snapshots is not None:
        ok &= membership_mask(snapshots, ok.index, ok.columns)
    return ok

#reports month by month how many index members have Yahoo prices. the gap is the bias.
#also returns members missed for the most months, which we then can check from the original membership dict.
def coverage(snapshots: pd.Series, prices: pd.DataFrame, top: int = 15) -> tuple[pd.DataFrame, pd.Series]:
    have = tradable_mask(prices)

    dates = have.index
    names = tickers_in_period(snapshots, dates[0], dates[-1])
    members = membership_mask(snapshots, dates, names)
    have = have.reindex(columns=names, fill_value=False)
    report = pd.DataFrame({"members": members.sum(axis=1), "priced": (members & have).sum(axis=1)})
    report["coverage"] = report["priced"] / report["members"]
    missed = (members & ~have).sum().sort_values(ascending=False)
    return report, missed[missed > 0].head(top) 