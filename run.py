"""Run the full study: data -> signals -> backtests -> metrics -> results/.

some example prompts for desired running:
    python run.py                         # real data via yfinance (needs internet)
    python run.py --synthetic             # offline test run on simulated prices
    python run.py --holdout 2021-01-01 --cost-bps 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import backtest as bt
from src import data, metrics, signals

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--holdout", default="2021-01-01", help="Out-of-sample period starts here")
    p.add_argument("--cost-bps", type=float, default=10.0, help="Cost per unit of turnover, in basis points")
    p.add_argument("--quantile", type=float, default=0.2)
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--synthetic", action="store_true", help="Use simulated prices (no internet needed)")
    p.add_argument("--refresh", action="store_true", help="Re-download prices instead of using the cache")
    args = p.parse_args()

    RESULTS.mkdir(exist_ok=True)

    # 1. Data
    bench = None
    if args.synthetic:
        prices = data.synthetic_prices(start=args.start, momentum_strength=1.0)
    else:
        tickers = data.load_universe(ROOT / "universe.txt")
        raw = data.get_prices(tickers + [args.benchmark], args.start, args.end, refresh=args.refresh)
        bench = raw.pop(args.benchmark) if args.benchmark in raw else None
        prices = raw
    prices, quality = data.clean_prices(prices)
    quality.to_csv(RESULTS / "data_quality.csv")
    print(f"Universe: {prices.shape[1]} stocks, {prices.index[0].date()} to {prices.index[-1].date()}")

    # 2. Signals and forward returns
    sigs = signals.build_signals(prices)
    fwd = signals.forward_returns(prices)

    # 3. Backtests
    results = {name: bt.run_backtest(name, s, fwd, args.cost_bps, args.quantile) for name, s in sigs.items()}
    baselines = {"equal_weight": bt.equal_weight_baseline(fwd)}
    if bench is not None:
        baselines[args.benchmark] = bt.benchmark_returns(bench)

    # 4. Metrics, in-sample vs held-out
    rows = []
    for name, res in results.items():
        for label, r in zip(("in_sample", "holdout"), bt.split(res.returns, args.holdout)):
            if len(r):
                rows.append({"strategy": name, "period": label, **metrics.summarize(r, res.turnover, res.ic)})
    for name, r_all in baselines.items():
        for label, r in zip(("in_sample", "holdout"), bt.split(r_all, args.holdout)):
            if len(r):
                rows.append({"strategy": name, "period": label, **metrics.summarize(r)})
    summary = pd.DataFrame(rows).set_index(["strategy", "period"]).round(4)
    summary.to_csv(RESULTS / "summary.csv")
    (RESULTS / "summary.md").write_text(summary.to_markdown() if _has_tabulate() else summary.to_string())
    print(summary.to_string())

    # 5. Chart: cumulative net returns
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, res in results.items():
        (1 + res.returns).cumprod().plot(ax=ax, label=f"{name} (long-short, net)")
    for name, r in baselines.items():
        (1 + r).cumprod().plot(ax=ax, label=name, linestyle="--")
    ax.axvline(pd.Timestamp(args.holdout), color="grey", linewidth=1)
    ax.text(pd.Timestamp(args.holdout), ax.get_ylim()[1], " holdout", va="top", color="grey")
    ax.set_title("Growth of $1, monthly rebalance")
    ax.set_ylabel("Growth of $1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "cumulative_returns.png", dpi=150)
    print(f"\nSaved results to {RESULTS}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
