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
from src import data, metrics, signals, factors, universe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

"""
note the chnage from RESULTS/ to results_dir / ...
this allows us to separate the typical universe from say sp500_pit or whatnot.
"""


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
    p.add_argument("--no-factors", action="store_true", help="Skip the Fama-French factor regressions")
    p.add_argument("--universe", choices=["static", "sp500_pit"], default="static",
                   help="static: tickers in universe.txt (survivorship-biased). " #static is default
                        "sp500_pit: stocks that were in the S&P 500 at each date")
    args = p.parse_args()

    """
    each "universe" gets its own results folder so runs can be compared side by side.
    """
    results_dir = RESULTS if args.universe == "static" else RESULTS / args.universe
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data
    bench = None
    snapshots = None  # point-in-time index membership; stays None for the static universe
    if args.synthetic:
        prices = data.synthetic_prices(start=args.start, momentum_strength=1.0)
    else:
        if args.universe == "sp500_pit":
            snapshots = universe.load_membership(refresh=args.refresh)
            tickers = universe.tickers_in_period(snapshots, args.start, args.end)
            cache = data.DATA_DIR / "prices_sp500_pit.parquet"
        else:
            tickers = data.load_universe(ROOT / "universe.txt")
            cache = data.DATA_DIR / "prices.parquet"
        raw = data.get_prices(tickers + [args.benchmark], args.start, args.end, cache=cache, refresh=args.refresh)
        bench = raw.pop(args.benchmark) if args.benchmark in raw else None
        prices = raw
    # The 20%-missing rule drops stocks that didn't trade for the WHOLE period, i.e. exactly
    # the ones that joined late or died. In point-in-time mode that would bring the bias back.
    max_missing = 1.0 if snapshots is not None else 0.2 #switches off old 20%-missing rule. membership = eligibility now
    prices, quality = data.clean_prices(prices, max_missing_frac=max_missing)
    quality.to_csv(results_dir / "data_quality.csv")
    print(f"Universe: {prices.shape[1]} stocks, {prices.index[0].date()} to {prices.index[-1].date()}")
    if snapshots is not None:
        cov, missed = universe.coverage(snapshots, prices)
        cov.to_csv(results_dir / "universe_coverage.csv")
        print(f"Point-in-time S&P 500: {cov['members'].mean():.0f} members per month on average; "
              f"prices for {cov['coverage'].mean():.0%} of them "
              f"(lowest {cov['coverage'].min():.0%}, in {cov['coverage'].idxmin():%Y-%m}).")
        print(f"Membership data ends {snapshots.index[-1].date()}; later months reuse that list.")
        print("Members missing the most months (ticker: months):",
              ", ".join(f"{t}: {n}" for t, n in missed.items()))

    # 2. Signals and forward returns
    sigs = signals.build_signals(prices)
    fwd = signals.forward_returns(prices)


    # Eligibility at month end t: still trading on t, and (sp500_pit) an index member on t.
    # Ineligible stocks get a NaN signal, so they are never ranked or traded.
    elig = universe.eligible(prices, snapshots)
    sigs = {name: s.where(elig.reindex(index=s.index, columns=s.columns, fill_value=False))
            for name, s in sigs.items()}
    fwd_eligible = fwd.where(elig.reindex(index=fwd.index, columns=fwd.columns, fill_value=False))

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
    summary.to_csv(results_dir / "summary.csv")
    (results_dir / "summary.md").write_text(summary.to_markdown() if _has_tabulate() else summary.to_string())
    print(summary.to_string())

    # 4b. Factor regressions: is each return real alpha, or exposure to known factors?
    if args.synthetic or args.no_factors:
        print("\nSkipping factor regressions (synthetic prices have no matching real factors).")
    else:
        try:
            ff = factors.get_factors(refresh=args.refresh)
        except Exception as exc:  # no internet, site moved, etc.: keep the rest of the run
            print(f"\nSkipping factor regressions (could not load Fama-French data: {exc})")
        else:
            strat_returns = {name: res.returns for name, res in results.items()}
            strat_returns.update(baselines)
            reg = factors.regression_table(strat_returns, ff, args.holdout, subtract_rf=set(baselines))
            reg.round(4).to_csv(results_dir / "factor_regressions.csv")
            last = ff.index[-1].date()
            print(f"\nFactor regressions (FF5 + momentum, full sample, factors through {last}):")
            print(factors.brief(reg, "full", "FF5+MOM").to_string())
            print("Alpha by model and period (annualized, HAC t-stat in brackets):")
            a = reg["alpha_ann"].map("{:+.3f}".format) + " [" + reg["alpha_t"].map("{:+.2f}".format) + "]"
            order = reg.index.droplevel("model").unique()  # keep strategy/period order
            print(a.unstack("model").reindex(order)[list(factors.MODELS)].to_string())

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
    fig.savefig(results_dir / "cumulative_returns.png", dpi=150)
    print(f"\nSaved results to {results_dir}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
