# Equity Signal Backtest

some fooling around with equity signal backtesting. exploring markets and financial data has always been an interest of mine, so I'm excited to apply it in a project with data similar to those of my previous internships.

for github-- will probably upload my first prototype as one whole, and then any future explorations once finished. 

to summarize, this repo tests three classic equity signals (12-1 momentum, 1-month reversal, low volatility) on US large-cap stocks with a point-in-time, walk-forward, long-short backtest. 

## installation guidelines:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q          # 6 tests, including a look-ahead check
python run.py --synthetic    # offline dry run on simulated prices
python run.py                # real run: downloads prices with yfinance and caches them
```

some things to use: `--holdout 2021-01-01`, `--cost-bps 20`, `--quantile 0.1`, `--start 2008-01-01`, `--refresh` (re-download prices).

run this chronologically! any issues can be attributed to the cd being in wrong place, etc.

## Methods

Data -- Daily split/dividend-adjusted closes for the tickers in `universe.txt`, plus SPY as a benchmark.logged in `data_quality.csv`. |

Signals (month end *t*) -- **momentum_12_1**: return from *t*-12 to *t*-1. **reversal_1m**: negative return from *t*-1 to *t*. **low_volatility**: negative 63-day realized volatility.

Portfolio -- Long the top 20% and short the bottom 20% by signal, equal-weighted, rebalanced monthly. 

Returns (month end *t*) --  The portfolio formed at *t* earns the *t* → *t*+1 return. Transaction costs = turnover × cost (default 10 bps). note this is to avoid look-ahead bias by using signals from the past with the results scored in the *future*.

Baselines --  An equal-weight portfolio of the whole universe, and SPY. 

Factor regressions -- Net strategy returns regressed on CAPM, FF3, Carhart 4, FF5 and FF5+momentum factors (Kenneth French data library), with Newey-West t-stats, for full / in-sample / holdout periods. Long-only baselines use excess returns over the T-bill rate. Output: `results/factor_regressions.csv`

Metrics are: annualized return, volatility, Sharpe ratio, max drawdown, return t-stat, average monthly turnover, and the information coefficient (Spearman rank correlation of the signal with next-month returns) with its t-stat.

## Tests

- **No look-ahead:** prices after a cutoff are tampered with, and every signal on or before the cutoff must stay identical.
- **Positive control:** on simulated data with a planted momentum effect, the backtest must detect it (positive IC and returns).
- Forward-return alignment, dollar-neutral weights, cost handling, and metric correctness.

## Note: 

- **Survivorship bias:** `universe.txt` is a list of companies that exist today. run with `--universe sp500_pit` to use point-in-time S&P membership instead.

this makes it so a stock is eligible only in months it was both actually in the index (results go to `results/sp500_pit/`). however there still is the issue that Yahoo has no prices for many companies that were later acquired or went under. For now, this is still a solid fix.

- **Sharpe uses a 0% risk-free rate.**

## Results
    in initial tests I found had mostly inconclusive results, but some good observations can be made. the biggest trends were momentum being weak against mega-cap stocks, and also that the low volatility stocks failed the worst. I can attribute the latter to stocks being previously volatile (such as Nvidia) that then grew hugely, so the data was actually shorting the bigger winners.

    would want to keep exploring plus factor in some more regressional strategies with things like the Fama-French factors (there's a very valuable data library from Kenneth French that I heard about and would love to explore it)


That's it for the trial run. Will keep exploring this -- very interesting to say the least!