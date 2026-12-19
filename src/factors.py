"""
Fama-French factor regressions

Model, estimated by OLS on monthly returns:

    r_t = alpha + b1 * (Mkt - RF)_t + b2 * SMB_t + ... + e_t

    Still learning as to the "why" and undersanding the pieces, but I got a pretty good idea
    of how to interact with it via CSV file.


    still very early in testing as this is new territory, but very similar data analysis tools
    from my previous work/project experience.

    Note:
    Factor data comes free from Kenneth French's data library and is cached in data/.
    Factor returns there are in PERCENT and dated YYYYMM; we convert to decimals, dated at
    month end, so they line up with BacktestResult.returns (dated at the end of the month
    the return was earned in).
"""

#will have thorough explanations for myself throughout. some new libraries and whatnot

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).resolve().parent.parent / "data" 
MONTHS = 12


FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
DATASETS = {
    "ff5": "F-F_Research_Data_5_Factors_2x3",  # Mkt-RF, SMB, HML, RMW, CMA, RF
    "mom": "F-F_Momentum_Factor",              # Mom (renamed MOM below)
}

# Each model is a list of factor columns. All of them come from the 5-factor file, so the
# "FF3" SMB is the 5-factor-file version (built from 3 sorts), which is very close to,
# but not identical to, the SMB in the separate 3-factor file.
MODELS: dict[str, list[str]] = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "Carhart4": ["Mkt-RF", "SMB", "HML", "MOM"],
    "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
    "FF5+MOM": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"],
}
ALL_FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"] #helpful to keep everything in fixed, readable order

def parse_french_csv(text: str) -> pd.DataFrame:
    """func for parsing the monthly table out of a Ken French CSV file.


    for self: 
        The files look like:
            <a few lines of free-text notes>
            ,Mkt-RF,SMB,HML,RMW,CMA,RF          <- header (first field blank)
            196307,  -0.39,  -0.48, ...          <- monthly rows keyed by YYYYMM
            ...
            <blank line>
            Annual Factors: January-December    <- annual table keyed by YYYY 

        So we find the first row whose first field is a 6-digit YYYYMM, take the line just
        above it as the header, and read rows until the YYYYMM pattern stops.
    """
    lines = text.splitlines() #makes array (list) of each line

    def is_month_row(line: str) -> bool:  
        #make sure a date "YYYYMM" exists
        first = line.split(",")[0].strip()
        return len(first) == 6 and first.isdigit()

    start = next((i for i, ln in enumerate(lines) if is_month_row(ln)), None)
    if start is None or start == 0:
        raise ValueError("No monthly table found in Ken French file")

    header = [c.strip() for c in lines[start - 1].split(",")[1:]]
    rows = []
    for ln in lines[start:]:
        if not is_month_row(ln):
            break  # end of the monthly table
        parts = [p.strip() for p in ln.split(",")]
        rows.append(parts[: len(header) + 1])

    df = pd.DataFrame([r[1:] for r in rows], index=[r[0] for r in rows], columns=header).astype(float)
    df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "date"
    df = df.mask(df <= -99.99)  # French codes missing values as -99.99 / -999 because its impossible. well, i wish i could invest in that.
    df = df.rename(columns={"Mom": "MOM"})
    return df / 100.0  # make it a decimal



def download_french(name: str, timeout: int = 30) -> pd.DataFrame:
    """one zipped CSV from the French data library and parse its monthly table."""
    url = FRENCH_URL.format(name=name)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}) #arbitrary
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    return parse_french_csv(text)




#look into this
def get_factors(cache: str | Path = DATA_DIR / "ff_factors.parquet", refresh: bool = False) -> pd.DataFrame:
    """monthly Mkt-RF, SMB, HML, RMW, CMA, MOM and RF (decimals, month-end index), cached."""
    cache = Path(cache)
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    ff5 = download_french(DATASETS["ff5"])
    mom = download_french(DATASETS["mom"])

    factors = ff5.join(mom[["MOM"]], how="inner").sort_index()

    cache.parent.mkdir(parents=True, exist_ok=True)
    factors.to_parquet(cache)
    return factors




"""
the regressional stuff. complete prototype but fun to understand. definitely a deeper level.
will have basically line for line notes to help me get down the main concepts in the algorithm
"""

def newey_west_lags(n: int) -> int:
    """standard rule of thumb for the number of HAC (months of autocorrelation) lags: floor(4 * (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def factor_regression(r: pd.Series, factors: pd.DataFrame, model: str = "FF5+MOM",
                      subtract_rf: bool = False, hac_lags: int | None = None,
                      min_months: int = 24) -> dict:
    """regress monthly returns on one factor model and return alpha, betas and fit stats.

    subtract_rf: set True for LONG-ONLY portfolios (equal_weight, SPY) so the left-hand side
        is an excess return like the factors. Leave False for the dollar-neutral long-short
        strategies: they are self-financing, so their return is already an excess return.

    standard errors are Newey-West (HAC), which stay honest when residuals are
    autocorrelated, as monthly strategy returns usually are.
    """
    
    import statsmodels.api as sm

    cols = MODELS[model]
    df = pd.concat([r.rename("y"), factors[cols + ["RF"]]], axis=1, join="inner").dropna()
    n = len(df)
    out: dict = {"model": model, "months": n}
    if n < max(min_months, len(cols) + 2):
        return out  # too short to say anything; the row shows up as NaN

    y = df["y"] - df["RF"] if subtract_rf else df["y"]
    X = sm.add_constant(df[cols])
    lags = newey_west_lags(n) if hac_lags is None else hac_lags
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    resid_sd = float(np.sqrt(fit.mse_resid))
    alpha_m = float(fit.params["const"])
    out.update({
        "alpha_ann": alpha_m * MONTHS,                   # annualized (arithmetic) alpha
        "alpha_t": float(fit.tvalues["const"]),          # HAC t-stat; |t| > 2 ~ 5% level
        "alpha_p": float(fit.pvalues["const"]),
        "r2": float(fit.rsquared),                       # share of variance explained by factors
        "adj_r2": float(fit.rsquared_adj),
        "resid_vol_ann": resid_sd * np.sqrt(MONTHS),     # risk the factors do NOT explain
        "appraisal_ratio": alpha_m / resid_sd * np.sqrt(MONTHS) if resid_sd > 0 else np.nan,
    })
    for c in cols:
        out[f"b_{c}"] = float(fit.params[c])
        out[f"t_{c}"] = float(fit.tvalues[c])
    return out


def regression_table(strategies: dict[str, pd.Series], factors: pd.DataFrame, holdout: str,
                     subtract_rf: set[str] | frozenset[str] = frozenset(),
                     models: list[str] | None = None) -> pd.DataFrame:
    """Run every model on every strategy for the full sample, in-sample and holdout periods."""
    cut = pd.Timestamp(holdout)
    rows = []
    for name, r in strategies.items():
        periods = {"full": r, "in_sample": r[r.index < cut], "holdout": r[r.index >= cut]}
        for period, rr in periods.items():
            for model in models or list(MODELS):
                res = factor_regression(rr, factors, model, subtract_rf=name in subtract_rf)
                rows.append({"strategy": name, "period": period, **res})
    table = pd.DataFrame(rows).set_index(["strategy", "period", "model"])
    # Fixed column order: fit stats first, then each beta next to its t-stat.
    first = ["months", "alpha_ann", "alpha_t", "alpha_p", "r2", "adj_r2", "resid_vol_ann", "appraisal_ratio"]
    betas = [c for f in ALL_FACTORS for c in (f"b_{f}", f"t_{f}") if c in table.columns]
    return table[[c for c in first if c in table.columns] + betas]


def brief(table: pd.DataFrame, period: str = "full", model: str = "FF5+MOM") -> pd.DataFrame:
    """Compact console view: one row per strategy for a given period and model."""
    t = table.xs((period, model), level=("period", "model"))
    cols = ["months", "alpha_ann", "alpha_t", "adj_r2"] + [c for c in t.columns if c.startswith("b_")]
    return t[cols].round(3)
