"""gets and cleans metrics"""
from __future__ import annotations #very helpful module to help the code run chronologically --> don't need to define the hints beforehand if they are defined farther down.
#no effects on runtime! shoutout Krish

import numpy as np
import pandas as pd #will be using Series --> helpful to add across Series where indexing may vary when the label is the same.

MONTHS = 12 #obviously


def annual_return(r: pd.Series) -> float:
    #note this is arithmetic basic of the sharpe ratio 
    return float(r.mean() * MONTHS)


def annual_vol(r: pd.Series) -> float: 
    #degrees of freedom one as we divide by n-1
    return float(r.std(ddof=1) * np.sqrt(MONTHS)) 


def sharpe(r: pd.Series) -> float:
    """Annualized Sharpe ratio with a 0% risk-free rate (albeit this is arbitrary)."""
    sd = r.std(ddof=1) #defined as return per unit of risk
    return float(r.mean() / sd * np.sqrt(MONTHS)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod() # worst loss after a peak 
    return float((wealth / wealth.cummax() - 1).min())


def t_stat(x: pd.Series) -> float:
    x = x.dropna() #drop null rows

    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else float("nan")

""" (x.std(ddof=1) / np.sqrt(len(x))) is standard error """


def summarize(r: pd.Series, turnover: pd.Series | None = None, ic: pd.Series | None = None) -> dict:
    """take all helper functions and return as a dict """
    out = { 
        "months": int(r.count()),
        "ann_return": annual_return(r),
        "ann_vol": annual_vol(r),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "return_t_stat": t_stat(r),
    }
    if turnover is not None:
        out["avg_monthly_turnover"] = float(turnover.loc[r.index].mean())
    if ic is not None:
        ic = ic.loc[r.index]
        out["mean_ic"] = float(ic.mean())
        out["ic_t_stat"] = t_stat(ic)
    return out

def main():
    if main == "__init__":
        return