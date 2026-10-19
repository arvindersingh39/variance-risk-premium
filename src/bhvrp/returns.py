"""Explicit calendar-month sampling and forward excess-return windows."""
import pandas as pd

def month_end(series: pd.Series) -> pd.Series:
    """Return the last dated observation of each calendar month, relabeled month-end.

    Reindex over every month from first to last, leaving absent months NaN.
    Select the last row even if its value is NaN (not pandas last(skipna=True)).
    Dates must be sorted unique timezone-naive; monthly labeled inputs are
    idempotent. No filling and no use of a following month's information.
    """
    raise NotImplementedError

def build_lhs(logret_m: pd.Series, tbill_m: pd.Series, H: int, *, frequency: str = 'monthly', tbill_units: str = 'monthly_percent') -> pd.Series:
    """Return annualized-percent excess return averaged over months t+1..t+H.

    H must be 1,3,12. Monthly logret_m is percent/month with at most one row
    per month. frequency='daily' sums percent log returns within month; any
    supplied NaN makes that month's return missing. A completely absent month
    stays missing; daily exchange-calendar completeness is caller's duty.
    tbill_units='monthly_percent' means an already aligned monthly log-return
    proxy b_s in percent, at most one row per month, used without shifting.
    tbill_units='annualized_percent' means bill quotes: take prior month's
    last available trading-date row and divide by 12 to finance month s.
    The quote option works with daily or monthly quotes; no forward filling.
    Build a full calendar grid covering returns and bills, e_s=12*(r_s-b_s),
    y[t]=mean(e[t+1:t+H+1]); retain t in the observed return-month span only
    when every forward month is finite. Output index is calendar month-end,
    name y_H{H}. H=1 uses the next month, never the current month. Unsupported
    options, duplicate dates and infinite values raise ValueError.
    """
    raise NotImplementedError
