"""Calendar-month sampling and forward annualized excess returns (percent)."""
import numpy as np
import pandas as pd
from ._m4_validation import series as validate_series, horizon


def month_end(series: pd.Series) -> pd.Series:
    """Select the actual last row, including NaN; retain missing calendar months."""
    s = validate_series(series)
    if s.empty:
        return s
    periods = s.index.to_period('M')
    keep = ~periods.duplicated(keep='last')
    result = s.iloc[np.flatnonzero(keep)].copy()
    result.index = periods[keep].to_timestamp('M')
    grid = pd.period_range(periods[0], periods[-1], freq='M').to_timestamp('M')
    return result.reindex(grid)


def build_lhs(logret_m: pd.Series, tbill_m: pd.Series, H: int, *, frequency: str = 'monthly', tbill_units: str = 'monthly_percent') -> pd.Series:
    """Average e[t+1]..e[t+H], e=12*(monthly return - monthly bill)."""
    H = horizon(H)
    if frequency not in ('daily', 'monthly') or tbill_units not in ('monthly_percent', 'annualized_percent'):
        raise ValueError('unsupported return frequency or bill units')
    r = validate_series(logret_m, 'logret')
    b = validate_series(tbill_m, 'tbill')
    rp = r.index.to_period('M')
    bp = b.index.to_period('M')
    if frequency == 'monthly' and not rp.is_unique:
        raise ValueError('monthly returns must have at most one row per month')
    if tbill_units == 'monthly_percent' and not bp.is_unique:
        raise ValueError('monthly bills must have at most one row per month')
    if r.empty:
        return pd.Series([], index=pd.DatetimeIndex([]), dtype=float, name=f'y_H{H}')
    if frequency == 'daily':
        r = r.groupby(rp).agg(lambda a: a.sum(skipna=False))
        r.index = r.index.to_timestamp('M')
    else:
        r.index = rp.to_timestamp('M')
    b = month_end(b)
    first = min(r.index.min(), b.index.min()) if not b.empty else r.index.min()
    last = max(r.index.max(), b.index.max()) if not b.empty else r.index.max()
    grid = pd.period_range(first, last, freq='M').to_timestamp('M')
    b = b.reindex(grid)
    if tbill_units == 'annualized_percent':
        b = b.shift(1) / 12.0
    e = 12.0 * (r.reindex(grid) - b)
    forward = pd.concat([e.shift(-j) for j in range(1, H + 1)], axis=1)
    out = forward.mean(axis=1).where(forward.notna().all(axis=1))
    out = out.loc[(out.index >= r.index.min()) & (out.index <= r.index.max())].dropna()
    return out.rename(f'y_H{H}')
