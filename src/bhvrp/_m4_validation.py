"""Validation shared by the M4 calendar and regression interfaces."""
import numpy as np
import pandas as pd
from ._validation import integer


def dated(value, name='series'):
    if not isinstance(value, (pd.Series, pd.DataFrame)):
        raise ValueError(f'{name} must be a dated pandas object')
    idx = value.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None
            or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing
            or not (idx == idx.normalize()).all()):
        raise ValueError(f'{name} requires sorted unique timezone-naive dates')
    try:
        raw = value.to_numpy()
        if raw.dtype.kind not in 'biuf':
            raise ValueError('non-real values')
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must contain real numbers') from exc
    if np.isinf(arr).any():
        raise ValueError(f'{name} contains infinity')
    return value.astype(np.float64).copy()


def series(value, name='series'):
    if not isinstance(value, pd.Series):
        raise ValueError(f'{name} must be a Series')
    return dated(value, name)


def horizon(H):
    H = integer(H, 'H', 1)
    if H not in (1, 3, 12):
        raise ValueError('H must be 1, 3 or 12')
    return H


def model_ids(models, mandatory=False):
    result = sorted({integer(m, 'model', 1) for m in models})
    if mandatory and not {8, 11, 30}.issubset(result):
        raise ValueError('models must include 8, 11, 30')
    return result


def monthly_lhs(y):
    s = series(y, 'y')
    periods = s.index.to_period('M')
    if not periods.is_unique:
        raise ValueError('y must have at most one observation per month')
    s.index = periods.to_timestamp('M')
    return s


def horizons(y):
    if not all(h in y for h in (1, 3, 12)):
        raise ValueError('y requires horizons 1, 3, 12')
    return {h: monthly_lhs(y[h]) for h in (1, 3, 12)}


def complete_frame(*values):
    df = pd.concat(values, axis=1, join='inner').sort_index()
    return df.loc[np.isfinite(df.to_numpy()).all(axis=1)]
