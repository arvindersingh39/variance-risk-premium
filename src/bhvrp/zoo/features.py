"""Trailing monthly-unit features from the existing M1 daily measures."""
import numpy as np
import pandas as pd
from .._validation import integer


def _array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'biuf':
        raise ValueError(f'{name} must be real numeric data')
    out = np.asarray(raw, dtype=np.float64)
    if np.any(np.isinf(out)):
        raise ValueError(f'{name} contains infinities')
    return out


def _columns(frame, names):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError('expected a DataFrame')
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('index must be unique and monotonically increasing')
    if not frame.columns.is_unique:
        raise ValueError('columns must be unique')
    return _array(frame.loc[:, list(names)].to_numpy(), 'required columns')


def horizon_aggregates(x: np.ndarray, h: int) -> np.ndarray:
    """(22/h) times a complete trailing sum; missing windows remain NaN."""
    x = _array(x, 'x')
    if x.ndim != 1:
        raise ValueError('x must be one-dimensional')
    h = integer(h, 'h', 1)
    return pd.Series(x).rolling(h, min_periods=h).sum().to_numpy() * (22.0 / h)


def neg_return_aggregate(ret: np.ndarray, h: int) -> np.ndarray:
    """Aggregate returns first, then retain only the negative part."""
    return np.minimum(horizon_aggregates(ret, h), 0.0)


def target_rv22(rv: np.ndarray) -> np.ndarray:
    """Future sum over t+1,...,t+22, with no contemporaneous RV."""
    trailing = horizon_aggregates(rv, 22)
    result = np.full(trailing.shape, np.nan, dtype=np.float64)
    if len(result) > 22:
        result[:-22] = trailing[22:]
    return result


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Preserve M1's measures, index and rows; only target looks forward."""
    values = _columns(daily, ('RV', 'C', 'J', 'ret', 'VIX'))
    rv, c, j, ret, vix = values.T
    data = {'vix2': vix ** 2 / 12.0}
    for prefix, x in [('c', c), ('j', j), ('rv', rv)]:
        for h in (22, 5, 1):
            data[f'{prefix}{h}'] = horizon_aggregates(x, h)
    for h in (22, 5, 1):
        data[f'r{h}'] = neg_return_aggregate(ret, h)
    data['target'] = target_rv22(rv)
    return pd.DataFrame(data, index=daily.index, dtype=np.float64)
