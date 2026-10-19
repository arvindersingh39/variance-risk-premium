"""Shared input validation for finite real arrays and scalar parameters."""
from __future__ import annotations

import numbers
import numpy as np


def real_array(value, name: str) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in 'biuf':
            raise ValueError(f'{name} must be a real numerical array')
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite real numerical array') from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must be finite')
    return result


def integer(value, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f'{name} must be an integer >= {minimum}')
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return int(value)


def scalar(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f'{name} must be a finite real scalar')
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f'{name} is outside its permitted range')
    return result


def returns_array(value) -> np.ndarray:
    result = real_array(value, 'r')
    if result.ndim != 2 or result.shape[1] < 1:
        raise ValueError('r must have shape [N,M] with M>=1')
    return result


def overnight_array(value, n_days: int) -> np.ndarray:
    if value is None:
        return np.zeros(n_days, dtype=np.float64)
    result = real_array(value, 'overnight')
    if result.shape != (n_days,):
        raise ValueError('overnight must have exact shape [N]')
    return result
