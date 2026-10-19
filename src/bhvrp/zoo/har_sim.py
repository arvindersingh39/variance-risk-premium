"""Seeded positive daily HAR simulation and horizon-specific projections."""
import numpy as np
from .._validation import integer, scalar, real_array
from .ols import ols


def simulate_har(n_days: int, coefs: dict[str, float], seed: int) -> np.ndarray:
    """Gamma innovations, 22 mean-initialized lags and 500 generated burn-in days."""
    n_days = integer(n_days, 'n_days', 1)
    if not isinstance(coefs, dict) or set(coefs) != {'c', 'bd', 'bw', 'bm'}:
        raise ValueError('coefs must have exactly c,bd,bw,bm keys')
    c = scalar(coefs['c'], 'c', positive=True)
    bd, bw, bm = (scalar(coefs[key], key) for key in ('bd', 'bw', 'bm'))
    persistence = bd + bw + bm
    if persistence >= 1:
        raise ValueError('sum of HAR slopes must be < 1')
    mu = (c + 0.09) / (1.0 - persistence)
    if not np.isfinite(mu):
        raise ValueError('HAR mean is not finite')
    innovations = 0.01 + 0.02 * np.random.default_rng(seed).gamma(
        shape=4, scale=1, size=n_days + 500)
    path = np.empty(n_days + 500 + 22, dtype=np.float64)
    path[:22] = mu
    for i, eps in enumerate(innovations, start=22):
        path[i] = (c + bd * path[i-1] + bw * np.mean(path[i-5:i])
                   + bm * np.mean(path[i-22:i]) + eps)
    return path[522:].copy()


def har_regress(rv: np.ndarray, horizon: int) -> np.ndarray:
    """Project the future daily/summed RV on unscaled trailing HAR means."""
    rv = real_array(rv, 'rv')
    if rv.ndim != 1 or np.any(rv <= 0):
        raise ValueError('rv must be positive finite one-dimensional data')
    horizon = integer(horizon, 'horizon', 1)
    if horizon not in (1, 22):
        raise ValueError('horizon must be 1 or 22')
    n = len(rv) - horizon - 21
    if n <= 4:
        raise ValueError('HAR regression requires more than four complete rows')
    # Sliding windows avoid cumulative-sum cancellation and keep dates explicit.
    windows = np.lib.stride_tricks.sliding_window_view
    t = np.arange(21, len(rv) - horizon)
    weekly = windows(rv, 5).mean(axis=1)[t-4]
    monthly = windows(rv, 22).mean(axis=1)[t-21]
    X = np.column_stack((np.ones(n), rv[t], weekly, monthly))
    y = windows(rv, horizon).sum(axis=1)[t+1]
    if np.linalg.lstsq(X, y, rcond=None)[2] != 4:
        raise ValueError('HAR regression requires full column rank')
    return ols(X, y)[0]


def population_projection(coefs: dict[str, float], seed: int) -> np.ndarray:
    """Specified million-retained-day empirical horizon-22 projection."""
    return har_regress(simulate_har(1_000_000, coefs, seed), 22)
