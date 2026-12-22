"""Forecast and signal statistics (numpy/scipy only).

QLIKE, Mincer–Zarnowitz with Newey–West errors, Diebold–Mariano with the Harvey–Leybourne–Newbold
correction, rank IC with a moving-block bootstrap CI, and a block-bootstrap CI for a mean.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def qlike_loss(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    r = actual / forecast
    return r - np.log(r) - 1.0


def nw_var(x: np.ndarray, lags: int) -> float:
    """Newey–West long-run variance of a demeaned series."""
    u = x - x.mean()
    v = u @ u / len(u)
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / len(u)
    return float(v)


def mincer_zarnowitz(actual: np.ndarray, forecast: np.ndarray, lags: int) -> dict:
    X = np.column_stack((np.ones(len(forecast)), forecast))
    b = np.linalg.lstsq(X, actual, rcond=None)[0]
    e = actual - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(Q @ S @ Q))
    return dict(alpha=float(b[0]), beta=float(b[1]), se_beta=float(se[1]), r2=float(1 - e.var() / actual.var()))


def dm_hln(loss_a: np.ndarray, loss_b: np.ndarray, h: int, lags: int | None = None) -> dict:
    """H0: equal expected loss. Negative stat: model a has lower loss. Newey–West lags default to h − 1."""
    d = loss_a - loss_b
    T = len(d)
    v = nw_var(d, h - 1 if lags is None else lags)
    stat = d.mean() / np.sqrt(v / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dict(stat=float(stat), p=float(2 * stats.t.sf(abs(stat), T - 1)), T=T)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.spearmanr(a, b).statistic)


def block_bootstrap_ic(a: np.ndarray, b: np.ndarray, block: int, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(a)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    ics = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, k)])[:n]
        ics.append(spearman(a[idx], b[idx]))
    lo, hi = np.percentile(ics, [2.5, 97.5])
    return dict(ic=spearman(a, b), lo=float(lo), hi=float(hi))


def block_bootstrap_mean(x: np.ndarray, block: int, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(x)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    means = [np.concatenate([x[s:s + block] for s in rng.choice(starts, k)])[:n].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi))
