"""Within-day realized measures in percent squared.

The optional significance gate assumes constant intraday Gaussian volatility;
it is not a stochastic-volatility-robust jump test.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import log_ndtr, ndtri

from ._validation import (real_array, integer, scalar, returns_array,
                          overnight_array)


@dataclass(frozen=True)
class JumpSeparation:
    """Daily components; tbpv includes overnight only in continuous mode."""
    rv: np.ndarray
    tbpv: np.ndarray
    c: np.ndarray
    j: np.ndarray
    jump_flag: np.ndarray


@dataclass(frozen=True)
class LocalVarianceResult:
    """Final variance, updated mask, pass count, and exact-mask convergence.

    At a nonconverged cap, kept may differ from the mask producing variance.
    Frozen attributes do not make array buffers read-only.
    """
    variance: np.ndarray
    kept: np.ndarray
    iterations: int
    converged: bool


def to_percent_returns(log_price: np.ndarray) -> np.ndarray:
    """Convert finite [N,M+1] dimensionless prices to [N,M] percent returns."""
    prices = real_array(log_price, 'log_price')
    if prices.ndim != 2 or prices.shape[1] < 2:
        raise ValueError('log_price must have shape [N,M+1] with M>=1')
    return np.diff(prices, axis=1) * 100.0


def realized_variance(r: np.ndarray, overnight: np.ndarray | None = None) -> np.ndarray:
    """Daily sum of squared intraday and overnight percent returns."""
    r = returns_array(r)
    o = overnight_array(overnight, r.shape[0])
    return np.sum(r * r, axis=1, dtype=np.float64) + o * o


def local_variance_info(r: np.ndarray, L: int = 25, c_V: float = 3.0, max_iter: int = 50) -> LocalVarianceResult:
    """Synchronous Gaussian local filter, with whole-day fallback and diagnostics."""
    r = real_array(r, 'r')
    if r.ndim != 1 or r.size == 0:
        raise ValueError('r must be a nonempty one-dimensional array')
    L = integer(L, 'L', 2)
    max_iter = integer(max_iter, 'max_iter', 1)
    c_V = scalar(c_V, 'c_V', positive=True)
    q = r * r
    indices = np.arange(r.size)
    offsets = np.abs(indices[:, None] - indices[None, :])
    weights = np.exp(-0.5 * (offsets / L) ** 2)
    weights[(offsets <= 1) | (offsets > L)] = 0.0
    kept = np.ones(r.size, dtype=bool)
    for iteration in range(1, max_iter + 1):
        active_weights = weights * kept[None, :]
        denominator = active_weights.sum(axis=1)
        numerator = (active_weights * q[None, :]).sum(axis=1)
        fallback = float(q[kept].mean()) if np.any(kept) else 0.0
        variance = np.full(r.size, fallback, dtype=np.float64)
        np.divide(numerator, denominator, out=variance, where=denominator > 0)
        next_kept = q <= (c_V * c_V) * variance
        converged = np.array_equal(next_kept, kept)
        kept = next_kept
        if converged:
            break
    return LocalVarianceResult(variance, kept, iteration, bool(converged))


def local_variance(r: np.ndarray, L: int = 25, c_V: float = 3.0, max_iter: int = 50) -> np.ndarray:
    """Return only the variance field of the shared filter engine."""
    return local_variance_info(r, L, c_V, max_iter).variance


def tbpv(r: np.ndarray, c: float = 3.0) -> np.ndarray:
    """Intraday threshold bipower variation, without finite-sample scaling."""
    r = returns_array(r)
    c = scalar(c, 'c', positive=True)
    logphi = -0.5 * c * c - 0.5 * np.log(2.0 * np.pi)
    h = np.exp(logphi - np.log(c) - log_ndtr(-c))
    result = np.empty(r.shape[0], dtype=np.float64)
    for t, day in enumerate(r):
        variance = local_variance(day)
        threshold = (c * c) * variance
        z = np.abs(day).copy()
        outlier = day * day > threshold
        z[outlier] = np.sqrt(threshold[outlier]) * h
        result[t] = (np.pi / 2.0) * np.sum(z[1:] * z[:-1])
    return result


def separate_jumps(r: np.ndarray, overnight: np.ndarray | None = None, overnight_in: str = 'jump', jump_test_alpha: float | None = 0.999) -> JumpSeparation:
    """Split RV into nonnegative jumps and continuous variance, optionally gated.

    The gate always uses intraday RV and TBPV, including when overnight is
    assigned to jumps. None selects the literal ungated positive-part rule.
    """
    r = returns_array(r)
    o = overnight_array(overnight, r.shape[0])
    if not isinstance(overnight_in, str) or overnight_in not in ('jump', 'continuous'):
        raise ValueError("overnight_in must be 'jump' or 'continuous'")
    if jump_test_alpha is not None:
        jump_test_alpha = scalar(jump_test_alpha, 'jump_test_alpha', positive=True)
        if jump_test_alpha >= 1:
            raise ValueError('jump_test_alpha must be in (0,1) or None')
    rvi = np.sum(r * r, axis=1, dtype=np.float64)
    rv = rvi + o * o
    intraday_b = tbpv(r)
    comparison_b = intraday_b + o * o if overnight_in == 'continuous' else intraday_b
    j = np.maximum(rv - comparison_b, 0.0)
    if jump_test_alpha is not None:
        gamma = (np.pi / 2.0) ** 2 + np.pi - 5.0
        statistic = np.zeros_like(rvi)
        np.divide(rvi - intraday_b, rvi, out=statistic, where=rvi > 0)
        statistic /= np.sqrt(gamma / r.shape[1])
        j = np.where(statistic > ndtri(jump_test_alpha), j, 0.0)
    return JumpSeparation(rv, comparison_b, rv - j, j, j > 0)
