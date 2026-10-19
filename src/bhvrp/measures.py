"""Within-day realized measures in percent squared.

Jumps are significant jumps (owner decision, bh-1 M1): the Corsi, Pirino & Reno (2010) C-Tz
test on intraday returns, with the threshold tripower correction, at alpha = 0.999. The
paper's literal rule J = max(RV - TBPV, 0) remains available with jump_test_alpha=None.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import gamma as gamma_fn, gammaincc, log_ndtr, ndtri

from ._validation import (real_array, integer, scalar, returns_array,
                          overnight_array)


@dataclass(frozen=True)
class JumpSeparation:
    """Daily components. tbpv and tripower are intraday; jump_flag marks a significant
    intraday jump (or J_intra > 0 under the literal rule); z is the C-Tz statistic."""
    rv: np.ndarray
    tbpv: np.ndarray
    c: np.ndarray
    j: np.ndarray
    jump_flag: np.ndarray
    tripower: np.ndarray
    z: np.ndarray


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


def _z_power(day: np.ndarray, threshold: np.ndarray, power: float, c: float) -> np.ndarray:
    """|r|^power inside the threshold; beyond it, the Gaussian expectation of |r|^power given
    r^2 > threshold (Corsi, Pirino & Reno 2010): theta^(p/2) 2^(p/2) Gamma((p+1)/2, c^2/2)
    / (c^p sqrt(pi) 2 (1 - Phi(c))), with the upper incomplete gamma."""
    upper = gamma_fn((power + 1.0) / 2.0) * gammaincc((power + 1.0) / 2.0, c * c / 2.0)
    scale = 2.0 ** (power / 2.0) * upper / (c ** power * np.sqrt(np.pi) * 2.0 * np.exp(log_ndtr(-c)))
    z = np.abs(day) ** power
    outlier = day * day > threshold
    z[outlier] = threshold[outlier] ** (power / 2.0) * scale
    return z


def threshold_power_variations(r: np.ndarray, c: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Intraday C-TBPV and C-TriPV per day (threshold c^2 times the local variance).

    C-TBPV = (pi/2) sum Z1(r_j) Z1(r_{j-1}); C-TriPV = M mu_{4/3}^{-3} sum of three
    consecutive Z_{4/3}, with mu_{4/3} = 2^{2/3} Gamma(7/6) / Gamma(1/2). Under constant
    Gaussian volatility C-TriPV / C-TBPV^2 is close to 1.
    """
    r = returns_array(r)
    c = scalar(c, 'c', positive=True)
    m = r.shape[1]
    mu43 = 2.0 ** (2.0 / 3.0) * gamma_fn(7.0 / 6.0) / gamma_fn(0.5)
    bipower = np.empty(r.shape[0], dtype=np.float64)
    tripower = np.zeros(r.shape[0], dtype=np.float64)
    for t, day in enumerate(r):
        threshold = (c * c) * local_variance(day)
        z1 = _z_power(day, threshold, 1.0, c)
        bipower[t] = (np.pi / 2.0) * np.sum(z1[1:] * z1[:-1])
        if m >= 3:
            z43 = _z_power(day, threshold, 4.0 / 3.0, c)
            tripower[t] = m * mu43 ** -3 * np.sum(z43[2:] * z43[1:-1] * z43[:-2])
    return bipower, tripower


def tbpv(r: np.ndarray, c: float = 3.0) -> np.ndarray:
    """Intraday threshold bipower variation (C-TBPV), without finite-sample scaling."""
    return threshold_power_variations(r, c)[0]


def separate_jumps(r: np.ndarray, overnight: np.ndarray | None = None, overnight_in: str = 'jump', jump_test_alpha: float | None = 0.999) -> JumpSeparation:
    """Split RV into nonnegative jumps J and continuous variance C = RV - J.

    Intraday jump: J_intra = max(RV_intra - C-TBPV, 0), kept only when the C-Tz statistic
    exceeds the alpha quantile of N(0,1) (None: always kept, the paper's literal rule).
    C-Tz = M^(1/2) (RV_intra - C-TBPV) / RV_intra / sqrt(theta max(1, C-TriPV / C-TBPV^2)),
    theta = pi^2/4 + pi - 5. Overnight variance o^2 is added to J when overnight_in='jump'
    (the paper's placement, whatever the test says) and to C when 'continuous'. With
    jump_test_alpha=None the rule is the paper's: J = max(RV - TBPV, 0) ('jump') or
    max(RV - (TBPV + o^2), 0) ('continuous').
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
    bipower, tripower = threshold_power_variations(r)
    j_intra = np.maximum(rvi - bipower, 0.0)
    theta = (np.pi / 2.0) ** 2 + np.pi - 5.0
    ratio = np.ones_like(rvi)
    np.divide(tripower, bipower * bipower, out=ratio, where=bipower > 0)
    relative = np.zeros_like(rvi)
    np.divide(rvi - bipower, rvi, out=relative, where=rvi > 0)
    z = np.sqrt(r.shape[1]) * relative / np.sqrt(theta * np.maximum(1.0, ratio))
    if jump_test_alpha is None:
        # The paper's literal rule J = max(RV - TBPV, 0), with RV including o^2 when it goes
        # to the jump part (so a day with RV_intra < TBPV keeps only part of o^2 in J).
        j = np.maximum(rv - bipower, 0.0) if overnight_in == 'jump' else j_intra
    else:
        j_intra = np.where(z > ndtri(jump_test_alpha), j_intra, 0.0)
        j = j_intra + (o * o if overnight_in == 'jump' else 0.0)
    return JumpSeparation(rv, bipower, rv - j, j, j_intra > 0, tripower, z)
