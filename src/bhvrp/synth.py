"""Seeded constant-volatility intraday synthetic data in percent units."""
from __future__ import annotations
import numpy as np
from ._validation import integer, scalar


def make_intraday_days(n_days: int, n_intraday: int = 78, seed: int = 0, daily_sigma: float = 1.0, jump_mult: float | None = None, overnight_sd: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return dimensionless log prices, overnight percent, IV, signed jumps.

    Draw order is diffusion, optional jump indices and signs, then overnight.
    Every day starts from zero independently of the overnight draw.
    """
    n_days = integer(n_days, 'n_days', 0)
    n_intraday = integer(n_intraday, 'n_intraday', 1)
    seed = integer(seed, 'seed', 0)
    daily_sigma = scalar(daily_sigma, 'daily_sigma')
    overnight_sd = scalar(overnight_sd, 'overnight_sd')
    if jump_mult is not None:
        jump_mult = scalar(jump_mult, 'jump_mult')
    rng = np.random.default_rng(seed)
    returns = rng.standard_normal((n_days, n_intraday))
    returns *= daily_sigma / np.sqrt(n_intraday)
    jumps = np.zeros(n_days, dtype=np.float64)
    if jump_mult is not None:
        indices = rng.integers(0, n_intraday, size=n_days)
        signs = 2 * rng.integers(0, 2, size=n_days) - 1
        jumps = signs * jump_mult * daily_sigma
        returns[np.arange(n_days), indices] += jumps
    overnight = rng.standard_normal(n_days) * overnight_sd
    prices = np.zeros((n_days, n_intraday + 1), dtype=np.float64)
    prices[:, 1:] = np.cumsum(returns, axis=1, dtype=np.float64) / 100.0
    iv = np.full(n_days, daily_sigma * daily_sigma, dtype=np.float64)
    return prices, overnight, iv, jumps
