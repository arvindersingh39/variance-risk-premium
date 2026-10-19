"""Deterministic constant-volatility intraday synthetic data."""
from __future__ import annotations
import numpy as np


def make_intraday_days(n_days: int, n_intraday: int = 78, seed: int = 0, daily_sigma: float = 1.0, jump_mult: float | None = None, overnight_sd: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (log_price, overnight, IV_true, jump_true).

    Shapes: [N,M+1], [N], [N], [N]. All float64. log_price is dimensionless;
    overnight and signed jump_true are percent; IV_true is daily percent squared.
    Each day starts at log_price zero; overnight does not alter that initial value.
    N>=0, M>=1 and seed>=0 must be non-bool integers. daily_sigma and
    overnight_sd are finite nonnegative, as is jump_mult when not None.
    Invalid input raises ValueError.

    Use exactly rng=np.random.default_rng(seed). First draw standard_normal((N,M))
    and scale by daily_sigma/sqrt(M). If jump_mult is not None, next draw
    integers(0,M,size=N), then integers(0,2,size=N) mapped 0:-1 and 1:+1;
    add sign*jump_mult*daily_sigma at each day's chosen return index. These draws
    occur even for jump_mult=0. With None use zero jumps and no index/sign draws.
    Finally draw standard_normal(N) and scale by overnight_sd, even if zero.
    Prepend a zero column to the rowwise cumulative sum of returns divided by 100.
    IV_true is a constant array daily_sigma**2; jump_true is the signed injection,
    not its square and not diffusion plus jump. Empty N returns correctly shaped
    empty arrays. No global random state is touched.
    """
    raise NotImplementedError
