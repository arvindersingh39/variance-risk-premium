"""Seeded positive daily HAR simulation and horizon-specific projections."""
import numpy as np


def simulate_har(n_days: int, coefs: dict[str, float], seed: int) -> np.ndarray:
    """Return positive float64 daily variances [n_days] after 500 burn-in days.

    coefs has exactly c,bd,bw,bm: c>0, nonnegative slopes with sum<1.
    Require finite values and positive integer n_days (not bool).
    Initialize 22 lags at (c+0.09)/(1-bd-bw-bm). With default_rng(seed),
    draw gamma(shape=4,scale=1,size=n_days+500) once, chronological order;
    innovations are 0.01+0.02*draw. Recurse with unscaled lag means,
    discard first 500 generated observations (not the initial 22 values).
    Innovation mean is 0.09, variance 0.0016; hence fitted one-step
    intercept truth is c+0.09, not c. Burn-in approximates stationarity.
    """
    raise NotImplementedError


def har_regress(rv: np.ndarray, horizon: int) -> np.ndarray:
    """Return OLS [const,daily,weekly,monthly] for horizon 1 or 22.

    Require positive finite 1-D rv, horizon in {1,22} and enough data for
    n>4 full-rank design. Dates t=21 through len(rv)-horizon-1 inclusive.
    X=[1,rv[t],mean(rv[t-4:t+1]),mean(rv[t-21:t+1])]. Target is
    sum(rv[t+1:t+horizon+1]); do NOT annualize or multiply by 22/horizon.
    Reuse .ols.ols; deterministic with no random draws here.
    """
    raise NotImplementedError


def population_projection(coefs: dict[str, float], seed: int) -> np.ndarray:
    """Return [4] horizon-22 coefficients from 1,000,000 simulated days.

    Call simulate_har(1_000_000,coefs,seed) and har_regress(...,22).
    This is an empirical population approximation, not generating daily
    coefficients; no cache or alternative seed/draws may change results.
    """
    raise NotImplementedError
