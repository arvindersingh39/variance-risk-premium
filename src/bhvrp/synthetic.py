"""Deterministic algebraic M4 fixture, not an economic calibration."""
import numpy as np
import pandas as pd
from ._validation import integer


def make_m4_dataset(seed: int, n_months: int) -> dict[str, pd.Series]:
    """Generate the specified null-space-noise fixture with fixed draw order."""
    N = integer(n_months, 'n_months', 36)
    months = pd.period_range('2000-01', periods=N, freq='M')
    dates = pd.bdate_range(months[0].start_time, months[-1].end_time.normalize())
    s = dates.to_period('M').asi8 - months[0].ordinal
    D = len(dates)
    rng = np.random.default_rng(seed)
    U = rng.uniform(-1.0, 1.0, size=N)
    z = rng.standard_normal(size=N)
    xi = rng.standard_normal(size=D)
    delta = 12.0 / (N - 1)
    p = -4.0 + np.arange(N, dtype=np.float64) * delta
    c = 25.0 + 0.2 * p + 2.0 * U
    A = np.zeros((N - 3, N), dtype=np.float64)
    t = np.arange(N - 3)
    for j in (1, 2, 3):
        A[t, t + j] = 1.0 / 3.0
    B = np.column_stack([np.ones(N - 3), p[:-3], c[:-3]])
    C = B.T @ A
    _, sigma, Vh = np.linalg.svd(C, full_matrices=False)
    Vr = Vh[sigma > 1e-12 * sigma[0]]
    eta = 0.01 * (z - Vr.T @ (Vr @ z))
    e = 0.5 * (p - 2.0 * delta) + eta
    r = 0.2 + e / 12.0
    counts = np.bincount(s, minlength=N)
    values = dict(vix=np.sqrt(12.0 * (p[s] + c[s])), rv=c[s] + 0.01 * xi,
                  cv_8=c[s], cv_11=c[s], cv_30=c[s],
                  tbill=np.full(D, 2.4), logret=r[s] / counts[s])
    return {key: pd.Series(value.copy(), index=dates.copy(), name=key, dtype=np.float64)
            for key, value in values.items()}
