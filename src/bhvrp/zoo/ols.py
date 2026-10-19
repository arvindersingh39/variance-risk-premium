"""OLS and unnormalized-sum HC0/Bartlett HAC, with independent loops."""
import numpy as np
from .._validation import real_array, integer


def _inputs(X, y):
    X = real_array(X, 'X')
    y = real_array(y, 'response/residual')
    if X.ndim != 2 or min(X.shape) < 1 or y.shape != (X.shape[0],):
        raise ValueError('require nonempty X[n,k] and response/residual[n]')
    return X, y


def _bread(X, u):
    X, u = _inputs(X, u)
    if np.linalg.lstsq(X, u, rcond=None)[2] != X.shape[1]:
        raise ValueError('covariance requires full-column-rank X')
    B = np.linalg.solve(X.T @ X, np.eye(X.shape[1]))
    return X, u, B


def _sandwich(B, S):
    cov = B @ S @ B
    return (cov + cov.T) * 0.5


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-norm least squares; no implicit intercept."""
    X, y = _inputs(X, y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return beta, y - X @ beta


def nw_cov(X: np.ndarray, u: np.ndarray, lags: int = 44) -> np.ndarray:
    """Bartlett HAC: raw sums, no n normalization or small-sample correction."""
    lags = integer(lags, 'lags', 0)
    X, u, B = _bread(X, u)
    q = X * u[:, None]
    S = q.T @ q
    for lag in range(1, min(lags, len(u) - 1) + 1):
        cross = q[lag:].T @ q[:-lag]
        S += (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    return _sandwich(B, S)


def white_cov(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    """HC0 sandwich with no degrees-of-freedom correction."""
    X, u, B = _bread(X, u)
    q = X * u[:, None]
    return _sandwich(B, q.T @ q)


def nw_cov_loop(X: np.ndarray, u: np.ndarray, lags: int = 44) -> np.ndarray:
    """Independent textbook sums over observations and lag pairs."""
    lags = integer(lags, 'lags', 0)
    X, u, B = _bread(X, u)
    S = np.zeros((X.shape[1], X.shape[1]))
    for t in range(len(u)):
        S += u[t] ** 2 * np.outer(X[t], X[t])
    for lag in range(1, min(lags, len(u) - 1) + 1):
        cross = np.zeros_like(S)
        for t in range(lag, len(u)):
            cross += np.outer(X[t] * u[t], X[t-lag] * u[t-lag])
        S += (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    return _sandwich(B, S)


def white_cov_loop(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Independent HC0 sum over observations."""
    X, u, B = _bread(X, u)
    S = np.zeros((X.shape[1], X.shape[1]))
    for t in range(len(u)):
        S += u[t] ** 2 * np.outer(X[t], X[t])
    return _sandwich(B, S)
