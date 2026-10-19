"""Independent SVD/observation-pair implementation of Bartlett HAC."""
from typing import Any
import numpy as np
from ._validation import integer, real_array


def ols_nw_reference(y: np.ndarray, X: np.ndarray, lags: int) -> dict[str, Any]:
    y = real_array(y, 'y')
    X = real_array(X, 'X')
    L = integer(lags, 'lags', 0)
    if y.ndim != 1 or X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError('expected y[n], X[n,k]')
    n, k = X.shape
    if k < 1 or n <= k or not np.all(X[:, 0] == 1):
        raise ValueError('require n>k and constant first column')
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    if s[-1] <= 1e-12 * s[0]:
        raise ValueError('rank deficient design')
    coef = Vh.T @ ((U.T @ y) / s)
    bread = (Vh.T / (s * s)) @ Vh
    residual = y - X @ coef
    meat = np.zeros((k, k), dtype=np.float64)
    for i in range(n):
        for j in range(max(0, i - L), min(n, i + L + 1)):
            weight = 1.0 - abs(i - j) / (L + 1.0)
            meat += weight * residual[i] * residual[j] * np.outer(X[i], X[j])
    cov = bread @ meat @ bread
    cov = (cov + cov.T) / 2
    diagonal = np.diag(cov).copy()
    if np.any(diagonal < -1e-12):
        raise ValueError('negative HAC variance')
    np.fill_diagonal(cov, np.maximum(diagonal, 0))
    se = np.sqrt(np.diag(cov))
    with np.errstate(divide='ignore', invalid='ignore'):
        t = coef / se
    total = np.sum((y - y.mean()) ** 2)
    adj = np.nan if np.all(y == y[0]) else 1 - (residual @ residual / (n-k)) / (total / (n-1))
    return dict(coef=coef, cov=cov, se=se, t=t, adj_r2=float(adj), n=n)
