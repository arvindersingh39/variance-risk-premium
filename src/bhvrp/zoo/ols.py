"""OLS and unnormalized-sum HC0/Bartlett HAC, with independent loops."""
import numpy as np


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return beta [k] and residuals y-X@beta [n] using lstsq rcond=None.

    Require finite float-convertible X[n,k],y[n], n,k>0. Rank deficiency
    is permitted here (minimum-norm answer), unlike covariance routines.
    No intercept is automatically added; never modify inputs.
    """
    raise NotImplementedError


def nw_cov(X: np.ndarray, u: np.ndarray, lags: int = 44) -> np.ndarray:
    """Return symmetric Bartlett HAC covariance [k,k], vectorized over t.

    q=X*u[:,None]; S=q.T@q plus weighted lag cross-products and transposes.
    B=solve(X.T@X,I); return B@S@B, symmetrized. No division by n and no
    finite-sample adjustment. Weights are 1-l/(lags+1), even if lags>=n;
    sum only l<=min(lags,n-1). Reject negative/noninteger lags (incl bool),
    nonfinite/malformed arrays, or rank-deficient X (default lstsq cutoff).
    """
    raise NotImplementedError


def white_cov(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return symmetric HC0 [k,k]: B@(sum x_t*x_t.T*u_t**2)@B.

    Same validation and inverse convention as nw_cov; no small-sample
    correction or normalization. Equivalent mathematically to HAC lag 0.
    """
    raise NotImplementedError


def nw_cov_loop(X: np.ndarray, u: np.ndarray, lags: int = 44) -> np.ndarray:
    """Return NW covariance using explicit observation/lag outer-product sums.

    Match nw_cov validation, lag weights and unnormalized sandwich exactly.
    Independently accumulate zero-lag and lagged terms, without calling
    nw_cov or white_cov, for a textbook numerical comparison.
    """
    raise NotImplementedError


def white_cov_loop(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return HC0 via an explicit sum of u[t]**2*outer(X[t],X[t]).

    Independently implement the sum, not by calling vectorized routines.
    Match white_cov validation, full-rank inverse and symmetrization.
    """
    raise NotImplementedError
