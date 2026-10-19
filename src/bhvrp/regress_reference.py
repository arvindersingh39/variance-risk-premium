"""Independent executable estimator for owner comparisons, not a test harness."""
from typing import Any
import numpy as np

def ols_nw_reference(y: np.ndarray, X: np.ndarray, lags: int) -> dict[str, Any]:
    """Return the same keys/conventions as regress.ols_nw without calling it.

    Implement SVD least-squares and bread via SVD. Independently form meat as
    sum over all ordered observation pairs (i,j) with |i-j|<=lags of
    (1-|i-j|/(lags+1))*u_i*u_j*outer(X_i,X_j), including each diagonal once.
    Use explicit pair iteration, not production score-lag products. Apply the
    same shape, rank, constant, finite-input and zero-SE policies independently.
    No dependency on production covariance code. Output includes cov for
    direct comparison; coefficients, SEs, t and adjusted R2 must agree to
    absolute 1e-10 on well-conditioned owner comparison datasets.
    """
    raise NotImplementedError
