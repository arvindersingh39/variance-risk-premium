"""OLS and overlapping-horizon predictive regressions."""
from typing import Any
import numpy as np
import pandas as pd

def ols_nw(y: np.ndarray, X: np.ndarray, lags: int) -> dict[str, Any]:
    """Return coef[k], cov[k,k], se[k], t[k], adj_r2 float and n int.

    y is finite [n]; X is finite [n,k] with constant first column exactly one.
    Do NOT append another constant. lags is a nonnegative integer. Require
    n>k and full rank (smallest singular value > 1e-12*largest); raise ValueError
    otherwise. QR OLS; unnormalized score cross-products and sandwich, zero
    lag counted once. For j<=min(lags,n-1), weight=1-j/(lags+1), not a truncated
    bandwidth. No small-sample correction. Covariance is symmetrized.
    Clip diagonal roundoff in [-1e-12,0] only; larger negatives raise error.
    SE=0 yields signed infinite t for nonzero beta and NaN for zero beta.
    Constant response gives NaN adj_r2. This low-level API does not drop rows.
    """
    raise NotImplementedError

def run_panels(y: dict[int, pd.Series], vp: dict[int, pd.Series], cv: dict[int, pd.Series], x: pd.Series, models: list[int]) -> pd.DataFrame:
    """Return columns panel,regressor_set,H,term,coef,se,t,adj_R2.

    Require y keys 1,3,12 and models containing 8,11,30; deduplicate/sort models.
    Month-sample every predictor separately with returns.month_end before
    complete-case alignment to each horizon's LHS (already monthly).
    Panel A sets VP_8, VP_11, VP_30, X in that order, with term const then VP
    or X. Panel B sets VP_CV_{m} ascending m, terms const,VP,CV. H ascends
    inside each regressor set. Use lags=max(3,2*H). Samples differ across
    regressions only as required by missing values; report common n internally
    if desired but do not add it to the requested CSV schema. Invalid/singular
    specifications raise ValueError with panel,model,H context.
    """
    raise NotImplementedError

def decompose(y: pd.Series, x: pd.Series, cv: pd.Series, H: int) -> dict[str, float]:
    """Return beta_vp,beta_x,beta_cv,recon,abs_gap on one common monthly sample.

    H in 1,3,12 controls NW lags only. Month-sample x and cv, align jointly
    with y, drop nonfinite rows once, then form vp=x-cv. Fit three intercept
    regressions separately. Use ddof=1 for all three variances. Zero regressor
    variance, n<=2 or rank deficiency raises ValueError. Reconstructed slope
    is (beta_x*var(x)-beta_cv*var(cv))/var(vp). No covariance omission, sample
    changes, or use of realized RV is allowed in this numerical identity.
    """
    raise NotImplementedError
