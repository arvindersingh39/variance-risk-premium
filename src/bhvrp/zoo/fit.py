"""Estimation and forecasts using the common registry, features and OLS."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .registry import ModelSpec


@dataclass(frozen=True)
class FitResult:
    """OLS fit; coefficient/SE arrays [k] follow design_matrix ordering.

    nobs is the complete selected sample size. s2 is log sample variance
    or log residual variance for log models, residual variance for levels.
    r2 uses the fitted response scale (log scale for log models).
    """
    beta: np.ndarray
    se_nw: np.ndarray
    se_white: np.ndarray
    nobs: int
    s2: float
    r2: float


def fit_model(spec: ModelSpec, feats: pd.DataFrame, est_mask: np.ndarray,
              lognormal_var: str = 'sample') -> FitResult:
    """Return OLS result on selected complete model-specific rows.

    Reuse registry.design_matrix and ols module. Require positional boolean
    mask [len(feats)] with no missing values, mode sample or residual,
    estimated spec, n>k and full rank. Select mask and drop missing raw
    predictors/target BEFORE checking log domains or transformations.
    Do not require unrelated feature columns to be complete. Log target
    must be positive; all retained required data must be finite.
    SEs use NW lags=44 and HC0 without adjustment. Clip covariance diagonal
    roundoff in [-1e-12,0] only when taking sqrt; raise for lower values.
    For log mode sample s2=var(log(target),ddof=1); residual mode uses
    SSR/(n-k). Levels always store SSR/(n-k). Constant y gives r2=NaN.
    Fixed models raise ValueError and must never be passed by forecast_all.
    """
    raise NotImplementedError


def forecast(spec: ModelSpec, fit: FitResult | None,
             feats: pd.DataFrame) -> np.ndarray:
    """Return [T] level forecasts in monthly percent squared, row-aligned.

    Estimated models require fit with matching k; fixed models require
    fit=None and bypass estimation/design_matrix. Missing model-specific
    predictors yield NaN; target and unrelated predictors are ignored.
    Complete rows use raw X@beta or exp(X@beta+fit.s2/2). Fixed outputs
    use direct vix2, rv22, or 0.5*vix2+0.5*rv22 for exact equality.
    Apply log domain validation to complete predictor rows.

    For ALL forms, validate every computed complete-row forecast before
    returning: values must be finite and strictly >0. Otherwise raise
    FloatingPointError identifying spec.name and offending positional rows.
    This rejects negative/zero level and fixed forecasts, overflow/NaNs,
    and zero from exponential underflow; positive subnormals are valid.
    Use a local NumPy errstate if needed to evaluate and then validate
    exponential overflow/underflow explicitly, independently of global
    warning settings. Never clip, floor, replace invalid values by NaN,
    or return a partial result. Only missing predictors justify NaNs.
    """
    raise NotImplementedError


def forecast_all(feats: pd.DataFrame, est_mask: np.ndarray,
                 lognormal_var: str = 'sample') -> pd.DataFrame:
    """Return same-index [T,31] forecasts, columns in MODELS insertion order.

    Call fit_model once per estimated spec, forecast with that result, and
    forecast fixed specs with None. Retain warm-up NaNs and forecasts on
    final rows with unavailable targets. Propagate fitting/domain errors
    and any invalid-forecast FloatingPointError; never return a partial
    table or suppress a nonpositive/nonfinite complete-row prediction.
    """
    raise NotImplementedError
