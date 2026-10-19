"""Full-sample monthly-variance forecasts and variance premia; no M3 replacement."""
from typing import TypedDict
import numpy as np
import pandas as pd

class FirstStageFit(TypedDict):
    """M3 level projection: design [days,k] includes constant in coef order.

    coef [k] predicts RV22 in monthly percent-squared; cov [k,k] is the
    covariance of coef (already scaled as a coefficient covariance, not meat).
    Model identifies the M3 specification; dates are daily predictor dates.
    """
    coef: np.ndarray
    cov: np.ndarray
    design: pd.DataFrame
    model: int

def make_first_stage_fit(model: int, coef: np.ndarray, cov: np.ndarray, design: pd.DataFrame) -> FirstStageFit:
    """Validate and return a fit without re-estimation or changing column order.

    Require finite coefficient/covariance arrays, unique design columns, sorted
    unique naive daily dates, k matching all dimensions and a constant column
    equal to one on all finite rows. Missing regressor rows may remain missing.
    Check covariance symmetry with atol 1e-12 and PSD eigenvalues >=
    -1e-12*max(1, spectral norm). Symmetrize roundoff; clip only negative
    eigenvalues within that bound to zero. Do not add regularization.
    """
    raise NotImplementedError

def forecasts_from_fits(first_stage: dict[int, FirstStageFit], models: list[int]) -> dict[int, pd.Series]:
    """Return sorted requested full-sample CV series: design.to_numpy() @ coef.

    Validate each fit and matching model id. Names are CV_{model}; dates are
    unchanged. Reuse M3 fits passed by caller, never its out-of-sample forecasts.
    Missing required model raises ValueError. Do not refit or floor predictions.
    """
    raise NotImplementedError

def build_vp_cv(vix: pd.Series, cv: dict[int, pd.Series]) -> tuple[dict[int, pd.Series], dict[int, pd.Series]]:
    """Return (VP, CV) dictionaries in ascending model order, monthly %^2.

    VIX is annualized percent. Per model, reindex forecasts to VIX's daily
    calendar, preserving missing values, then VP=VIX**2/12-CV. Return independent
    series copies named VP_{m}, CV_{m}; no flooring or dropna. Negative finite
    VIX is invalid. Validate sorted unique daily indexes; do not interpolate.
    """
    raise NotImplementedError
