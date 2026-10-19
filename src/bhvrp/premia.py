"""Full-sample monthly-variance forecasts and variance premia; no M3 replacement."""
from typing import TypedDict
import numpy as np
import pandas as pd
from ._validation import integer, real_array
from ._m4_validation import dated, series, model_ids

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
    model = integer(model, 'model', 1)
    b = real_array(coef, 'coef').copy()
    v = real_array(cov, 'cov').copy()
    if not isinstance(design, pd.DataFrame):
        raise ValueError('design must be a DataFrame')
    d = dated(design, 'design')
    if b.ndim != 1 or b.size == 0 or v.shape != (b.size, b.size) or d.shape[1] != b.size:
        raise ValueError('incompatible first-stage dimensions')
    if not d.columns.is_unique:
        raise ValueError('design columns must be unique')
    a = d.to_numpy()
    finite_rows = np.isfinite(a).all(axis=1)
    if not np.any(np.all(a[finite_rows] == 1, axis=0)):
        raise ValueError('design must include a constant column equal to one')
    if not np.allclose(v, v.T, atol=1e-12, rtol=0):
        raise ValueError('cov must be symmetric')
    v = (v + v.T) / 2
    eig, vec = np.linalg.eigh(v)
    if eig.min() < -1e-12 * max(1.0, np.max(np.abs(eig))):
        raise ValueError('cov must be positive semidefinite')
    if np.any(eig < 0):
        v = (vec * np.maximum(eig, 0)) @ vec.T
        v = (v + v.T) / 2
    return FirstStageFit(model=model, coef=b, cov=v, design=d)

def forecasts_from_fits(first_stage: dict[int, FirstStageFit], models: list[int]) -> dict[int, pd.Series]:
    """Return sorted requested full-sample CV series: design.to_numpy() @ coef.

    Validate each fit and matching model id. Names are CV_{model}; dates are
    unchanged. Reuse M3 fits passed by caller, never its out-of-sample forecasts.
    Missing required model raises ValueError. Do not refit or floor predictions.
    """
    result = {}
    for m in model_ids(models):
        if m not in first_stage:
            raise ValueError(f'missing fit for model {m}')
        fit = make_first_stage_fit(**first_stage[m])
        if fit['model'] != m:
            raise ValueError(f'fit model does not match key {m}')
        result[m] = pd.Series(fit['design'].to_numpy() @ fit['coef'],
                              index=fit['design'].index, name=f'CV_{m}')
    return result

def build_vp_cv(vix: pd.Series, cv: dict[int, pd.Series]) -> tuple[dict[int, pd.Series], dict[int, pd.Series]]:
    """Return (VP, CV) dictionaries in ascending model order, monthly %^2.

    VIX is annualized percent. Per model, reindex forecasts to VIX's daily
    calendar, preserving missing values, then VP=VIX**2/12-CV. Return independent
    series copies named VP_{m}, CV_{m}; no flooring or dropna. Negative finite
    VIX is invalid. Validate sorted unique daily indexes; do not interpolate.
    """
    vix = series(vix, 'vix')
    if (vix < 0).any():
        raise ValueError('VIX must be nonnegative')
    x = vix ** 2 / 12.0
    vp_out, cv_out = {}, {}
    for m in model_ids(cv):
        c = series(cv[m], f'CV_{m}').reindex(vix.index).copy()
        c.name = f'CV_{m}'
        cv_out[m] = c
        vp_out[m] = (x - c).rename(f'VP_{m}')
    return vp_out, cv_out
