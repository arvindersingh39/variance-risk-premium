"""Estimation and forecasts using the common registry, features and OLS."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .registry import ModelSpec, MODELS, design_matrix
from .features import _columns
from .ols import ols, nw_cov, white_cov


@dataclass(frozen=True)
class FitResult:
    beta: np.ndarray
    se_nw: np.ndarray
    se_white: np.ndarray
    nobs: int
    s2: float
    r2: float


def _se(cov):
    diagonal = np.diag(cov).copy()
    if np.any(diagonal < -1e-12):
        raise FloatingPointError('negative covariance diagonal below roundoff tolerance')
    diagonal[(diagonal < 0) & (diagonal >= -1e-12)] = 0
    return np.sqrt(diagonal)


def fit_model(spec: ModelSpec, feats: pd.DataFrame, est_mask: np.ndarray,
              lognormal_var: str = 'sample') -> FitResult:
    """Fit on selected complete model-specific rows, with NW(44)/HC0 SEs."""
    if spec.form not in ('level', 'log'):
        raise ValueError('fixed models are not estimated')
    if lognormal_var not in ('sample', 'residual'):
        raise ValueError('lognormal_var must be sample or residual')
    mask = np.asarray(est_mask)
    if mask.dtype.kind != 'b' or mask.shape != (len(feats),):
        raise ValueError('est_mask must be positional boolean [len(feats)]')
    # Restrict first: unused rows and unrelated features must not affect fitting.
    selected = feats.iloc[np.flatnonzero(mask)]
    raw = selected.loc[:, [*spec.regressors, 'target']].to_numpy()
    if raw.dtype.kind not in 'biuf':
        raise ValueError('required columns must be real numeric data')
    raw = np.asarray(raw, dtype=np.float64)
    complete = ~np.isnan(raw).any(axis=1)
    selected = selected.iloc[np.flatnonzero(complete)]
    retained = _columns(selected, (*spec.regressors, 'target'))
    X = design_matrix(spec, selected)
    y = retained[:, -1].copy()
    if spec.form == 'log':
        if np.any(y <= 0):
            raise ValueError(f'target: nonpositive log arguments at rows {np.flatnonzero(y <= 0).tolist()}')
        y = np.log(y)
    n, k = X.shape
    if n <= k:
        raise ValueError('inference requires n > k')
    if np.linalg.lstsq(X, y, rcond=None)[2] != k:
        raise ValueError('inference requires full column rank')
    beta, u = ols(X, y)
    ssr = float(u @ u)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = np.nan if np.all(y == y[0]) else 1.0 - ssr / sst
    s2 = float(np.var(y, ddof=1)) if spec.form == 'log' and lognormal_var == 'sample' else ssr / (n-k)
    return FitResult(beta, _se(nw_cov(X, u, lags=44)), _se(white_cov(X, u)),
                     n, s2, float(r2))


def forecast(spec: ModelSpec, fit: FitResult | None,
             feats: pd.DataFrame) -> np.ndarray:
    """Forecast complete predictors only; validate positivity without clipping."""
    raw = _columns(feats, spec.regressors)
    positions = np.flatnonzero(~np.isnan(raw).any(axis=1))
    out = np.full(len(feats), np.nan)
    if spec.form == 'fixed':
        if fit is not None:
            raise ValueError('fixed models require fit=None')
        if spec.number == 29:
            pred = raw[positions, 0].copy()
        elif spec.number == 30:
            pred = raw[positions, 0].copy()
        elif spec.number == 31:
            with np.errstate(over='ignore', invalid='ignore'):
                pred = 0.5 * raw[positions, 0] + 0.5 * raw[positions, 1]
        else:
            raise ValueError('unknown fixed model')
    else:
        if fit is None or np.asarray(fit.beta).shape != (1 + len(spec.regressors),):
            raise ValueError('estimated models require a fit with matching beta shape')
        X = design_matrix(spec, feats.iloc[positions])
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            pred = X @ fit.beta
            if spec.form == 'log':
                pred = np.exp(pred + fit.s2 / 2.0)
    # Owner fix (real data): a level OLS forecast can be non-positive (negative slopes, as the paper
    # notes for VP in crises). Keep it raw, as the paper does; only non-finite values are errors.
    # Log and fixed forecasts must stay positive.
    bad = ~np.isfinite(pred) | ((pred <= 0) & (spec.form != 'level'))
    if np.any(bad):
        raise FloatingPointError(f'{spec.name}: invalid forecasts at rows {positions[bad].tolist()}')
    out[positions] = pred
    return out


def forecast_all(feats: pd.DataFrame, est_mask: np.ndarray,
                 lognormal_var: str = 'sample') -> pd.DataFrame:
    """Fit each estimated model once and forecast in registry order."""
    results = {}
    for name, spec in MODELS.items():
        fit = None if spec.form == 'fixed' else fit_model(spec, feats, est_mask, lognormal_var)
        results[name] = forecast(spec, fit, feats)
    return pd.DataFrame(results, index=feats.index)
