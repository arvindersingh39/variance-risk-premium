"""OLS with unnormalized Bartlett HAC and month-end predictive panels."""
from typing import Any
import numpy as np
import pandas as pd
from ._validation import real_array, integer
from ._m4_validation import horizons, model_ids, complete_frame, monthly_lhs, horizon
from .returns import month_end


def ols_nw(y: np.ndarray, X: np.ndarray, lags: int) -> dict[str, Any]:
    """QR OLS; lag zero once, weights 1-j/(L+1), no finite-sample scaling."""
    y = real_array(y, 'y')
    X = real_array(X, 'X')
    L = integer(lags, 'lags', 0)
    if y.ndim != 1 or X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError('expected y[n], X[n,k]')
    n, k = X.shape
    if k < 1 or n <= k or not np.all(X[:, 0] == 1):
        raise ValueError('require n>k and first column equal to one')
    s = np.linalg.svd(X, compute_uv=False)
    if s[-1] <= 1e-12 * s[0]:
        raise ValueError('rank deficient design')
    Q, R = np.linalg.qr(X, mode='reduced')
    coef = np.linalg.solve(R, Q.T @ y)
    ri = np.linalg.solve(R, np.eye(k))
    bread = ri @ ri.T
    u = y - X @ coef
    g = X * u[:, None]
    meat = g.T @ g
    for j in range(1, min(L, n - 1) + 1):
        a = g[j:].T @ g[:-j]
        meat += (1.0 - j / (L + 1.0)) * (a + a.T)
    cov = bread @ meat @ bread
    cov = (cov + cov.T) / 2.0
    diag = np.diag(cov).copy()
    if np.any(diag < -1e-12):
        raise ValueError('negative HAC variance')
    np.fill_diagonal(cov, np.maximum(diag, 0.0))
    se = np.sqrt(np.diag(cov))
    with np.errstate(divide='ignore', invalid='ignore'):
        t = coef / se
    sst = np.sum((y - y.mean()) ** 2)
    adj = np.nan if np.all(y == y[0]) else 1.0 - (u @ u / (n - k)) / (sst / (n - 1))
    return dict(coef=coef, cov=cov, se=se, t=t, adj_r2=float(adj), n=n)


def run_panels(y: dict[int, pd.Series], vp: dict[int, pd.Series], cv: dict[int, pd.Series], x: pd.Series, models: list[int]) -> pd.DataFrame:
    """Panel A single-premium/X fits and Panel B joint VP/CV fits."""
    ys = horizons(y)
    models = model_ids(models, mandatory=True)
    if any(m not in vp or m not in cv for m in models):
        raise ValueError('missing required VP/CV model')
    v = {m: month_end(vp[m]) for m in models}
    c = {m: month_end(cv[m]) for m in models}
    xm = month_end(x)
    specifications = [('A', f'VP_{m}', ['VP'], [v[m]]) for m in (8, 11, 30)]
    specifications += [('A', 'X', ['X'], [xm])]
    specifications += [('B', f'VP_CV_{m}', ['VP', 'CV'], [v[m], c[m]]) for m in models]
    rows = []
    for panel, label, terms, predictors in specifications:
        for H in (1, 3, 12):
            df = complete_frame(ys[H], *predictors)
            arr = df.to_numpy()
            W = np.column_stack([np.ones(len(df)), arr[:, 1:]])
            try:
                fit = ols_nw(arr[:, 0], W, max(3, 2 * H))
            except ValueError as exc:
                raise ValueError(f'panel={panel}, model/set={label}, H={H}: {exc}') from exc
            for j, term in enumerate(['const'] + terms):
                rows.append(dict(panel=panel, regressor_set=label, H=H, term=term,
                                 coef=fit['coef'][j], se=fit['se'][j], t=fit['t'][j], adj_R2=fit['adj_r2']))
    return pd.DataFrame(rows, columns=['panel', 'regressor_set', 'H', 'term', 'coef', 'se', 't', 'adj_R2'])


def decompose(y: pd.Series, x: pd.Series, cv: pd.Series, H: int) -> dict[str, float]:
    """Covariance identity for three separate slopes on one common sample."""
    H = horizon(H)
    df = complete_frame(monthly_lhs(y), month_end(x), month_end(cv))
    a = df.to_numpy()
    xx, cc = a[:, 1], a[:, 2]
    vv = xx - cc
    slopes = []
    variances = []
    for pred in (vv, xx, cc):
        variance = np.var(pred, ddof=1) if len(pred) > 1 else 0.0
        if variance <= 0:
            raise ValueError('decomposition requires positive predictor variance')
        fit = ols_nw(a[:, 0], np.column_stack([np.ones(len(a)), pred]), max(3, 2 * H))
        slopes.append(float(fit['coef'][1]))
        variances.append(variance)
    bv, bx, bc = slopes
    sv, sx, sc = variances
    recon = float((bx * sx - bc * sc) / sv)
    return dict(beta_vp=bv, beta_x=bx, beta_cv=bc, recon=recon, abs_gap=abs(bv - recon))
