"""Monthly expanding, origin-indexed signals. Only completed targets enter fits.

Registry IDs 1..14 are level, 15..28 log, 29..31 fixed. Model 30
is the registry's trailing RV22 forecast, not an estimated regression.
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from ._m4_validation import dated
from ._validation import integer
from .zoo.registry import MODELS, design_matrix
from .zoo.ols import ols

_REGISTRY = {s.number + (14 if s.form == 'log' else 0): s for s in MODELS.values()}


def _validate(design, target, vix2, models):
    if not isinstance(design, pd.DataFrame) or not design.columns.is_unique:
        raise ValueError('design requires unique columns')
    if not isinstance(target, pd.Series) or not isinstance(vix2, pd.Series):
        raise ValueError('target and vix2 must be Series')
    # Validation is intentionally applied to all rows, including diagnostic futures.
    for obj, name in ((design, 'design'), (target, 'target'), (vix2, 'vix2')):
        dated(obj, name)
        if not obj.index.equals(design.index):
            raise ValueError('signal calendars must match exactly')
    ids = tuple(integer(m, 'model', 1) for m in models)
    if len(ids) != len(set(ids)) or any(m not in _REGISTRY for m in ids) or not ids:
        raise ValueError('unsupported or duplicate models')
    return ids


def _prepare(design, target, m):
    spec = _REGISTRY[m]
    missing = [c for c in spec.regressors if c not in design]
    if missing:
        raise ValueError('missing regressors: ' + ', '.join(missing))
    raw = design.loc[:, list(spec.regressors)].to_numpy(dtype=float)
    valid = np.isfinite(raw).all(axis=1)
    if spec.form == 'log':
        for j, c in enumerate(spec.regressors):
            if c.startswith('j'):
                valid &= raw[:, j] > -1
            elif c == 'vix2' or c.startswith(('c', 'rv')):
                valid &= raw[:, j] > 0
    X = np.full((len(design), len(spec.regressors) + (spec.form != 'fixed')), np.nan)
    pos = np.flatnonzero(valid)
    X[pos] = raw[pos] if spec.form == 'fixed' else design_matrix(spec, design.iloc[pos])
    y = target.to_numpy(dtype=float).copy()
    train = valid & np.isfinite(y)
    if spec.form == 'log':
        train &= y > 0
        y[train] = np.log(y[train])
    return spec, X, y, valid, train


def _fit(spec, X, y, mask, cache):
    xx, yy = np.ascontiguousarray(X[mask]), np.ascontiguousarray(y[mask])
    # Key contains actual complete-case arrays and response conversion settings.
    # Store bytes too, so even a hash collision cannot incorrectly reuse a fit.
    xb, yb = xx.tobytes(), yy.tobytes()
    key = (spec.name, xx.shape, hashlib.blake2b(xb + yb, digest_size=16).digest())
    old = cache.get(key)
    if old is not None and old[0] == xb and old[1] == yb:
        return old[2]
    if spec.form == 'fixed':
        fit = (None, 0.0)
    else:
        beta, _ = ols(xx, yy)
        # M3 default lognormal conversion is sample variance of transformed y.
        s2 = float(np.var(yy, ddof=1)) if spec.form == 'log' and len(yy) > 1 else 0.0
        fit = (beta, s2)
    cache[key] = (xb, yb, fit)
    return fit


def _predict(spec, X, fit):
    if spec.form == 'fixed':
        return X[:, 0].copy() if spec.number in (29, 30) else .5 * X[:, 0] + .5 * X[:, 1]
    beta, s2 = fit
    pred = np.sum(X * beta, axis=1)
    if spec.form == 'log':
        with np.errstate(over='raise', invalid='raise'):
            pred = np.exp(pred + s2 / 2)
    return pred


def _core(design, target, vix2, models, min_obs=756, lag=22, start_day=1,
          full=False, demand=None, cache=None):
    models = _validate(design, target, vix2, models)
    for v, name in ((min_obs, 'min_obs'), (lag, 'lag'), (start_day, 'start_day')):
        integer(v, name, 1)
    if cache is None:
        cache = {}
    n = len(design)
    months = design.index.to_period('M')
    starts = np.flatnonzero(~months.duplicated())
    wanted = np.arange(n) if demand is None else np.asarray(demand, dtype=int)
    out = pd.DataFrame(np.nan, index=design.index[wanted],
                       columns=[c for m in models for c in (f'cv_{m}', f'vp_{m}')], dtype=float)
    for m in models:
        spec, X, y, valid, usable = _prepare(design, target, m)
        cv = np.full(len(wanted), np.nan)
        if full:
            if usable.any():
                fit = _fit(spec, X, y, usable, cache)
                cv = _predict(spec, X[wanted], fit)
        else:
            blocks = np.searchsorted(starts, wanted, side='right') - 1
            # A fit can fail eligibility due to missing labels at a later refit;
            # retain the last successful fit, as in the ordinary block evaluator.
            for b in np.unique(blocks):
                for k in starts[:b+1][::-1]:
                    if k + 1 < start_day:
                        continue
                    mask = usable & (np.arange(n) <= k - lag)
                    if mask.sum() >= min_obs:
                        fit = _fit(spec, X, y, mask, cache)
                        rows = np.flatnonzero(blocks == b)
                        cv[rows] = _predict(spec, X[wanted[rows]], fit)
                        break
        cv[~valid[wanted]] = np.nan
        out[f'cv_{m}'] = cv
        out[f'vp_{m}'] = vix2.to_numpy(dtype=float)[wanted] / 12 - cv
    return out


def realtime_signals(design: pd.DataFrame, target: pd.Series, vix2: pd.Series,
                     models: tuple[int, ...] = (8, 11, 30), min_obs: int = 756,
                     lag: int = 22, *, start_day: int = 1) -> pd.DataFrame:
    return _core(design, target, vix2, models, min_obs, lag, start_day)


def full_sample_signals(design: pd.DataFrame, target: pd.Series, vix2: pd.Series,
                        models: tuple[int, ...] = (8, 11, 30)) -> pd.DataFrame:
    return _core(design, target, vix2, models, full=True)


def signal_table(full: pd.DataFrame, rt: pd.DataFrame, vix2: pd.Series,
                 z_window: int = 756, z_min: int = 252) -> pd.DataFrame:
    integer(z_window, 'z_window', 1)
    integer(z_min, 'z_min', 1)
    if z_min > z_window:
        raise ValueError('z_min exceeds z_window')
    for obj in (full, rt, vix2):
        dated(obj)
        if not obj.index.equals(rt.index):
            raise ValueError('signal calendars must match')
    cols = list(rt.columns)
    if not rt.columns.is_unique or not full.columns.is_unique or list(full.columns) != cols or len(cols) % 2:
        raise ValueError('matching ordered CV/VP pairs required')
    models = []
    for i in range(0, len(cols), 2):
        try:
            m = int(cols[i].removeprefix('cv_'))
        except Exception as exc:
            raise ValueError('invalid signal pair') from exc
        if cols[i:i+2] != [f'cv_{m}', f'vp_{m}']:
            raise ValueError('invalid signal pair')
        models.append(m)
    out = pd.DataFrame({'vix2': vix2}, index=rt.index)
    for m in models:
        for label, obj in (('full', full), ('rt', rt)):
            for var in ('cv', 'vp'):
                out[f'{var}_{label}_{m}'] = obj[f'{var}_{m}']
        v = rt[f'vp_{m}']
        roll = v.rolling(z_window, min_periods=z_min)
        sd = roll.std(ddof=0)
        out[f'z_rt_{m}'] = ((v - roll.mean()) / sd).where(sd > 0)
    out.index.name = 'date'
    return out.astype(float)


def realtime_causality(design: pd.DataFrame, target: pd.Series, vix2: pd.Series,
                       models: tuple[int, ...], seed: int = 0, *,
                       check_dates: pd.DatetimeIndex | None = None,
                       min_obs: int = 756) -> dict[int, float]:
    models = _validate(design, target, vix2, models)
    if check_dates is None:
        positions = np.arange(len(design))
    else:
        if not isinstance(check_dates, pd.DatetimeIndex) or not check_dates.is_unique:
            raise ValueError('check_dates must be unique calendar dates')
        positions = design.index.get_indexer(check_dates)
        if (positions < 0).any():
            raise ValueError('check_dates outside calendar')
        positions.sort()
    cache = {}
    baseline = _core(design, target, vix2, models, min_obs, cache=cache)
    rng = np.random.default_rng(seed)
    original = np.column_stack([design.to_numpy(dtype=float), target.to_numpy(dtype=float), vix2.to_numpy(dtype=float)])
    amplitudes = []
    for col in original.T:
        finite = col[np.isfinite(col)]
        a = max(1., float(np.max(np.abs(finite)))) if len(finite) else 1.
        if a > np.finfo(float).max / 4:
            raise ValueError('future perturbation would overflow')
        amplitudes.append(a)
    maxima = {m: np.nan for m in models}
    for t in positions:
        perturbed = original.copy()
        for j, a in enumerate(amplitudes):
            perturbed[t+1:, j] = a * (2 + rng.random(len(original)-t-1))
        p = pd.DataFrame(perturbed[:, :design.shape[1]], index=design.index, columns=design.columns)
        y = pd.Series(perturbed[:, -2], index=design.index)
        q = pd.Series(perturbed[:, -1], index=design.index)
        rerun = _core(p, y, q, models, min_obs, demand=[t], cache=cache)
        for m in models:
            for var in ('cv', 'vp'):
                c = f'{var}_{m}'
                a, b = baseline[c].iloc[t], rerun[c].iloc[0]
                if np.isfinite(a) != np.isfinite(b):
                    raise RuntimeError(f'causality missingness: {design.index[t]}, model {m}, {var}')
                if var == 'vp' and np.isfinite(a):
                    delta = abs(float(a-b))
                    maxima[m] = max(maxima[m], delta) if np.isfinite(maxima[m]) else delta
    return maxima


def fixed_model_gap(vp_rt: pd.Series, vp_full: pd.Series,
                    last_n: int = 500) -> dict[str, float]:
    integer(last_n, 'last_n', 1)
    for s in (vp_rt, vp_full):
        if not isinstance(s, pd.Series):
            raise ValueError('gap requires Series')
        dated(s)
    if not vp_rt.index.equals(vp_full.index):
        raise ValueError('gap calendars must match')
    a, b = vp_rt.iloc[-last_n:].to_numpy(dtype=float), vp_full.iloc[-last_n:].to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    gap = float(np.mean(np.abs(a[ok]-b[ok]))) if ok.any() else np.nan
    sd = float(np.std(b[ok], ddof=0)) if ok.any() else np.nan
    return dict(mean_abs_gap=gap, full_std=sd, ratio=gap/sd if sd > 0 else np.nan)
