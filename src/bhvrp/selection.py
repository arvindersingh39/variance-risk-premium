"""Fixed-parameter selection using the zoo's designs, fits and forecasts.

Prepared feature frames must carry target availability as a `target_endpoint`
column (or an aligned `attrs['target_endpoints']`), or retain the original daily
observation grid in `attrs['original_daily_index']`. Raw M1 daily frames are
converted with build_features, whose target uses the next 22 observations.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm, f as f_distribution
from ._validation import real_array, integer, scalar
from .zoo.features import build_features
from .zoo.registry import MODELS, design_matrix
from .zoo.fit import fit_model, forecast

_EPS = 100.0 * np.finfo(np.float64).eps


def _vector(value, name):
    result = real_array(value, name)
    if result.ndim != 1 or not result.size:
        raise ValueError(f'{name} must be nonempty [n]')
    return result


def _pair(y, f, positive=False, minimum=1):
    y, f = _vector(y, 'y'), _vector(f, 'f')
    if y.shape != f.shape or len(y) < minimum:
        raise ValueError('require aligned arrays with adequate observations')
    if positive and np.any(y <= 0):
        raise ValueError('y must be positive')
    return y, f


def _panel(y, F, minimum=1):
    y = _vector(y, 'y')
    F = real_array(F, 'F')
    if (F.ndim != 2 or F.shape[0] != len(y) or F.shape[1] < 1
            or len(y) < minimum or np.any(y <= 0)):
        raise ValueError('require positive y[n] and finite F[n,m], m>=1')
    return y, F


def loss_metrics(y: np.ndarray, f: np.ndarray) -> dict[str, float]:
    """Level RMSE, MAE and fractional (not percent) MAPE."""
    y, f = _pair(y, f, positive=True)
    e = y - f
    return {'rmse': float(np.sqrt(np.mean(e**2))),
            'mae': float(np.mean(np.abs(e))),
            'mape': float(np.mean(np.abs(e) / y))}


def mz_regression(y: np.ndarray, f: np.ndarray) -> tuple[float, float, float]:
    """Centered OLS y=a+b*f; perfect and constant forecasts handled explicitly."""
    y, f = _pair(y, f, minimum=2)
    if np.array_equal(y, f):
        return 0.0, 1.0, 1.0
    yc, fc = y - y.mean(), f - f.mean()
    b = 0.0 if np.all(f == f[0]) else float((fc @ yc) / (fc @ fc))
    a = float(y.mean() - b * f.mean())
    u = yc - b * fc
    ssr, sst = float(u @ u), float(yc @ yc)
    if np.all(y == y[0]):
        r2 = float(ssr <= _EPS * float(y @ y))
    else:
        r2 = 1.0 - ssr / sst
    return a, b, r2


def newey_west_lrv(d: np.ndarray, lags: int) -> float:
    """Bartlett LRV; denominator n, weights retain lags+1 even for short data.

    Negative roundoff is clipped only within 100 eps times gamma0 plus
    twice the sum of absolute weighted autocovariances.
    """
    d = _vector(d, 'd')
    lags = integer(lags, 'lags', 0)
    z = d - d.mean()
    # Exact constants have zero variance, even when their mean rounds.
    if np.all(d == d[0]):
        return 0.0
    g0 = float(z @ z) / len(z)
    result, scale = g0, g0
    for j in range(1, min(lags, len(z)-1) + 1):
        term = 2.0 * (1.0 - j / (lags + 1.0)) * float(z[j:] @ z[:-j]) / len(z)
        result += term
        scale += abs(term)
    if result < 0:
        if result < -_EPS * scale:
            raise ValueError('negative LRV beyond roundoff')
        result = 0.0
    return float(result)


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 44) -> tuple[float, float]:
    """Normal two-sided DM, with zero-variance differentials handled explicitly."""
    a, b = _pair(loss_a, loss_b)
    lags = integer(lags, 'lags', 0)
    d = a - b
    lrv = newey_west_lrv(d, lags)
    mean = float(d.mean())
    if lrv == 0:
        return (0.0, 1.0) if mean == 0 else (float(np.copysign(np.inf, mean)), 0.0)
    stat = float(mean / np.sqrt(lrv / len(d)))
    return stat, float(2.0 * norm.sf(abs(stat)))


def dm_vs_best(y: np.ndarray, F: np.ndarray, criterion: str, lags: int = 44) -> np.ndarray:
    """DM p-values against the first minimum-mean-loss forecast column."""
    y, F = _panel(y, F)
    lags = integer(lags, 'lags', 0)
    e = y[:, None] - F
    if criterion == 'rmse':
        losses = e**2
    elif criterion == 'mae':
        losses = np.abs(e)
    elif criterion == 'mape':
        losses = np.abs(e) / y[:, None]
    else:
        raise ValueError('criterion must be rmse, mae or mape')
    best = int(np.argmin(losses.mean(axis=0)))
    return np.array([dm_test(losses[:, i], losses[:, best], lags)[1]
                     for i in range(F.shape[1])], dtype=np.float64)


def chow_test(y: np.ndarray, X: np.ndarray, n1: int) -> tuple[float, float]:
    """Classical Chow with explicit SSR and full-rank checks on all designs.

    Clip negative SSR difference only within 100 eps*max(SSR_p,SSR1+SSR2).
    Unrestricted SSR is treated as zero only when exactly zero.
    """
    y = _vector(y, 'y')
    X = real_array(X, 'X')
    n1 = integer(n1, 'n1', 1)
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[1] < 1 or n1 >= len(y):
        raise ValueError('invalid Chow dimensions or split')
    n, k = X.shape
    if n - 2*k <= 0:
        raise ValueError('Chow requires n-2k>0')
    def ssr(x, z):
        beta, _, rank, _ = np.linalg.lstsq(x, z, rcond=None)
        if rank != k:
            raise ValueError('rank-deficient Chow design')
        u = z - x @ beta
        return float(u @ u)
    pooled = ssr(X, y)
    unrestricted = ssr(X[:n1], y[:n1]) + ssr(X[n1:], y[n1:])
    delta = pooled - unrestricted
    tol = _EPS * max(pooled, unrestricted)
    if delta < -tol:
        raise ValueError('negative Chow SSR difference beyond roundoff')
    delta = max(delta, 0.0)
    if unrestricted == 0:
        return (0.0, 1.0) if delta <= tol else (float('inf'), 0.0)
    stat = (delta / k) / (unrestricted / (n - 2*k))
    return float(stat), float(f_distribution.sf(stat, k, n - 2*k))


def select_models(y_oos: np.ndarray, F_oos: np.ndarray, insample_rmse: np.ndarray, chow_p: np.ndarray, dm_lags: int = 44, dm_alpha: float = 0.10, chow_alpha: float = 0.10, r2_tol: float = 0.05) -> pd.DataFrame:
    """Metrics, inference, literal bold/stability selection and survivor ranks."""
    y, F = _panel(y_oos, F_oos, minimum=2)
    m = F.shape[1]
    dm_lags = integer(dm_lags, 'dm_lags', 0)
    dm_alpha, chow_alpha = scalar(dm_alpha, 'dm_alpha'), scalar(chow_alpha, 'chow_alpha')
    r2_tol = scalar(r2_tol, 'r2_tol')
    if max(dm_alpha, chow_alpha) > 1:
        raise ValueError('alphas must be in [0,1]')
    ins = _vector(insample_rmse, 'insample_rmse')
    cp = np.asarray(chow_p, dtype=np.float64)
    if ins.shape != (m,) or np.any(ins < 0) or cp.shape != (m,):
        raise ValueError('invalid model-level inputs')
    if np.any(~np.isnan(cp) & (~np.isfinite(cp) | (cp < 0) | (cp > 1))):
        raise ValueError('Chow p must be in [0,1] or NaN')
    metrics = [loss_metrics(y, F[:, i]) for i in range(m)]
    df = pd.DataFrame(index=pd.Index(range(1, m+1), name='model_id'))
    df['rmse_in'] = ins
    criteria = ('rmse', 'mae', 'mape')
    for c in criteria:
        df[c] = [mtr[c] for mtr in metrics]
    df['mz_r2'] = [mz_regression(y, F[:, i])[2] for i in range(m)]
    for c in criteria:
        df['dm_p_' + c] = dm_vs_best(y, F, c, dm_lags)
    for c in criteria:
        df['bold_' + c] = df['dm_p_' + c] >= dm_alpha
    df['bold_r2'] = df.mz_r2 >= df.mz_r2.max() - r2_tol
    df['n_bold'] = df[['bold_' + c for c in criteria] + ['bold_r2']].sum(axis=1)
    df['chow_p'] = cp
    df['stable'] = np.isnan(cp) | (cp >= chow_alpha)
    values = [df[c].to_numpy() for c in criteria] + [-df.mz_r2.to_numpy()]
    df['avg_rank'] = np.mean([rankdata(v, method='average') for v in values], axis=0)
    winners = [int(np.argmin(v)) for v in values]
    centered = F - F.mean(axis=0)
    norms = np.sqrt(np.sum(centered**2, axis=0))
    constant = np.all(F == F[0, :], axis=0)
    correlations = []
    for i in range(m):
        cs = []
        for w in winners:
            if i == w:
                cs.append(1.0)
            elif constant[i] or constant[w]:
                cs.append(np.nan)
            else:
                cs.append(float(np.clip(centered[:, i] @ centered[:, w] / (norms[i]*norms[w]), -1, 1)))
        correlations.append(float(np.mean(cs)))
    df['avg_corr_winners'] = correlations
    df['survivor'] = (df.n_bold >= 3) & df.stable
    survivors = sorted(df.index[df.survivor].tolist(), key=lambda i: (df.at[i, 'avg_rank'], i))
    df['winner'] = pd.array([pd.NA]*m, dtype='Int64')
    for rank, i in enumerate(survivors, 1):
        df.at[i, 'winner'] = rank
    df.attrs['survivors'] = survivors
    return df


def _availability(data, feats, built):
    """Recover actual last-constituent dates, never shifting filtered origins."""
    if 'target_endpoint' in data.columns:
        endpoints = pd.Series(pd.to_datetime(data['target_endpoint']), index=data.index)
    elif 'target_endpoints' in data.attrs:
        raw = data.attrs['target_endpoints']
        if isinstance(raw, pd.Series):
            if not raw.index.equals(data.index):
                raise ValueError('target_endpoints must be aligned to data.index')
            endpoints = pd.to_datetime(raw).copy()
        else:
            if len(raw) != len(data):
                raise ValueError('target_endpoints must have one entry per origin')
            endpoints = pd.Series(pd.to_datetime(raw), index=data.index)
    else:
        if built:
            grid = data.index
        elif 'original_daily_index' in data.attrs:
            grid = pd.DatetimeIndex(data.attrs['original_daily_index'])
        else:
            raise ValueError('target availability unavailable: prepared features require '
                             'target_endpoint, target_endpoints or original_daily_index provenance')
        if grid.hasnans or not grid.is_unique or not grid.is_monotonic_increasing:
            raise ValueError('original daily observation grid must be chronological and unique')
        locations = grid.get_indexer(data.index)
        if np.any(locations < 0):
            raise ValueError('origins absent from original daily observation grid')
        # target_rv22/build_features use precisely D[j+1] through D[j+22].
        endpoints = pd.Series(pd.NaT, index=data.index, dtype=grid.dtype)
        valid = locations + 22 < len(grid)
        endpoints.iloc[np.flatnonzero(valid)] = grid[locations[valid] + 22]
    known = feats['target'].notna()
    if endpoints[known].isna().any():
        raise ValueError('missing last-constituent date for an observed target')
    if np.any(endpoints[known].array <= data.index[known]):
        raise ValueError('forward target endpoint must be after its origin')
    return endpoints


def _valid_design_rows(spec, feats):
    """Ask the registry about log domains without replicating its transforms.

    Usually one vectorized call suffices. Bisect invalid batches so a domain
    failure excludes only the offending origins from the common sample.
    """
    if len(feats) == 0:
        return np.zeros(0, dtype=bool)
    try:
        X = design_matrix(spec, feats)
        return np.isfinite(X).all(axis=1)
    except ValueError:
        if len(feats) == 1:
            return np.zeros(1, dtype=bool)
        mid = len(feats)//2
        return np.concatenate((_valid_design_rows(spec, feats.iloc[:mid]),
                               _valid_design_rows(spec, feats.iloc[mid:])))


def run_split(data: pd.DataFrame, split_frac: float = 0.75, eom_estimation: bool = False) -> pd.DataFrame:
    """Fit once on label-available training rows; freeze every fitted quantity.

    EOM is the last origin per month in the full common usable sample, not
    the last eligible origin after label purging. In-sample loss and Chow n1
    use precisely these fitted rows. All OOS days remain in Chow segment 2.
    """
    split_frac = scalar(split_frac, 'split_frac', positive=True)
    if split_frac >= 1:
        raise ValueError('split_frac must be strictly between zero and one')
    if not isinstance(eom_estimation, (bool, np.bool_)):
        raise ValueError('eom_estimation must be boolean')
    if (not isinstance(data, pd.DataFrame) or not isinstance(data.index, pd.DatetimeIndex)
            or data.index.hasnans or not data.index.is_unique
            or not data.index.is_monotonic_increasing or not data.columns.is_unique):
        raise ValueError('require a unique chronological DatetimeIndex and unique columns')
    for c in data.columns:
        if c == 'target_endpoint':
            continue
        raw = data[c].to_numpy()
        if raw.dtype.kind not in 'biuf':
            raise ValueError(f'{c}: source must be real numeric data')
        if np.any(np.isinf(np.asarray(raw, dtype=np.float64))):
            raise ValueError(f'{c}: infinite source data')
    required_features = {'target'} | {r for spec in MODELS.values() for r in spec.regressors}
    built = not required_features.issubset(data.columns) and all(
        c in data.columns for c in ('RV', 'C', 'J', 'ret', 'VIX'))
    feats = build_features(data) if built else data.copy()
    if built and np.isinf(feats.to_numpy(dtype=np.float64)).any():
        raise ValueError('feature construction produced infinite values')
    if 'target' not in feats:
        raise ValueError('prepared features require target')
    endpoints = _availability(data, feats, built)
    # Owner fix: provenance attrs (e.g. a DatetimeIndex) have been read; drop them so slicing and
    # pd.concat do not compare array-valued attrs (pandas raises on the ambiguous truth value).
    feats = feats.copy()
    feats.attrs = {}
    numbered = {}
    for spec in MODELS.values():
        model_id = spec.number + (14 if spec.form == 'log' else 0)
        if model_id in numbered:
            raise ValueError('duplicate registry model id')
        numbered[model_id] = spec
    if sorted(numbered) != list(range(1, 32)):
        raise ValueError('run_split requires registry ids 1..31')
    valid = np.isfinite(feats['target'].to_numpy(dtype=np.float64)) & (feats['target'].to_numpy() > 0)
    for model_id, spec in sorted(numbered.items()):
        try:
            raw = feats.loc[:, list(spec.regressors)].to_numpy(dtype=np.float64)
            complete = np.isfinite(raw).all(axis=1)
            if spec.form != 'fixed':
                pos = np.flatnonzero(complete)
                complete[pos] &= _valid_design_rows(spec, feats.iloc[pos])
            valid &= complete
        except (ValueError, KeyError) as exc:
            raise ValueError(f'model {model_id} ({spec.name}): {exc}') from exc
    usable = feats.iloc[np.flatnonzero(valid)].copy()
    available = endpoints.iloc[np.flatnonzero(valid)]
    n = len(usable)
    s = int(np.floor(split_frac*n))
    if s < 1 or n-s < 2:
        raise ValueError('split requires training rows and at least two OOS rows')
    first_oos = usable.index[s]
    eligible = np.asarray(available.iloc[:s] <= first_oos)
    purged_count = int(s - eligible.sum())
    fit_positions = np.flatnonzero(eligible)
    if eom_estimation:
        months = usable.index.tz_localize(None).to_period('M')
        month_ends = ~months.duplicated(keep='last')
        fit_positions = fit_positions[month_ends[fit_positions]]
    if not len(fit_positions):
        raise ValueError('no eligible fitted rows')
    train = usable.iloc[fit_positions]
    oos = usable.iloc[s:]
    stacked = pd.concat((train, oos))
    n1 = len(train)
    est_mask = np.arange(len(stacked)) < n1
    y_train = train['target'].to_numpy(dtype=np.float64)
    y_oos = oos['target'].to_numpy(dtype=np.float64)
    predictions, in_rmse, chow_p = [], [], []
    for model_id, spec in sorted(numbered.items()):
        try:
            fitted = None if spec.form == 'fixed' else fit_model(spec, stacked, est_mask)
            pred = forecast(spec, fitted, stacked)
            in_rmse.append(loss_metrics(y_train, pred[:n1])['rmse'])
            predictions.append(pred[n1:])
            if spec.form == 'fixed':
                chow_p.append(np.nan)
            else:
                X = design_matrix(spec, stacked)
                response = stacked['target'].to_numpy(dtype=np.float64)
                if spec.form == 'log':
                    response = np.log(response)
                chow_p.append(chow_test(response, X, n1)[1])
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError(f'model {model_id} ({spec.name}): {exc}') from exc
    result = select_models(y_oos, np.column_stack(predictions), np.array(in_rmse), np.array(chow_p))
    result.attrs.update({
        'split_frac': float(split_frac), 'eom_estimation': bool(eom_estimation),
        'usable_count': n, 'candidate_count': s, 'purged_count': purged_count,
        'eligible_count': int(eligible.sum()), 'fitted_count': n1, 'oos_count': len(oos),
        'eom_excluded_count': int(eligible.sum())-n1,
        'candidate_date_range': (str(usable.index[0]), str(usable.index[s-1])),
        'training_date_range': (str(train.index[0]), str(train.index[-1])),
        'oos_date_range': (str(oos.index[0]), str(oos.index[-1])),
        'first_oos_origin': str(first_oos),
        'latest_fitted_target_endpoint': str(available.iloc[fit_positions].max()),
        'availability_convention': 'Origins are at daily close; target_rv22 covers D[j+1]..D[j+22], '
            'unless explicit endpoint provenance is supplied. Training labels must be completely '
            'observable at first OOS close T: endpoint<=T. Unfinished labels are purged; OOS is unchanged.',
        'eom_convention': 'Month ends are last observations per month of full usable U, before purging; '
            'no partial boundary month is promoted. With EOM enabled, fits, level in-sample RMSE '
            'and Chow n1 use only eligible month-end training rows. Forecasts and Chow segment two '
            'use all OOS days.',
    })
    return result


def write_selection_csvs(data: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write full-precision tables with pandas comment-readable metadata."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for frac, eom, filename in (
        (.75, False, 'selection_split75.csv'),
        (.65, False, 'selection_split65.csv'),
        (.85, False, 'selection_split85.csv'),
        (.75, True, 'selection_split75_eom.csv'),
    ):
        print(f'Selecting models: split={frac:g}, EOM={eom}', flush=True)
        table = run_split(data, frac, eom)
        path = out_dir / filename
        with path.open('w', encoding='utf-8', newline='') as stream:
            for key, value in table.attrs.items():
                stream.write(f'# {key}: {value}\n')
            table.to_csv(stream, index=True, na_rep='', float_format='%.17g')
        paths.append(path)
    return paths
