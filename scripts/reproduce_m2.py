"""Independent, unrounded numerical evidence for the existing bhvrp APIs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bhvrp import synth, measures
from bhvrp.zoo.features import (build_features, horizon_aggregates,
                                neg_return_aggregate, target_rv22)
from bhvrp.zoo.registry import MODELS, design_matrix
from bhvrp.zoo.ols import ols, nw_cov, white_cov
from bhvrp.zoo.fit import fit_model, forecast
from bhvrp.zoo.har_sim import simulate_har, har_regress


def _reference_inputs(X, resid):
    X = np.asarray(X, dtype=np.float64)
    resid = np.asarray(resid, dtype=np.float64)
    if (X.ndim != 2 or X.shape[1] < 1 or X.shape[0] <= X.shape[1]
            or resid.shape != (X.shape[0],)):
        raise ValueError('require X[n,k], residual[n], n > k >= 1')
    if not np.isfinite(X).all() or not np.isfinite(resid).all():
        raise ValueError('design and residuals must be finite')
    if np.linalg.lstsq(X, resid, rcond=None)[2] != X.shape[1]:
        raise ValueError('design must have full column rank')
    return X, resid, np.linalg.solve(X.T @ X, np.eye(X.shape[1]))


def loop_nw(X: np.ndarray, resid: np.ndarray, lags: int = 44) -> np.ndarray:
    """Explicit unnormalized Bartlett sandwich, without small-sample correction."""
    X, resid, A = _reference_inputs(X, resid)
    if (isinstance(lags, (bool, np.bool_)) or not isinstance(lags, (int, np.integer))
            or not 0 <= lags < len(resid)):
        raise ValueError('lags must be an integer in [0,n-1]')
    S = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    for t in range(len(resid)):
        S += resid[t] ** 2 * np.outer(X[t], X[t])
    for lag in range(1, lags + 1):
        for t in range(lag, len(resid)):
            S += ((1.0 - lag / (lags + 1.0)) * resid[t] * resid[t-lag]
                  * (np.outer(X[t], X[t-lag]) + np.outer(X[t-lag], X[t])))
    return A @ S @ A


def loop_hc0(X: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """Independent explicit White HC0 reference."""
    X, resid, A = _reference_inputs(X, resid)
    S = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    for t in range(len(resid)):
        S += resid[t] ** 2 * np.outer(X[t], X[t])
    return A @ S @ A


def _spec(model_id):
    if isinstance(model_id, (bool, np.bool_)) or not isinstance(model_id, (int, np.integer)):
        raise ValueError('model_id must be an integer 1..31')
    if not 1 <= model_id <= 31:
        raise ValueError('model_id must be in 1..31 (registry insertion order)')
    return list(MODELS.values())[model_id - 1]


def _magnitude(daily):
    returns = daily['ret'].to_numpy(dtype=np.float64)
    if not np.isfinite(returns).all():
        raise ValueError('return probes require finite untouched returns')
    total = np.float64(0)
    for value in returns:
        total += abs(value)
    M = 2.0 * (1.0 + total)
    if not np.isfinite(M):
        raise ValueError('return replacement magnitude overflowed')
    return M


def _probe_values(spec, daily, t):
    features = build_features(daily).iloc[[t]]
    if spec.form == 'fixed':
        values = features.loc[:, list(spec.regressors)].to_numpy(dtype=np.float64)
    else:
        values = design_matrix(spec, features)
    if not np.isfinite(values).all():
        raise ValueError(f'{spec.name}: nonfinite regressor at probe origin {t}')
    return values


def regressor_offset(model_id: int, data: object, t_idx: int) -> int:
    """Probe all consumed daily channels on independent, untouched copies."""
    spec = _spec(model_id)
    if not isinstance(data, pd.DataFrame):
        raise ValueError('data must be daily DataFrame with RV,C,J,ret,VIX')
    if (isinstance(t_idx, (bool, np.bool_)) or not isinstance(t_idx, (int, np.integer))
            or t_idx < 60 or t_idx + 30 >= len(data)):
        raise ValueError('origin must have the full [-60,30] probe window')
    baseline = _probe_values(spec, data, t_idx)
    M = _magnitude(data)
    channels = set()
    for name in spec.regressors:
        if name == 'vix2':
            channels.add('VIX')
        elif name.startswith('rv'):
            channels.add('RV')
        elif name.startswith('c'):
            channels.add('C')
        elif name.startswith('j'):
            channels.add('J')
        elif name.startswith('r'):
            channels.add('ret')
        else:
            raise ValueError(f'unknown regressor channel: {name}')
    changed = []
    for k in range(-60, 31):
        for channel in sorted(channels):
            col = data.columns.get_loc(channel)
            value = float(data.iloc[t_idx+k, col])
            if not np.isfinite(value) or (channel != 'ret' and value < 0):
                raise ValueError(f'invalid probe input {channel} at {t_idx+k}')
            replacements = (-M, M) if channel == 'ret' else (
                (1.25 * value, 1.75 * value) if value > 0 else (1.0, 2.0))
            for replacement in replacements:
                copy = data.copy(deep=True)
                copy.iloc[t_idx+k, col] = replacement
                if np.any(_probe_values(spec, copy, t_idx) != baseline):
                    changed.append(k)
    return max(changed) if changed else 0


def hand_fixture() -> tuple[dict[str, np.ndarray], dict[tuple[str, int], float]]:
    """Literal 22-day fixture: aggregates are (22/h) times trailing sums."""
    fixture = {
        'C': np.array([1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.]),
        'J': np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,1.]),
        'RV': np.array([1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,2.]),
        'r': np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.])}
    hand = {('C', 1): 22., ('C', 5): 22., ('C', 22): 22.,
            ('J', 1): 22., ('J', 5): 4.4, ('J', 22): 1.,
            ('r_minus', 1): 0., ('r_minus', 5): 0., ('r_minus', 22): 0.}
    return fixture, hand


def _json(path, value):
    nonfinite = []
    def clean(obj, location='root'):
        if isinstance(obj, dict):
            return {key: clean(val, location + '.' + key) for key, val in obj.items()}
        if isinstance(obj, (list, tuple, np.ndarray)):
            return [clean(val, f'{location}[{i}]') for i, val in enumerate(obj)]
        if isinstance(obj, (float, np.floating)):
            if not np.isfinite(obj):
                nonfinite.append(location)
                return None
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj
    result = clean(value)
    result['nonfinite_values'] = {'count': len(nonfinite), 'paths': nonfinite,
                                 'reason': 'nonfinite numerical result' if nonfinite else None}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def _csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def _market(seed):
    # The installed M1 exposes primitives, not make_market. Do not invent a
    # replacement synthetic law: fail explicitly when that required API is absent.
    if not hasattr(synth, 'make_market'):
        raise RuntimeError('M6 requires bhvrp.synth.make_market(5000, seed), but installed '
                           'M1 only supplies make_intraday_days. A market API (including '
                           'its VIX convention) is required; no proxy VIX is fabricated.')
    market = synth.make_market(5000, seed)
    if isinstance(market, pd.DataFrame) and all(
            col in market for col in ('RV', 'C', 'J', 'ret', 'VIX')):
        return market
    raise RuntimeError('make_market must expose daily RV,C,J,ret,VIX; adapt its documented '
                       'raw-data interface with measures before running this entry point')


def _bounds(mask):
    indices = np.flatnonzero(mask)
    return {'nobs': len(indices), 'origin_first': int(indices[0]),
            'origin_last': int(indices[-1]), 'target_first_day': int(indices[0]+1),
            'target_last_day': int(indices[-1]+22)}


def _estimator_evidence(out):
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((5000, 4))
    u = rng.standard_normal(5000)
    X = np.column_stack((np.ones(5000), Z))
    generating = np.array([1., .5, -.25, .2, .1])
    y = X @ generating + (.5 + .25 * np.abs(Z[:, 0])) * u
    beta, resid = ols(X, y)
    nw, hc = nw_cov(X, resid, lags=44), white_cov(X, resid)
    nw_ref, hc_ref = loop_nw(X, resid), loop_hc0(X, resid)
    values = {
        'n': 5000, 'seed': 0, 'generating_coefficients': generating,
        'lags': 44, 'Bartlett': '1-lag/45, lag=1,...,44',
        'convention': 'raw sums; no division by n; no small-sample correction',
        'ols_coefficient_max_abs_diff': _maxdiff(beta, np.linalg.lstsq(X, y, rcond=None)[0]),
        'nw_standard_error_max_abs_diff': _maxdiff(np.sqrt(np.diag(nw)), np.sqrt(np.diag(nw_ref))),
        'hc0_standard_error_max_abs_diff': _maxdiff(np.sqrt(np.diag(hc)), np.sqrt(np.diag(hc_ref))),
        'nw_covariance_max_abs_diff': _maxdiff(nw, nw_ref),
        'hc0_covariance_max_abs_diff': _maxdiff(hc, hc_ref),
        'tolerances': {'ols_coefficient_max_abs_diff': 1e-10,
                       'nw_standard_error_max_abs_diff': 1e-10,
                       'hc0_standard_error_max_abs_diff': 1e-10}}
    _json(out / 'm2_estimators.json', values)
    differences = [values[key] for key in values['tolerances']]
    print(f'm2_estimators.json: max coefficient/SE discrepancy={max(differences)!r}, '
          f'tolerance=1e-10, failures={sum(not np.isfinite(v) or v > 1e-10 for v in differences)}, '
          f'nonfinite={sum(not np.isfinite(v) for v in differences)}')


def _har_evidence(out, seed):
    # Stable parameters documented in bhvrp.zoo.demo.run; no search/tuning.
    coefs = dict(c=.2, bd=.15, bw=.2, bm=.15)
    # n = len(rv)-horizon-21 in har_regress. Reuse the initial portion
    # for precisely 5000 one-day rows, without a second random draw.
    rv = simulate_har(1_000_000 + 22 + 21, coefs, seed)
    estimated = har_regress(rv[:5000 + 1 + 21], 1)
    projection = har_regress(rv, 22)
    generating = np.array([coefs[k] for k in ('c', 'bd', 'bw', 'bm')])
    aligned = generating.copy()
    aligned[0] += .09
    differences = np.abs(estimated - aligned)
    # This installed package provides only an empirical population_projection,
    # not a generating-to-horizon coefficient map. It is not legitimate to
    # multiply by 22 or invert the empirical projection to invent that map.
    unavailable = ('bhvrp.zoo.har_sim defines no map from one-day HAR parameters '
                   'to 22-day projection coefficients or inverse. Its '
                   'population_projection is itself an empirical million-day '
                   'regression, not a parameter transformation. No unlike-space '
                   'comparison is made.')
    evidence = {
        'seed': seed, 'generator': 'bhvrp.zoo.har_sim.simulate_har',
        'generator_parameters': coefs, 'burn_in_generated_days': 500,
        'initial_lags': 22, 'innovations': '0.01 + 0.02*Gamma(shape=4, scale=1)',
        'innovation_mean': .09, 'units': 'daily percent squared',
        'regressors': ['constant', 'RV_t', 'mean(RV[t-4:t+1])', 'mean(RV[t-21:t+1])'],
        'generating_names': ['c', 'bd', 'bw', 'bm'],
        'generating_coefficients': generating,
        'estimated_1day_coefficients': estimated,
        'population_22day_sum_coefficients': projection,
        'nobs_1day': 5000, 'nobs_population': 1_000_000,
        'retained_simulation_days': len(rv),
        'one_day_mapping': 'b_1=(c+E[innovation],bd,bw,bm); E[innovation]=0.01+0.02*4=0.09',
        'one_day_mapping_direction': 'generating parameters -> one-day regression coefficients',
        'one_day_aligned_generating': aligned, 'one_day_aligned_estimated': estimated,
        'one_day_abs_differences': differences,
        'one_day_max_abs_diff': float(np.max(differences)),
        'population_aligned_coefficients': None,
        'population_abs_differences': None, 'population_max_abs_diff': None,
        'population_mapping_status': 'unavailable', 'population_mapping_reason': unavailable,
        'tolerance': .05}
    _json(out / 'm2_har.json', evidence)
    print(f'm2_har.json: one-day max discrepancy={np.max(differences)!r}, tolerance=0.05, '
          f'failures={np.count_nonzero(~np.isfinite(differences) | (differences > .05))}, '
          f'nonfinite={np.count_nonzero(~np.isfinite(differences))}; '
          '22-day alignment unavailable (no package map)')


def _forecast_evidence(out, daily, features, seed):
    t = np.arange(len(daily))
    complete = np.isfinite(features.to_numpy()).all(axis=1)
    train = (t + 22 < 3000) & complete
    test = (t >= 3000) & (t + 22 < 5000) & complete
    if not train.any() or not test.any():
        raise ValueError('no complete common training/test origins')
    targets = features['target'].to_numpy()[train]
    positives = targets[targets > 0]
    if not len(positives):
        raise ValueError('no positive training target for required level floor')
    floor = float(np.min(positives))
    selected = features.iloc[np.flatnonzero(test)]
    predictions, fits, level_counts = {}, {}, {}
    for name, spec in MODELS.items():
        fit = None if spec.form == 'fixed' else fit_model(spec, features, train, lognormal_var='sample')
        if spec.form == 'level':
            # forecast() rejects nonpositive levels rather than exposing a floor.
            # Its exposed design and fitted beta provide the exact pre-floor value.
            pred = design_matrix(spec, selected) @ fit.beta
            level_counts[name] = int(np.count_nonzero(pred <= 0))
            pred[pred <= 0] = floor
        else:
            try:
                pred = forecast(spec, fit, selected)
            except FloatingPointError:
                # The API refuses nonfinite/nonpositive log forecasts. Retain
                # the exposed prediction arithmetic for explicit failure evidence.
                # Fixed models have no exp transform; their structural errors
                # should propagate rather than be replaced by invented values.
                if spec.form != 'log':
                    raise
                with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                    pred = np.exp(design_matrix(spec, selected) @ fit.beta + fit.s2 / 2.0)
        predictions[name] = pred
        if fit is not None:
            fits[name] = {'nobs': fit.nobs, 's2': fit.s2}
    all_pred = np.column_stack(list(predictions.values()))
    vix = daily['VIX'].to_numpy(dtype=np.float64)[test]
    ref29 = vix ** 2 / 12.0
    ref30 = horizon_aggregates(daily['RV'].to_numpy(dtype=np.float64), 22)[test]
    ref31 = 0.5 * ref29 + 0.5 * ref30
    fixed_diff = {f'model{number}_max_abs_diff': _maxdiff(predictions[f'm{number}'], ref)
                  for number, ref in ((29, ref29), (30, ref30), (31, ref31))}
    nonfinite = int(np.count_nonzero(~np.isfinite(all_pred)))
    values = {
        'seed': seed, 'n_days': 5000, 's2_mode': 'sample', 's2_sample_ddof': 1,
        's2_definition': 'variance of log target on estimation rows, not residual variance',
        'split_index': 3000, 'split_fraction': .6,
        'estimation': _bounds(train), 'holdout': _bounds(test),
        'origin_target_rule': 'train: t+22<3000; test: t>=3000 and t+22<5000; complete common features',
        'positive_input_violations': {
            channel: {'nonpositive': int(np.count_nonzero(daily[channel].to_numpy() <= 0)),
                      'nonfinite': int(np.count_nonzero(~np.isfinite(daily[channel].to_numpy())))}
            for channel in ('VIX', 'RV')},
        'n_level_predictions_le_zero_before_floor': sum(level_counts.values()),
        'level_nonpositive_counts_by_model': level_counts, 'floor': floor,
        'floor_rule': 'only estimated level forecasts <=0 replaced by min positive training target',
        'fixed_models_floored': False, 'log_models_floored': False,
        'fits': fits, 'nonfinite_forecast_count': nonfinite,
        'nonpositive_forecast_count_after_floor': int(np.count_nonzero(all_pred <= 0)),
        'min_forecast_all_31': float(np.min(all_pred)),
        **fixed_diff, 'benchmark_tolerance': 0.0,
        'model31_reference_order': '0.5*model29 + 0.5*model30'}
    _json(out / 'm2_forecasts.json', values)
    failures = sum(not np.isfinite(v) or v != 0 for v in fixed_diff.values())
    failures += int(nonfinite > 0 or not np.isfinite(np.min(all_pred)) or np.min(all_pred) <= 0)
    print(f'm2_forecasts.json: minimum={np.min(all_pred)!r}, '
          f'fixed max discrepancy={max(fixed_diff.values())!r}, tolerance=0, '
          f'failures={failures}, nonfinite={nonfinite}')


def _aggregate_evidence(out, daily):
    fixture, hand = hand_fixture()
    normalization = '(22/h)*complete trailing sum; returns aggregated before negative part'
    rows = []
    for (quantity, h), value in hand.items():
        computed = float((neg_return_aggregate(fixture['r'], h) if quantity == 'r_minus'
                          else horizon_aggregates(fixture[quantity], h))[-1])
        rows.append(dict(quantity=quantity, h=h, computed=computed, hand=value,
                         abs_diff=abs(computed-value), tolerance=1e-12,
                         normalization=normalization))
    fixture_diff = max(row['abs_diff'] for row in rows)
    decomposition = float(np.max(np.abs((daily['C'] + daily['J'] - daily['RV']).to_numpy())))
    for label, value in [('fixture_max_abs_diff', fixture_diff),
                         ('seeded_C_plus_J_minus_RV_max_abs_diff', decomposition)]:
        rows.append(dict(quantity=label, h='', computed=value, hand='', abs_diff=value,
                         tolerance=1e-12, normalization=normalization))
    _csv(out / 'm2_aggregates.csv', rows)
    differences = [row['abs_diff'] for row in rows]
    print(f'm2_aggregates.csv: fixture max={fixture_diff!r}, decomposition max={decomposition!r}, '
          f'tolerance=1e-12, failures={sum(not np.isfinite(v) or v > 1e-12 for v in differences)}, '
          f'nonfinite={sum(not np.isfinite(v) for v in differences)}')


def main(out_dir: str = 'results/m2', seed: int = 0) -> None:
    """Write independent evidence; structural missing package APIs raise explicitly."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily = _market(seed)
    if len(daily) != 5000:
        raise ValueError('make_market must return exactly 5000 daily rows')
    features = build_features(daily)
    rv = daily['RV'].to_numpy(dtype=np.float64)
    target = target_rv22(rv)
    direct = np.empty(len(rv) - 22, dtype=np.float64)
    for t in range(len(direct)):
        total = np.float64(0)
        for j in range(1, 23):
            total += rv[t+j]
        direct[t] = total
    identity = _maxdiff(target[:-22], direct)
    origins = np.linspace(60, 4969, 20, dtype=int)
    M = _magnitude(daily)
    rows = []
    for model_id, spec in enumerate(MODELS.values(), start=1):
        offsets = [regressor_offset(model_id, daily, int(t)) for t in origins]
        rows.append(dict(
            id=model_id, name=spec.name, form='none' if spec.form == 'fixed' else spec.form,
            regressors=';'.join(spec.regressors), max_regressor_offset=max(offsets),
            offset_window_min=-60, offset_window_max=30,
            sampled_origins=';'.join(map(str, origins)),
            perturbation_rule='independent deep copies per channel/day/probe; positive x:1.25x,1.75x; '
                              'zero:1,2; ret: REPLACE by -M,+M; M=2*(1+sequential sum(abs(ret)))',
            return_probe_magnitude=M,
            negative_return_convention='min((22/h)*trailing_sum(ret,h),0): aggregate then clip',
            finite_window_caveat='empirical [-60,30] test is not proof of absence of longer-range leaks',
            id_convention='1..14 level;15..28 log (paper numbers 1..14);29..31 fixed',
            rv22_identity_max_abs_diff=identity, rv22_identity_tolerance=1e-12,
            offset_tolerance=0, seed=seed))
    _csv(out / 'm2_registry.csv', rows)
    violations = sum(row['max_regressor_offset'] > 0 for row in rows)
    print(f'm2_registry.csv: rows=31, max offset={max(row["max_regressor_offset"] for row in rows)}, '
          f'RV22 identity max={identity!r}, tolerance=1e-12, '
          f'failures={violations + int(not np.isfinite(identity) or identity > 1e-12)}, '
          f'nonfinite={int(not np.isfinite(identity))}')
    _estimator_evidence(out)
    _har_evidence(out, seed)
    _forecast_evidence(out, daily, features, seed)
    _aggregate_evidence(out, daily)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default='results/m2')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    main(args.out_dir, args.seed)
