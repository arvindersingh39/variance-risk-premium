"""Composition of the existing measures, registry, selection and return APIs."""
from __future__ import annotations


def run_study(bars: str, vix: str, tbill: str | None, out: str,
              seed: int = 0, *, min_obs: int = 756, z_window: int = 756,
              z_min: int = 252) -> dict[str, str]:
    """Owner fix: bars may be parquet; tbill may be None (zero rate: raw, not excess, returns);
    min_obs (usable days before the first real-time fit), z_window and z_min are settable."""
    import importlib
    import importlib.util
    from pathlib import Path
    from time import perf_counter
    import platform
    import numpy as np
    import pandas as pd
    from . import io
    # Resolve required public scientific entry points before reading large inputs.
    required = {
        'bhvrp.measures': ['separate_jumps'],
        'bhvrp.zoo.features': ['build_features'],
        'bhvrp.zoo.fit': ['forecast_all', 'fit_model'],
        'bhvrp.selection': ['run_split'],
        'bhvrp.regress': ['run_panels', 'decompose'],
        'bhvrp.returns': ['build_lhs'],
        'bhvrp.premia': ['build_vp_cv', 'make_first_stage_fit'],
        'bhvrp.descriptives': ['descriptives'],
        'bhvrp.robustness': ['parameter_uncertainty'],
    }
    dependencies = {}
    for module, names in required.items():
        try:
            mod = importlib.import_module(module)
        except ImportError as exc:
            raise RuntimeError(f'missing dependency {module}.{names[0]}') from exc
        for name in names:
            if not callable(getattr(mod, name, None)):
                raise RuntimeError(f'missing dependency {module}.{name}')
            dependencies[name] = getattr(mod, name)
    from .zoo.registry import MODELS, design_matrix
    from .zoo.ols import nw_cov
    from .realtime import (realtime_signals, full_sample_signals, signal_table,
                           realtime_causality, fixed_model_gap)
    from .report import render_report
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    artifacts, tables, summaries, schemas, timings = {}, {}, {}, {}, {}
    all_start = perf_counter()
    def stage(name):
        print(name, flush=True)
        return perf_counter()
    def finish(name, start):
        timings[name] = perf_counter()-start
    def table(name, frame):
        path = str(root/(name+'.csv'))
        io.write_table(frame, path)
        artifacts[name] = path
        tables[name] = frame
        f = frame
        if not (isinstance(f.index, pd.RangeIndex) and f.index.equals(pd.RangeIndex(len(f))) and f.index.name is None):
            f = f.copy()
            f.index.name = f.index.name or ('date' if isinstance(f.index, pd.DatetimeIndex) else 'index')
            f = f.reset_index()
        schemas[name] = {str(c): ('string' if f[c].dtype == object else str(f[c].dtype)) for c in f}
        if frame.attrs:
            summaries[name] = frame.attrs.copy()
    def summary(name, obj):
        path = str(root/(name+'.json'))
        io.write_json(obj, path)
        artifacts[name] = path
    s = stage('loaders')
    bars5 = io.load_bars(bars)
    daily = io.daily_frame(bars5)
    if daily.empty:
        raise ValueError('study requires session data')
    vix_s = io.load_vix(vix, daily.index)
    bill = io.load_tbill(tbill, daily.index)
    sample = tuple(daily.index[[0, -1]].strftime('%Y-%m-%d'))
    finish('loaders', s)
    s = stage('daily_measures')
    # Batch sessions of equal size: the M2 implementation itself never crosses
    # a session boundary. Including first-open ensures 78 increments, not 77.
    dates = bars5.index.tz_localize(None).normalize()
    codes, unique = pd.factorize(dates, sort=False)
    sizes = np.bincount(codes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    RV, C, J, TBPV, Z = [np.empty(len(daily)) for _ in range(5)]
    overnight = daily['ret_co'].fillna(0.).to_numpy()
    op = bars5['open'].to_numpy()
    cp = bars5['close'].to_numpy()
    for size in np.unique(sizes):
        rows = np.flatnonzero(sizes == size)
        positions = starts[rows, None] + np.arange(size)
        closes = cp[positions]
        previous = np.column_stack([op[starts[rows]], closes[:, :-1]])
        returns = 100*np.log(closes/previous)
        measures = dependencies['separate_jumps'](returns, overnight[rows])
        for dest, src in ((RV, measures.rv), (C, measures.c), (J, measures.j),
                          (TBPV, measures.tbpv), (Z, measures.z)):
            dest[rows] = src
    daily['RV'], daily['C'], daily['J'] = RV, C, J
    daily['TBPV'], daily['jump_z'] = TBPV, Z
    daily['ret'], daily['VIX'], daily['tbill'] = daily['ret_cc'], vix_s, bill
    table('daily_measures', daily)
    features = dependencies['build_features'](daily)
    features.attrs['original_daily_index'] = daily.index
    table('features', features)
    # DatetimeIndex provenance belongs in selection inputs, not JSON attrs.
    summaries.pop('features', None)
    finish('daily_measures', s)
    s = stage('zoo_and_selection')
    zoo_full = dependencies['forecast_all'](features, np.ones(len(features), dtype=bool))
    table('zoo_full', zoo_full)
    selections = {}
    for fraction, eom, name in ((.75, False, 'selection_split75'), (.65, False, 'selection_split65'),
                                (.85, False, 'selection_split85'), (.75, True, 'selection_split75_eom')):
        selections[name] = dependencies['run_split'](features, fraction, eom)
        table(name, selections[name])
    winners = selections['selection_split75'].attrs['survivors']
    models = tuple(sorted(set([8, 11, 30] + winners)))
    finish('zoo_and_selection', s)
    s = stage('premia_and_predictability')
    full_selected = full_sample_signals(features, features['target'], vix_s**2, models)
    cv_input = {m: full_selected[f'cv_{m}'] for m in models}
    vp, cv = dependencies['build_vp_cv'](vix_s, cv_input)
    table('descriptives', dependencies['descriptives'](vp, cv))
    lhs = {H: dependencies['build_lhs'](daily['ret_cc'], bill, H, frequency='daily',
                                       tbill_units='annualized_percent') for H in (1, 3, 12)}
    for H, y in lhs.items():
        table(f'return_target_{H}', y.to_frame())
    table('predictability_panels', dependencies['run_panels'](lhs, vp, cv, vix_s**2/12, list(models)))
    decomposition = []
    for m in models:
        for H in (1, 3, 12):
            decomposition.append(dict(model=m, H=H, **dependencies['decompose'](lhs[H], vix_s**2/12, cv[m], H)))
    table('decomposition', pd.DataFrame(decomposition))
    # The existing M4 uncertainty API explicitly accepts linear level projections.
    # Lognormal zoo fits cannot be misrepresented as linear FirstStageFits.
    first_stage = {}
    for m in models:
        if m > 14 and m != 30:
            continue
        spec = MODELS['m30' if m == 30 else f'level_{m}']
        if m == 30:
            X = np.column_stack([np.ones(len(features)), features['rv22']])
            beta, cov = np.array([0., 1.]), np.zeros((2, 2))
        else:
            fit = dependencies['fit_model'](spec, features, np.ones(len(features), dtype=bool))
            X = design_matrix(spec, features)
            mask = np.isfinite(X).all(axis=1) & features['target'].notna().to_numpy()
            beta = fit.beta
            residuals = features['target'].to_numpy()[mask] - X[mask] @ beta
            cov = nw_cov(X[mask], residuals, 44)
        design = pd.DataFrame(X, index=features.index, columns=['const'] + list(spec.regressors))
        first_stage[m] = dependencies['make_first_stage_fit'](m, beta, cov, design)
    table('parameter_uncertainty', dependencies['parameter_uncertainty'](first_stage, lhs, vix_s, seed=seed))
    finish('premia_and_predictability', s)
    s = stage('realtime')
    full = full_sample_signals(features, features['target'], vix_s**2)
    rt = realtime_signals(features, features['target'], vix_s**2, min_obs=min_obs)
    signals = signal_table(full, rt, vix_s**2, z_window=z_window, z_min=z_min)
    table('full_signals', full)
    table('realtime_signals', rt)
    table('signal_table', signals)
    finish('realtime', s)
    s = stage('diagnostics')
    rt1000 = realtime_signals(features, features['target'], vix_s**2, min_obs=min_obs, start_day=1000)
    table('realtime_start1000', rt1000)
    gaps = {}
    for setting, source in (('default', rt), ('start_day_1000', rt1000)):
        gaps[setting] = {}
        for m in (8, 11):
            a, b = source[f'vp_{m}'], full[f'vp_{m}']
            gaps[setting][str(m)] = dict(**fixed_model_gap(a, b), comparable_count=int((a.iloc[-500:].notna() & b.iloc[-500:].notna()).sum()))
    causality = realtime_causality(features, features['target'], vix_s**2, (8, 11, 30), seed, min_obs=min_obs)
    summary('realtime_diagnostics', dict(causality={str(k): v for k, v in causality.items()},
            check_date_count=len(features), seed=seed, causality_tolerance=1e-12,
            gaps=gaps, gap_threshold=.1, gap_window=500,
            settings=dict(min_obs=min_obs, lag=22, start_day=1, additional_start_day=1000)))
    finish('diagnostics', s)
    s = stage('figures')
    script = Path(__file__).resolve().parents[2]/'figures'/'study_figures.py'
    if not script.exists():
        raise RuntimeError('missing dependency figures/study_figures.py.render_figures')
    module_spec = importlib.util.spec_from_file_location('study_figures', script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    artifacts.update(module.render_figures(signals, str(root)))
    finish('figures', s)
    summary('stage_summaries', summaries)
    metadata = dict(seed=seed, sample=sample, timings=timings,
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
                    registry_ids=list(range(1, 32)), selected_ids=list(models),
                    uncertainty_ids=list(first_stage), schemas=schemas,
                    signal_controls=dict(models=[8, 11, 30], min_obs=min_obs, lag=22, start_day=1,
                                         z_window=z_window, z_min=z_min, additional_start_day=1000),
                    tbill='supplied' if tbill is not None else 'not supplied: zero rate, so return regressions use raw returns',
                    inputs=dict(bars=str(bars), vix=str(vix), tbill=None if tbill is None else str(tbill)),
                    units=dict(returns='percent', vix='annualized percent', vix2='annualized percent squared',
                               cv='monthly percent squared', vp='monthly percent squared'),
                    comparison_mode='published comparison' if sample == ('1990-01-02', '2010-10-01') else 'computed only',
                    artifacts=artifacts.copy())
    summary('metadata', metadata)
    s = stage('report')
    render_report(tables, sample, str(root/'report.md'))
    artifacts['report'] = str(root/'report.md')
    finish('report', s)
    timings['total'] = perf_counter()-all_start
    metadata['artifacts'] = artifacts.copy()
    summary('metadata', metadata)
    return artifacts
