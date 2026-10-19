"""Additive stationary synthetic facade; existing synthetic APIs are preserved."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from ._validation import integer, scalar
from .io import write_table


def make_market(n_days: int, seed: int, out_dir: str | None = None,
                **plants: object) -> dict[str, object]:
    n_days = integer(n_days, 'n_days', 1)
    stationary = plants.pop('stationary', False)
    if not isinstance(stationary, bool):
        raise ValueError('stationary must be boolean')
    if not stationary:
        from . import synth
        generator = getattr(synth, 'make_market', None)
        if generator is None:
            raise RuntimeError('missing dependency bhvrp.synth.make_market for established plants')
        return generator(n_days, seed, out_dir=out_dir, **plants)
    start = plants.pop('start', '1990-01-02')
    minutes = integer(plants.pop('bar_minutes', 5), 'bar_minutes', 1)
    price = scalar(plants.pop('initial_price', 100.), 'initial_price', positive=True)
    if plants:
        raise ValueError('unknown or incompatible stationary plants: ' + ', '.join(plants))
    if minutes not in (1, 5):
        raise ValueError('bar_minutes must be 1 or 5')
    rng = np.random.default_rng(seed)
    total = 5000 + n_days
    u = rng.uniform(-1., 1., total)
    e = rng.standard_normal(total)
    M = 390 // minutes
    z = rng.standard_normal((n_days, M))
    v = np.ones(total + 22)
    a = np.empty(total)
    previous_a = 0.
    for i in range(total):
        k = i + 22
        v[k] = .1 + .5*v[k-1] + .2*np.mean(v[k-5:k]) + .2*np.mean(v[k-22:k]) + .02*u[i]
        previous_a = .9*previous_a + np.sqrt(1-.9**2)*e[i]
        a[i] = previous_a
    variance = v[5022:]
    cv = np.zeros(n_days)
    for i in range(n_days):
        k = 5022 + i
        history = list(v[k-21:k+1])
        for j in range(22):
            future = .1 + .5*history[-1] + .2*np.mean(history[-5:]) + .2*np.mean(history[-22:])
            cv[i] += future
            history.append(future)
    vp = 10 + 5*np.tanh(a[5000:])
    dates = pd.bdate_range(start, periods=n_days).normalize()
    naive = np.repeat(dates.values, M) + np.tile((570 + np.arange(M)*minutes).astype('timedelta64[m]'), n_days)
    timestamps = pd.DatetimeIndex(naive).tz_localize('America/New_York')
    increments = (np.sqrt(variance[:, None]/M)*z/100).ravel()
    log_end = np.log(price) + np.cumsum(increments)
    closes = np.exp(log_end)
    opens = np.r_[price, closes[:-1]]
    bars = pd.DataFrame({'timestamp': timestamps, 'open': opens, 'high': np.maximum(opens, closes),
                         'low': np.minimum(opens, closes), 'close': closes})
    vix = pd.DataFrame({'date': dates, 'close': np.sqrt(12*(cv+vp))})
    tbill = pd.DataFrame({'date': dates, 'rate': np.full(n_days, 2.)})
    truth = pd.DataFrame({'date': dates, 'cv_true': cv, 'vp_true': vp, 'iv_true': variance})
    result = dict(bars=bars, vix=vix, tbill=tbill, truth=truth, paths={})
    if out_dir is not None:
        for name in ('bars', 'vix', 'tbill', 'truth'):
            path = str((Path(out_dir)/f'{name}.csv').resolve())
            frame = result[name].copy()
            if 'date' in frame:
                frame['date'] = frame['date'].dt.date
            write_table(frame, path)
            result['paths'][name] = path
    return result
