"""Seeded first-stage uncertainty conditional on fixed observed samples."""
import numpy as np
import pandas as pd
from .premia import FirstStageFit, make_first_stage_fit
from ._validation import integer
from ._m4_validation import horizons, model_ids, series, complete_frame
from .returns import month_end
from .regress import ols_nw


def parameter_uncertainty(first_stage: dict[int, FirstStageFit], y: dict[int, pd.Series], vix: pd.Series, n_draws: int = 500, *, seed: int) -> pd.DataFrame:
    n_draws = integer(n_draws, 'n_draws', 2)
    ys = horizons(y)
    vix = series(vix, 'vix')
    if (vix < 0).any():
        raise ValueError('VIX must be nonnegative')
    x = vix ** 2 / 12.0
    xm = month_end(x)
    rng = np.random.default_rng(seed)
    rows = []
    quantiles = [.05, .25, .50, .75, .95]
    for m in model_ids(first_stage):
        fit = make_first_stage_fit(**first_stage[m])
        if fit['model'] != m:
            raise ValueError(f'model key mismatch: {m}')
        design = fit['design']
        daily = design.to_numpy()
        baseline = pd.Series(daily @ fit['coef'], index=design.index).reindex(vix.index)
        cm = month_end(baseline)
        samples = {H: complete_frame(ys[H], xm, cm) for H in (1, 3, 12)}
        # All design entries must be finite on each chosen daily row; matrix
        # multiplication propagates NaNs even for a zero baseline coefficient.
        statistics = np.empty((n_draws, 3, 2, 2), dtype=np.float64)
        for d in range(n_draws):
            coef = rng.multivariate_normal(fit['coef'], fit['cov'], check_valid='raise', method='svd')
            cv = pd.Series(daily @ coef, index=design.index).reindex(vix.index)
            cvm = month_end(cv)
            for hi, H in enumerate((1, 3, 12)):
                sample = samples[H]
                c = cvm.reindex(sample.index).to_numpy()
                xx = sample.iloc[:, 1].to_numpy()
                W = np.column_stack([np.ones(len(c)), xx - c, c])
                try:
                    result = ols_nw(sample.iloc[:, 0].to_numpy(), W, max(3, 2 * H))
                    values = np.column_stack([result['coef'][1:], result['t'][1:]])
                    if not np.isfinite(values).all():
                        raise ValueError('nonfinite draw statistics')
                    statistics[d, hi] = values
                except ValueError as exc:
                    raise ValueError(f'model={m}, draw={d}, H={H}: {exc}') from exc
        for hi, H in enumerate((1, 3, 12)):
            for ti, term in enumerate(('VP', 'CV')):
                for si, stat in enumerate(('coef', 't')):
                    values = np.quantile(statistics[:, hi, ti, si], quantiles, method='linear')
                    for q, value in zip(quantiles, values):
                        rows.append(dict(model=m, H=H, term=term, statistic=stat, quantile=q, value=value))
    return pd.DataFrame(rows, columns=['model', 'H', 'term', 'statistic', 'quantile', 'value'])
