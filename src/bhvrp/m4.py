"""M4 stage consuming the explicit, completed M3 full-sample fit handoff."""
from pathlib import Path
import logging
import pandas as pd
from .premia import FirstStageFit, forecasts_from_fits, build_vp_cv
from ._m4_validation import model_ids
from .returns import build_lhs
from .regress import run_panels, decompose
from .descriptives import descriptives
from .robustness import parameter_uncertainty


def run_m4(logret: pd.Series, tbill3m: pd.Series, vix: pd.Series, first_stage: dict[int, FirstStageFit], winners: list[int], *, seed: int, output_dir: str | Path, frequency: str = 'monthly', tbill_units: str = 'monthly_percent', n_draws: int = 500) -> dict[str, Path]:
    models = model_ids([8, 11, 30] + list(winners), mandatory=True)
    forecasts = forecasts_from_fits(first_stage, models)
    vp, cv = build_vp_cv(vix, forecasts)
    x = vix ** 2 / 12.0
    y = {H: build_lhs(logret, tbill3m, H, frequency=frequency, tbill_units=tbill_units)
         for H in (1, 3, 12)}
    tables = {'m4_regressions.csv': run_panels(y, vp, cv, x, models)}
    rows = []
    for m in models:
        for H in (1, 3, 12):
            rows.append(dict(model=m, H=H, **decompose(y[H], x, cv[m], H)))
    tables['m4_decomposition.csv'] = pd.DataFrame(rows, columns=[
        'model', 'H', 'beta_vp', 'beta_x', 'beta_cv', 'recon', 'abs_gap'])
    tables['m4_descriptives.csv'] = descriptives(vp, cv)
    daily = pd.DataFrame({'date': vix.index.strftime('%Y-%m-%d')})
    for m in (8, 11):
        daily[f'VP_{m}'] = vp[m].to_numpy()
        daily[f'CV_{m}'] = cv[m].to_numpy()
    tables['m4_vp_cv_8_11.csv'] = daily
    tables['m4_param_uncertainty.csv'] = parameter_uncertainty(
        {m: first_stage[m] for m in models}, y, vix, n_draws, seed=seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename, table in tables.items():
        path = output_dir / filename
        table.to_csv(path, index=False, float_format='%.17g', lineterminator='\n', na_rep='')
        logging.getLogger(__name__).info('Wrote %s', path)
        paths[filename] = path
    return paths
