"""Seeded first-stage coefficient uncertainty, conditional on observed data."""
import pandas as pd
from .premia import FirstStageFit

def parameter_uncertainty(first_stage: dict[int, FirstStageFit], y: dict[int, pd.Series], vix: pd.Series, n_draws: int = 500, *, seed: int) -> pd.DataFrame:
    """Return model,H,term,statistic,quantile,value for conditional Panel B draws.

    Require n_draws>=2, y keys 1,3,12. One default_rng(seed), ascending model
    order then sequential multivariate_normal calls per draw with method='svd'
    and check_valid='raise'; normalize validated roundoff PSD covariance as in
    make_first_stage_fit. No shared draws across models. Build CV=design@draw
    and VP=vix**2/12-CV on VIX calendar. Keep baseline finite design/VIX/LHS
    masks fixed for each model,H, select month-end rows before deletion, and
    call ols_nw([const,VP,CV],max(3,2H)). No flooring or rejection/resampling.
    Record VP,CV coef and t (not intercept). Nonfinite statistics or singular
    draws raise ValueError identifying model,draw,H. Compute numpy quantile
    with method='linear' at .05,.25,.50,.75,.95. Sort rows by model,H, term
    order VP,CV, statistic order coef,t, quantile ascending. Repeated calls in
    the same numerical environment must return bit-identical values.
    """
    raise NotImplementedError
