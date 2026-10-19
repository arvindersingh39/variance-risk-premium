"""Daily and monthly descriptions of variance-premium components."""
import pandas as pd

def descriptives(vp: dict[int, pd.Series], cv: dict[int, pd.Series]) -> pd.DataFrame:
    """Return model,corr_vp_cv,ar1_cv_monthly,share_vp_neg, sorted by model.

    Require identical model key sets. Daily correlation and negative share use
    each model's common finite VP/CV dates, share is mean(VP<0), zeros excluded
    from the numerator only. Monthly AR1 uses CV sampled on actual last rows
    before deletion and intercept OLS on consecutive calendar months; a gap
    must not become a one-month lag. Undefined correlations, insufficient AR1
    pairs or zero lag variance yield NaN in that statistic. No regression HAC
    is needed for the descriptive AR1 slope.
    """
    raise NotImplementedError
