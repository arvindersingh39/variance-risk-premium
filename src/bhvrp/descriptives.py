"""Paired daily premium statistics and consecutive-calendar-month CV AR1."""
import numpy as np
import pandas as pd
from .returns import month_end
from ._m4_validation import series, complete_frame, model_ids


def descriptives(vp: dict[int, pd.Series], cv: dict[int, pd.Series]) -> pd.DataFrame:
    if set(vp) != set(cv):
        raise ValueError('VP and CV must have identical model sets')
    rows = []
    for m in model_ids(vp):
        v, c = series(vp[m]), series(cv[m])
        paired = complete_frame(v, c).to_numpy()
        corr, share, ar1 = np.nan, np.nan, np.nan
        if len(paired):
            share = float(np.mean(paired[:, 0] < 0))
        if len(paired) > 1 and np.var(paired[:, 0]) > 0 and np.var(paired[:, 1]) > 0:
            corr = float(np.corrcoef(paired.T)[0, 1])
        cm = month_end(c)
        lagged = complete_frame(cm, cm.shift(1)).to_numpy()
        if len(lagged) > 2:
            lag = lagged[:, 1] - lagged[:, 1].mean()
            if lag @ lag > 0:
                ar1 = float(lag @ (lagged[:, 0] - lagged[:, 0].mean()) / (lag @ lag))
        rows.append(dict(model=m, corr_vp_cv=corr, ar1_cv_monthly=ar1, share_vp_neg=share))
    return pd.DataFrame(rows, columns=['model', 'corr_vp_cv', 'ar1_cv_monthly', 'share_vp_neg'])
