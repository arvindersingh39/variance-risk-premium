"""Fixed-parameter model selection; reuse existing zoo designs and estimators."""
from pathlib import Path
import numpy as np
import pandas as pd


def loss_metrics(y: np.ndarray, f: np.ndarray) -> dict[str, float]:
    """Return rmse, mae, mape for aligned finite float64 [n] level forecasts.

    Require nonempty arrays and y>0. RMSE and MAE have RV22 units;
    MAPE is mean(abs(y-f)/y), dimensionless, with no factor of 100.
    """
    raise NotImplementedError


def mz_regression(y: np.ndarray, f: np.ndarray) -> tuple[float, float, float]:
    """Return (intercept, slope, R²) for OLS y=a+b*f, n>=2.

    Use centered sums, no regression rounding. Exactly equal arrays return
    (0,1,1). Otherwise constant f gives b=0 and a=mean(y). For constant y,
    R²=1 if residual SSR is numerically zero and 0 otherwise. Numerical
    zero SSR means SSR <= 100*eps*sum(y**2), including the exact zero scale.
    Inputs must be finite aligned one-dimensional arrays. Intercept is in
    response units; slope and R² are dimensionless.
    """
    raise NotImplementedError


def newey_west_lrv(d: np.ndarray, lags: int) -> float:
    """Return Bartlett LRV of finite nonempty float64 differential [n].

    Demean once; gamma_j uses denominator n. Sum j<=min(lags,n-1),
    retaining denominator lags+1 in weights. lags is a nonnegative integer,
    excluding bool. Roundoff scale is gamma0 + 2*sum(abs(w_j*gamma_j));
    clip negative LRV only within 100*eps*scale, otherwise raise ValueError.
    Return units squared of d; do not divide by n in this function.
    """
    raise NotImplementedError


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 44) -> tuple[float, float]:
    """Return (DM statistic, two-sided normal p) for loss_a-loss_b [n].

    Use mean(d)/sqrt(newey_west_lrv(d,lags)/n), without small-sample
    correction. Identically zero d returns (0,1). Zero LRV with nonzero
    mean gives signed inf,p=0; zero LRV and mean zero gives (0,1).
    Require finite aligned nonempty one-dimensional arrays.
    """
    raise NotImplementedError


def dm_vs_best(y: np.ndarray, F: np.ndarray, criterion: str, lags: int = 44) -> np.ndarray:
    """Return float64 [m] DM p-values against the minimum mean-loss column.

    y [n]>0, F [n,m] finite, m>=1 (31 in production). criterion is
    'rmse', 'mae' or 'mape'; losses are squared, absolute, or absolute/y.
    Exact best ties choose the first column; test every column, including
    best itself, whose p is 1. No multiple-testing correction is applied.
    """
    raise NotImplementedError


def chow_test(y: np.ndarray, X: np.ndarray, n1: int) -> tuple[float, float]:
    """Return classical Chow (F,p) using split [:n1], [n1:].

    y [n] and X [n,k] are finite float64; X already includes an intercept.
    Require integer 0<n1<n, k>=1, n-2*k>0 and full rank of X and each
    segment (lstsq rcond=None). Never add regressors or drop rows. Fit all
    three regressions and compute SSR from residual vectors. Clip negative
    pooled-minus-segment SSR only within 100*eps*max(SSR_p,SSR1+SSR2),
    otherwise raise ValueError. Treat unrestricted SSR as zero only when
    exactly zero. For zero denominator, numerator numerically zero gives
    (0,1), otherwise (inf,0). p uses scipy.stats.f.sf(F,k,n-2*k).
    """
    raise NotImplementedError


def select_models(y_oos: np.ndarray, F_oos: np.ndarray, insample_rmse: np.ndarray, chow_p: np.ndarray, dm_lags: int = 44, dm_alpha: float = 0.10, chow_alpha: float = 0.10, r2_tol: float = 0.05) -> pd.DataFrame:
    """Return the ordered-column selection table indexed model_id=1..m.

    Inputs: positive y_oos [n], finite forecasts [n,m], finite nonnegative
    insample_rmse [m] in RV22 units, chow_p [m] in [0,1] or NaN for
    non-estimated rules. Require n>=2,m>=1; m=31 in production. Reject NaN
    forecasts rather than dropping rows. No input mutation.
    Columns in order: rmse_in, rmse, mae, mape, mz_r2, dm_p_rmse,
    dm_p_mae, dm_p_mape, bold_rmse, bold_mae, bold_mape, bold_r2,
    n_bold, chow_p, stable, avg_rank, avg_corr_winners, survivor, winner.
    Rank via scipy rankdata average ties on rmse,mae,mape,-mz_r2. Exact
    criterion-winner ties choose lowest id. Correlation is centered Pearson;
    self=1 even if constant, non-self with a constant vector=NaN. Average
    over all four winners, retaining repetitions and propagating NaN.
    Correlations never enter selection. Stable includes NaN Chow p.
    Survivors have >=3 bolds and stability; order by (avg_rank,id).
    winner is nullable Int64 (1-based survivor position, missing otherwise).
    attrs['survivors'] is the ordered list of survivor ids.
    """
    raise NotImplementedError


def run_split(data: pd.DataFrame, split_frac: float = 0.75, eom_estimation: bool = False) -> pd.DataFrame:
    """Return 31-model select_models table using existing M2/M6 APIs.

    data is the chronological daily date-indexed RV/components/jumps/VIX²/
    RV22 frame accepted by existing zoo feature/design APIs. Discover exact
    columns and calls from those modules, not duplicate model definitions.
    Preserve original daily observation-grid dates before usable filtering.
    An origin is at close D_j; a forward target covering D_(j+1)..D_(j+22)
    is available at close D_(j+22). Use the actual target construction's
    last constituent date if stored target alignment differs. Do not change
    its normalization. Recover endpoints from existing target construction
    or preserved provenance; fail if unavailable, never guess using a
    filtered-row shift or calendar-day offset. Features must be observable
    at origin; close-T information is available for a forecast at close T.

    Build common usable U for ids 1..31 with complete targets and valid
    transformed designs. Set s=floor(split_frac*len(U)), T=U[s]. Keep all
    U[s:] as OOS. Training eligibility is t in U[:s] with endpoint(t)<=T;
    purge unfinished labels rather than moving the OOS boundary. EOM adds
    a mask for the last available observation per month of full U, computed
    before purging; do not promote a last eligible or partial boundary row
    to month-end. Fit only the final intersection. Require adequate sample
    sizes/full ranks; errors must identify the model.

    Fit once per estimated model on final training rows, freezing all
    fitted quantities including log-to-level corrections. Forecast every
    OOS origin with fixed fit and origin-available features. In-sample RMSE
    uses final training rows in levels. Chow stacks exactly those rows plus
    all OOS rows, n1=len(final training); logs stay in logs. Purged and
    EOM-excluded rows enter neither Chow segment. Non-estimated rules have
    Chow p=NaN and use the identical training/OOS evaluation sets.

    Add attrs with split fraction, eom_estimation, candidate/purged/fitted/
    OOS counts, training/OOS date ranges, first OOS origin, latest fitted
    target endpoint, close-origin availability/purge and EOM conventions.
    Retain attrs['survivors']. Never fit or calibrate on OOS targets.
    """
    raise NotImplementedError


def write_selection_csvs(data: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write four selection tables and return their Paths in split order.

    Call run_split for (.75,False),(.65,False),(.85,False),(.75,True).
    Filenames: selection_split75.csv, selection_split65.csv,
    selection_split85.csv, selection_split75_eom.csv. Create output directory.
    Each has 31 rows, model_id index and every select_models column.
    Use UTF-8, float_format='%.17g', blank missing values. Prefix '# '
    metadata comments giving ordered survivors, date ranges, split, first
    OOS origin, latest fitted target endpoint and candidate/purged/fitted/
    OOS counts. Explain that training labels must be completely observable
    at the first OOS close-origin and unfinished labels are purged.
    State that EOM fits, in-sample RMSE and Chow n1 use only eligible
    month-end training rows; Chow segment two and forecasts use all OOS
    days. Comments are readable with pandas.read_csv(comment='#').
    """
    raise NotImplementedError
