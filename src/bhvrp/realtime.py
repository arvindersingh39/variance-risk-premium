"""Causal M5 signals using existing M3 registry and shared OLS adapter.

All input indexes are identical sorted unique normalized timezone-naive trading
dates. Origin target[s] is sum of the NEXT 22 daily RV values, monthly percent
squared; do not shift twice. vix2 is ANNUALIZED percent squared. Completed-session
M2 filters are permitted; future sessions and whole-sample scaling are not.
"""
from __future__ import annotations
import pandas as pd


def realtime_signals(design: pd.DataFrame, target: pd.Series, vix2: pd.Series,
                     models: tuple[int, ...] = (8, 11, 30), min_obs: int = 756,
                     lag: int = 22, *, start_day: int = 1) -> pd.DataFrame:
    """Return float64 (N,2*M), columns cv_m,vp_m in requested model order.

    Reuse M3 intercept, response transform, model-30 level conversion and solver.
    Refit at first trading row of each year/month, training complete/domain-valid
    rows i<=k-lag. Require min_obs usable rows and k+1>=start_day. start_day is a
    one-based calendar-row floor, not a usable-row count. Latest successful fit
    predicts the current block; before start both outputs are NaN. Missing X
    makes CV/VP NaN; missing vix2 makes only VP NaN. VP=vix2/12-CV, no clipping.
    Retransformation parameters use training data only. Rank deficiency follows
    registry conventions, otherwise SVD minimum norm rcond=eps*max(n,p).
    Validate equal calendars, distinct supported models, finite-or-NaN inputs,
    positive integer controls. No mutations. Internal date-demand evaluation and
    content-validated training caches must give identical point forecasts.
    """
    raise NotImplementedError


def full_sample_signals(design: pd.DataFrame, target: pd.Series, vix2: pd.Series,
                        models: tuple[int, ...] = (8, 11, 30)) -> pd.DataFrame:
    """Return full-sample (N,2*M) CV/VP in monthly percent squared.

    Same fit/predict adapter as real time; fit once on all usable rows, no 756
    minimum. Zero usable rows gives all NaN. Predict every valid regressor row,
    including unknown future-target rows. Intentionally noncausal; otherwise
    retain real-time validation, ordering, missingness and numerical conventions.
    """
    raise NotImplementedError


def signal_table(full: pd.DataFrame, rt: pd.DataFrame, vix2: pd.Series,
                 z_window: int = 756, z_min: int = 252) -> pd.DataFrame:
    """Return float64 daily table, index 'date', with unchanged trading rows.

    Require matching cv/vp model pairs and calendars. Discover models in rt pair
    order. Emit vix2 then cv_full_m,vp_full_m,cv_rt_m,vp_rt_m,z_rt_m per model.
    vix2 is annualized percent squared; CV/VP monthly percent squared; z unitless.
    Current-inclusive trailing z_window ROWS, at least z_min finite VP values,
    stable population std. Missing current VP or zero std -> NaN. Validate
    integer 1<=z_min<=z_window. No cancellation-prone raw second-moment formula.
    """
    raise NotImplementedError


def realtime_causality(design: pd.DataFrame, target: pd.Series, vix2: pd.Series,
                       models: tuple[int, ...], seed: int = 0, *,
                       check_dates: pd.DatetimeIndex | None = None) -> dict[int, float]:
    """Return model -> maximum absolute perturbed VP difference at check dates.

    Use default real-time controls. None checks every date; explicit dates must
    be unique calendar members, evaluated in calendar order; empty -> NaNs.
    For each t supply fresh inputs to the SAME real-time core, replacing EVERY
    cell dated >t, including NaNs, preserving <=t and index/columns. One
    default_rng(seed); draw check-date order, design-column order, then target,
    then vix2, each in increasing future-row order. Per column let
    A=max(1,max(abs(original finite values))), or 1 if none. Replace by A*(2+U),
    U uniform[0,1). Reject A>float64.max/4. Values are finite and strictly above
    the observed range. Do not mutate originals or skip future target changes.
    Compare CV/VP finiteness at t; mismatches raise RuntimeError naming date/model.
    Both NaN are ignored; no comparable VP gives NaN. Return research statistics,
    not booleans. Inputs must themselves have causal origin features.
    The shared evaluator may demand only output t and cache exactly identical
    training inputs, but must not bypass perturbed-input validation/processing,
    return a structural zero, or run all unnecessary future refits. This allows
    an exhaustive research diagnostic within the study timing workload.
    """
    raise NotImplementedError


def fixed_model_gap(vp_rt: pd.Series, vp_full: pd.Series,
                    last_n: int = 500) -> dict[str, float]:
    """Return keys mean_abs_gap,full_std,ratio, in that order.

    Equal sorted unique calendars, positive integer last_n, no infinities.
    First take last min(N,last_n) calendar rows, then paired finite rows.
    Compute mean absolute difference and full-sample VP population std on those
    pairs; ratio=gap/std. No pairs -> all NaN; std=0 -> ratio NaN. Units are
    monthly percent squared, monthly percent squared, dimensionless. No refits,
    rescaling or favorable-window selection; call separately for models 8/11.
    """
    raise NotImplementedError
