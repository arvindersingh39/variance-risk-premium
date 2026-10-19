"""Trailing monthly-unit features from the existing M1 daily measures."""
import numpy as np
import pandas as pd


def horizon_aggregates(x: np.ndarray, h: int) -> np.ndarray:
    """Return float64 [T] (22/h)*trailing sum, NaN for incomplete windows.

    Require one-dimensional real input and positive integer h (not bool).
    NaNs propagate only within their window; reject infinities. h>T yields
    all NaNs; empty input yields an empty array. Do not mutate input.
    """
    raise NotImplementedError


def neg_return_aggregate(ret: np.ndarray, h: int) -> np.ndarray:
    """Return [T] minimum(horizon_aggregates(ret,h),0), preserving NaNs.

    Input returns are log returns times 100; use sum then minimum, not a
    sum of daily negative parts. Validation matches horizon_aggregates.
    """
    raise NotImplementedError


def target_rv22(rv: np.ndarray) -> np.ndarray:
    """Return [T] sums rv[t+1:t+23], with unavailable targets NaN.

    Require 1-D finite-or-NaN daily variances; do not include rv[t]. Last
    min(22,T) outputs are NaN. Windows containing NaN produce NaN.
    """
    raise NotImplementedError


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Return same-index float64 features without dropping rows.

    Required columns RV,C,J,ret,VIX are M1 daily outputs. Do not recompute
    jump separation or floor C. Require unique monotonically increasing
    index and numeric finite-or-NaN columns. Output columns, in order:
    vix2,c22,c5,c1,j22,j5,j1,rv22,rv5,rv1,r22,r5,r1,target.
    vix2=VIX**2/12; all other features follow the module's rolling helpers.
    Preserve M1 data and index without sorting, filling or resampling.
    """
    raise NotImplementedError
