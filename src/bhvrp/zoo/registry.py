"""Single-table registry for the paper's 28 estimated and 3 fixed models."""
from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelSpec:
    """Immutable metadata; number is 1..14 within form, or 29..31 fixed.

    regressors contains actual feature names (rv rather than c for dagger
    models). Fixed regressors are (vix2,), (rv22,), (vix2,rv22) respectively.
    uses_rv is true only for estimated model numbers 2,3,8,9.
    """
    name: str
    number: int
    form: Literal['level', 'log', 'fixed']
    regressors: tuple[str, ...]
    uses_rv: bool


# Implementation must populate this at import from the one literal model
# table in the formulation. It must contain exactly the 31 specified keys.
MODELS: dict[str, ModelSpec]


def design_matrix(spec: ModelSpec, feats: pd.DataFrame) -> np.ndarray:
    """Return float64 [T,k] constant plus model regressors, in tuple order.

    Only reads spec.regressors; target is never used. Retain rows/NaNs.
    Log-transform vix2,c*,rv* with log, j* with log1p; r* unchanged.
    Finite log arguments must be strictly positive (j*>-1 for log1p);
    raise ValueError naming offending feature and row positions otherwise.
    Reject infinities in required predictors. Never clip/floor inputs.
    Fixed specs raise ValueError because fixed forecasts bypass regression.
    Missing required columns raise KeyError.
    """
    raise NotImplementedError
