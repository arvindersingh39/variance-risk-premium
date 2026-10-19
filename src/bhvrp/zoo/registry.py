"""Single-table registry for the paper's 28 estimated and 3 fixed models."""
from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd
from .features import _columns


@dataclass(frozen=True)
class ModelSpec:
    name: str
    number: int
    form: Literal['level', 'log', 'fixed']
    regressors: tuple[str, ...]
    uses_rv: bool


# Each row supplies level and log regressors; None means same as level.
_TABLE = (
    (1, ('vix2',), None),
    (2, ('rv22',), None),
    (3, ('vix2', 'rv22'), None),
    (4, ('vix2', 'c22', 'j22'), None),
    (5, ('c22', 'j22'), None),
    (6, ('vix2', 'c22', 'j22', 'r22'), None),
    (7, ('c22', 'j22', 'r22'), None),
    (8, ('vix2', 'rv22', 'rv5', 'rv1'), None),
    (9, ('rv22', 'rv5', 'rv1'), None),
    (10, ('vix2', 'c22', 'c5', 'c1', 'j22', 'j5', 'j1'), None),
    (11, ('c22', 'c5', 'c1', 'j22', 'j5', 'j1'), None),
    (12, ('vix2', 'c22', 'c5', 'c1', 'j22', 'j5', 'j1', 'r22', 'r5', 'r1'), None),
    (13, ('c22', 'c5', 'c1', 'j22', 'j5', 'j1', 'r22', 'r5', 'r1'), None),
    (14, ('c22', 'c5', 'c1', 'j22', 'r22', 'r5', 'r1'),
     ('vix2', 'c22', 'c5', 'c1', 'r1')),
    (29, ('vix2',), None),
    (30, ('rv22',), None),
    (31, ('vix2', 'rv22'), None),
)
MODELS: dict[str, ModelSpec] = {}
for _form in ('level', 'log'):
    for _number, _level, _log in _TABLE:
        if _number <= 14:
            _name = f'{_form}_{_number}'
            MODELS[_name] = ModelSpec(_name, _number, _form,
                                      _log if _form == 'log' and _log is not None else _level,
                                      _number in (2, 3, 8, 9))
for _number, _regressors, _ in _TABLE:
    if _number >= 29:
        _name = f'm{_number}'
        MODELS[_name] = ModelSpec(_name, _number, 'fixed', _regressors, False)


def design_matrix(spec: ModelSpec, feats: pd.DataFrame) -> np.ndarray:
    """Constant plus ordered predictors, with explicit log-domain checks."""
    if spec.form not in ('level', 'log'):
        raise ValueError('fixed models have no design matrix')
    values = _columns(feats, spec.regressors).copy()
    if spec.form == 'log':
        for i, name in enumerate(spec.regressors):
            x = values[:, i]
            if name.startswith('j'):
                bad = np.isfinite(x) & (x <= -1)
                transform = np.log1p
            elif name == 'vix2' or name.startswith('c') or name.startswith('rv'):
                bad = np.isfinite(x) & (x <= 0)
                transform = np.log
            else:
                continue
            if np.any(bad):
                raise ValueError(f'{name}: invalid log arguments at rows {np.flatnonzero(bad).tolist()}')
            values[:, i] = transform(x)
    return np.column_stack((np.ones(len(feats)), values))
