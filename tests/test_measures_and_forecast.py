"""Realized measures, the jump split and the real-time protocol."""

import numpy as np
import pandas as pd
import pytest

from bhvrp.measures import separate_jumps
from bhvrp.realtime import realtime_causality
from bhvrp.zoo.features import build_features
from bhvrp.zoo.registry import MODELS

M = 78  # five-minute returns in a session


@pytest.fixture(scope="module")
def quiet_returns() -> np.ndarray:
    return np.random.default_rng(0).normal(0, 1 / np.sqrt(M), (400, M))


def test_realized_variance_is_squared_returns_plus_the_gap(quiet_returns) -> None:
    gap = np.random.default_rng(1).normal(0, 0.5, len(quiet_returns))
    m = separate_jumps(quiet_returns, gap)
    np.testing.assert_allclose(m.rv, (quiet_returns**2).sum(axis=1) + gap**2, rtol=1e-12)
    np.testing.assert_allclose(m.c + m.j, m.rv, rtol=1e-12)


def test_jumps_are_rare_without_jumps_and_found_when_planted(quiet_returns) -> None:
    no_gap = np.zeros(len(quiet_returns))
    assert np.mean(separate_jumps(quiet_returns, no_gap).j > 0) < 0.02
    jumpy = quiet_returns.copy()
    jumpy[:, 40] += 3.0
    m = separate_jumps(jumpy, no_gap)
    assert np.mean(m.j > 0) > 0.95
    assert np.median(m.c) == pytest.approx(1.0, abs=0.15)


def _features(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    c = np.exp(0.3 * rng.standard_normal(n))
    j = 0.2 * rng.exponential(size=n)
    ret = rng.standard_normal(n)
    daily = pd.DataFrame({"RV": c + j, "C": c, "J": j, "ret": ret, "VIX": 20 + rng.standard_normal(n), "tbill": 0.0},
                         index=pd.bdate_range("2020-01-01", periods=n))
    return build_features(daily)


def test_target_is_the_next_22_sessions() -> None:
    f = _features(120)
    rv = f["rv1"].to_numpy() / 22
    assert f["target"].iloc[50] == pytest.approx(rv[51:73].sum())
    assert f["target"].iloc[-22:].isna().all()


def test_har_tcj_uses_no_implied_volatility() -> None:
    assert set(MODELS["level_11"].regressors) == {"c22", "c5", "c1", "j22", "j5", "j1"}


def test_real_time_forecasts_do_not_look_ahead() -> None:
    f = _features()
    change = realtime_causality(f, f["target"], pd.Series(400.0, index=f.index), (11,), 0, min_obs=252)
    assert max(change.values()) == 0.0
