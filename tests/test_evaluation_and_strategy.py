"""Forecast losses, tests and the P&L of a variance-swap roll."""

import numpy as np
import pytest

import evaluation as ev
from strategy import H, roll_pnl


def test_qlike_is_zero_only_for_a_perfect_forecast() -> None:
    a = np.array([1.0, 2.0, 4.0])
    assert np.all(ev.qlike_loss(a, a) == 0)
    assert np.all(ev.qlike_loss(a, 1.3 * a) > 0)
    assert np.all(ev.qlike_loss(a, a / 1.5) > ev.qlike_loss(a, a * 1.5))  # under-forecasting costs more


def test_mincer_zarnowitz_and_dm() -> None:
    f = np.random.default_rng(0).uniform(1, 5, 300)
    mz = ev.mincer_zarnowitz(2 + 0.5 * f, f, lags=5)
    assert (mz["alpha"], mz["beta"], mz["r2"]) == pytest.approx((2, 0.5, 1))
    noise = np.random.default_rng(1).normal(size=300)
    better = ev.dm_hln(noise**2, (noise + 1) ** 2 + 1, h=1)
    assert better["stat"] < 0 and better["p"] < 0.05


def test_roll_held_to_expiry_keeps_strike_minus_realized() -> None:
    n = 60
    strike, rv = np.full(n, 22.0), np.full(n, 0.5)
    assert roll_pnl(10, strike, rv, np.full(n, 5.0), True, n) == pytest.approx(1 - 11 / 22)


def test_exit_closes_the_roll_at_that_days_vix() -> None:
    n = 60
    strike, rv, signal = np.full(n, 22.0), np.full(n, 0.5), np.full(n, 5.0)
    signal[15], strike[15] = -1.0, 44.0  # five days in, the premium is gone and VIX² has doubled
    j = 5
    expected = (22 * j / H - 0.5 * j + (22 - 44) * (H - j) / H) / 22
    assert roll_pnl(10, strike, rv, signal, True, n) == pytest.approx(expected)
    assert roll_pnl(10, strike, rv, signal, False, n) == pytest.approx(0.5)
