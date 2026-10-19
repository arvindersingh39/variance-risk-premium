"""Additive synthetic extension; never replace the existing synth module.

The public study generator below delegates established plant behavior to
bhvrp.synth.make_market. This additive facade is necessary because synth.py
already exists and this milestone must not rewrite earlier modules.
"""
from __future__ import annotations


def make_market(n_days: int, seed: int, out_dir: str | None = None,
                **plants: object) -> dict[str, object]:
    """Return bars,vix,tbill,truth DataFrames and paths dict, optionally CSVs.

    New keyword stationary=True activates the exact constant-coefficient HAR
    process in the formulation; default delegates to existing synth.make_market.
    Reject nonpositive n_days, unknown new controls, or incompatible regime plants.
    Stationary defaults: start='1990-01-02', bar_minutes=5 (1 also permitted),
    initial_price=100. Business-day calendar, full sessions, zero overnight,
    T-bill rate=2 annualized percent. truth includes date,cv_true,vp_true,iv_true.
    Files bars.csv/vix.csv/tbill.csv/truth.csv conform to loader schemas, ISO
    timestamps with NY offsets, ISO date strings, round-trip floats. paths empty
    if no out_dir. No truth-dependent operations by the subsequent study.

    Use one default_rng(seed). First draw 5000+n_days Uniform[-1,1] variance
    innovations; then 5000+n_days standard-normal premium innovations; then
    (n_days,M) row-major standard-normal intraday draws, M=390/bar_minutes.
    Initialize 22 presample v's to 1 and a to zero; discard 5000 burn-in states.
    Recursively evolve HAR v and AR a exactly as in the formulation. CV is the
    conditional future 22-day sum computed by recursively appending expectations
    with innovations zero. Use percent variance units: VIX=sqrt(12*(CV+VP)).
    Intraday percent returns sqrt(v/M)*z, log prices increment by r/100. Each
    left-edge bar open is previous close, close is after its draw, high/low are
    endpoint max/min. First open equals previous day's final close.
    For default mode preserve all existing planted jumps/log-process/return
    options through delegation. Do not silently substitute stationary mode.
    """
    raise NotImplementedError
