"""Write a synthetic data set with the pipeline's three input files, so it runs without market data.

Four years of 5-minute prices with persistent variance, overnight gaps and occasional jumps, a VIX series that
carries a positive premium, and an at-the-money implied volatility. The numbers are made up: use the demo to
check that the code runs, not to learn about markets.

    uv run python scripts/make_demo_data.py [folder]      (default: demo/data)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bhvrp.study_synth import make_market

DAYS, SEED, H = 1000, 0, 22


def main(folder: str = "demo/data") -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    market = make_market(DAYS, SEED, stationary=True, start="2022-04-22", initial_price=430.0)
    bars, vix = market["bars"], market["vix"]
    rng = np.random.default_rng(SEED + 1)
    per_day = len(bars) // DAYS

    shift = np.zeros(len(bars))  # log-price shifts, applied from their bar onwards
    shift[np.arange(DAYS) * per_day] = 0.004 * rng.standard_normal(DAYS)  # overnight gaps
    opens = bars["open"].to_numpy() * np.exp(np.cumsum(shift))
    jumps = np.zeros(len(bars))
    for day in rng.choice(DAYS, 60, replace=False):  # intraday jumps, inside a bar
        jumps[day * per_day + rng.integers(5, per_day - 5)] = 0.01 * rng.choice([-1, 1])
    after = np.cumsum(jumps)
    opens = opens * np.exp(after - jumps)
    closes = bars["close"].to_numpy() * np.exp(np.cumsum(shift) + after)
    pd.DataFrame({
        "timestamp": bars["timestamp"], "open": opens, "high": np.maximum(opens, closes),
        "low": np.minimum(opens, closes), "close": closes, "volume": 0,
    }).to_parquet(out / "spy_1m.parquet", index=False)

    vix.rename(columns={"date": "DATE", "close": "CLOSE"}).to_csv(out / "VIX_History.csv", index=False)
    iv = 0.93 * vix["close"].to_numpy() / 100
    iv[-(H - 1):] = np.nan  # no expiry window left at the end of the sample
    pd.DataFrame({"date": vix["date"], "atm_iv21": iv}).to_csv(out / "atm_iv21.csv", index=False)
    print(f"wrote {DAYS} synthetic sessions to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
