"""01_variance_risk_premium: 22-session ATM IV vs realized vol over the next 22 sessions,
shaded where ATM IV > forward RV (premium a delta-hedged ATM straddle collects)."""

from __future__ import annotations

import numpy as np

import common as c
from common import load, vol


def fig_atm_rv_premium() -> None:
    s, _ = load()
    c.setup_style()
    k = s[(s["atm22"] > 0) & (s["target"] > 0)]
    t = k.index.to_numpy()
    iv, rv = vol(k["atm22"]), vol(k["target"])
    fig, ax = c.figure(1, height_per_row=2.4)
    ax = ax[0]
    ax.fill_between(t, rv, iv, where=iv > rv, interpolate=True, color=c.AQUA, alpha=0.18, linewidth=0,
                    label="ATM IV > RV")
    ax.plot(t, rv, color=c.INK, linewidth=0.9, label=f"RV (next 22d), mean {rv.mean():.1f}%")
    ax.plot(t, iv, color=c.ORANGE, linewidth=0.9, label=f"ATM IV (22d), mean {iv.mean():.1f}%")
    ax.set_ylabel("Vol (%)")
    c.legend(ax, 3)
    c.date_axis(ax)
    c.save(fig, "01_variance_risk_premium")


if __name__ == "__main__":
    fig_atm_rv_premium()
