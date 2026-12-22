"""02_simplest_model: today's variance vs the variance realized over the next 22 sessions (per day), log–log.
h = 1 (default): today's values; h = 22 (`python plot_2_simplest_model.py 22`): trailing 22-session averages.
Left: continuous C_t; right: RV_t = C + intraday jumps + overnight gap. Each panel: OLS fit in logs,
Pearson r (logs) and Spearman rho with 95% moving-block bootstrap CIs (block 22, the target overlap),
paired so the C − RV difference has its own CI. Data only. Seed 7, 2,000 resamples."""

from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import common as c

OUT = c.OUT
B, BLOCK, SEED = 2000, 22, 7


def corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def main(h: int = 1) -> None:
    c.setup_style()
    d = pd.read_csv(OUT / "daily_measures.csv", parse_dates=["date"]).set_index("date").dropna(subset=["RV", "C"])
    fwd = d["RV"][::-1].rolling(22).mean()[::-1].shift(-1)
    k = pd.concat([d["C"].rolling(h).mean(), d["RV"].rolling(h).mean(), fwd], axis=1, keys=["C", "RV", "y"]).dropna()
    k = k[(k > 0).all(axis=1)]
    L = np.log(k)
    n = len(L)
    ly = L["y"].to_numpy()
    R = {s: rankdata(k[s]) for s in ("C", "RV", "y")}

    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n - BLOCK + 1, size=(B, int(np.ceil(n / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(B, -1)[:, :n]
    boot = {f"{m}_{s}": np.empty(B) for m in ("r", "rho") for s in ("C", "RV")}
    for b in range(B):
        i = idx[b]
        for s in ("C", "RV"):
            boot[f"r_{s}"][b] = corr(L[s].to_numpy()[i], ly[i])
            boot[f"rho_{s}"][b] = corr(R[s][i], R["y"][i])
    ci = lambda a: (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975)))  # noqa: E731

    suffix = "" if h == 1 else f"_{h}"
    st = {}
    for s in ("C", "RV"):
        lx = L[s].to_numpy()
        slope, icpt = np.polyfit(lx, ly, 1)
        st[s] = dict(n=n, r=corr(lx, ly), r_ci=ci(boot[f"r_{s}"]), rho=corr(R[s], R["y"]), rho_ci=ci(boot[f"rho_{s}"]),
                     slope=float(slope), intercept=float(icpt), r2=corr(lx, ly) ** 2)
    st["diff"] = dict(r=st["C"]["r"] - st["RV"]["r"], r_ci=ci(boot["r_C"] - boot["r_RV"]),
                      rho=st["C"]["rho"] - st["RV"]["rho"], rho_ci=ci(boot["rho_C"] - boot["rho_RV"]))
    (OUT / f"cj_scatter_stats{suffix}.json").write_text(json.dumps(st, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True, constrained_layout=True)
    lo = np.exp(min(L["C"].min(), L["RV"].min(), ly.min()) - 0.2)
    hi = np.exp(max(L["C"].max(), L["RV"].max(), ly.max()) + 0.2)
    for a, s, col, xl in [(ax[0], "C", c.BLUE, "C$_t$ (%²)" if h == 1 else f"C$_{{({h}),t}}$, last {h} sessions (per day, %²)"),
                          (ax[1], "RV", c.MUTED, "RV$_t$ = C + J + gap (%²)" if h == 1 else f"RV$_{{({h}),t}}$, last {h} sessions (per day, %²)")]:
        a.scatter(k[s], k["y"], s=5, color=col, alpha=0.45, linewidths=0)
        g = np.linspace(L[s].min(), L[s].max(), 50)
        a.plot(np.exp(g), np.exp(st[s]["intercept"] + st[s]["slope"] * g), color=c.INK, lw=1.2)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlim(lo, hi); a.set_ylim(np.exp(ly.min() - 0.3), np.exp(ly.max() + 1.3))
        a.set_xlabel(xl)
        a.grid(True, which="major", axis="both", color=c.GRID, lw=0.5)
        q = st[s]
        a.text(0.03, 0.97,
               f"r = {q['r']:.2f} [{q['r_ci'][0]:.2f}, {q['r_ci'][1]:.2f}]\n"
               f"ρ = {q['rho']:.2f} [{q['rho_ci'][0]:.2f}, {q['rho_ci'][1]:.2f}]\n"
               f"β = {q['slope']:.2f}, R² = {q['r2']:.2f}, n = {n}",
               transform=a.transAxes, ha="left", va="top", fontsize=7.5, color=c.INK_2, family="monospace")
    ax[0].set_ylabel("RV, next 22 sessions (per day, %²)")
    c.save(fig, "02_simplest_model" + suffix)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
