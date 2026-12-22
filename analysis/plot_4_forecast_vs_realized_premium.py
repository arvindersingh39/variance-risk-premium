"""04_forecast_vs_realized_premium: forecast vs realized VRP (VIX − vol, annualized vol points) on the 681 scored sessions.
(a) the two series over time; (b) realized on forecast with the Mincer–Zarnowitz
fit (Newey–West, 21 lags) and the 45° line; (c) distribution of the error, realized − forecast."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

import common as c
import evaluation as ev
from common import H, load, vol


def main() -> None:
    s, common = load()
    c.setup_style()
    k = np.flatnonzero(common)
    t = s.index.to_numpy()[k]
    vix = np.sqrt(12 * s["vix2_12"].to_numpy())[k]
    pv = vix - vol(s["cv_11"].to_numpy()[k])
    rv = vix - vol(s["target"].to_numpy()[k])
    err = rv - pv
    mz = ev.mincer_zarnowitz(rv, pv, lags=H - 1)
    corr = np.corrcoef(pv, rv)[0, 1]
    ic = sps.spearmanr(pv, rv)[0]
    hit = np.mean(np.sign(pv) == np.sign(rv))

    fig = plt.figure(figsize=(7.0, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    a = fig.add_subplot(gs[0, :])
    a.fill_between(t, 0, rv, where=rv < 0, color=c.ORANGE, alpha=0.18, lw=0, label="Realized < 0")
    a.plot(t, rv, color=c.INK, lw=1.0, label="Realized VRP")
    a.plot(t, pv, color=c.BLUE, lw=1.1, label="Forecast VRP (HAR-TCJ)")
    a.axhline(0, color=c.MUTED, lw=0.6)
    a.set_ylabel("VIX − vol (pts)")
    a.set_xlim(t[0], t[-1])
    c.legend(a, 3)
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    b = fig.add_subplot(gs[1, 0])
    b.scatter(pv, rv, s=5, color=c.BLUE, alpha=0.45, linewidths=0)
    lim = [min(pv.min(), rv.min()) - 1, max(pv.max(), rv.max()) + 1]
    b.plot(lim, lim, color=c.INK_2, ls="--", lw=0.8)
    xs = np.linspace(*lim, 50)
    b.plot(xs, mz["alpha"] + mz["beta"] * xs, color=c.INK, lw=1.2)
    b.axhline(0, color=c.MUTED, lw=0.5); b.axvline(0, color=c.MUTED, lw=0.5)
    b.set_xlim(lim); b.set_ylim(lim)
    b.grid(axis="x", visible=True)
    b.set_xlabel("Forecast VRP (pts)")
    b.set_ylabel("Realized VRP (pts)")
    b.text(0.03, 0.97,
           f"β = {mz['beta']:.2f} ({mz['se_beta']:.2f})\nα = {mz['alpha']:.2f}\nR² = {mz['r2']:.2f}\n"
           f"ρ = {corr:.2f},  IC = {ic:.2f}\nsign hit = {hit:.0%}",
           transform=b.transAxes, ha="left", va="top", fontsize=7.2, family="monospace", color=c.INK_2)

    e = fig.add_subplot(gs[1, 1])
    bins = np.linspace(err.min(), err.max(), 45)
    e.hist(err, bins=bins, density=True, color=c.BLUE, alpha=0.55, lw=0)
    g = np.linspace(err.min(), err.max(), 200)
    e.plot(g, sps.norm.pdf(g, err.mean(), err.std()), color=c.INK, lw=1.1)
    e.axvline(0, color=c.MUTED, lw=0.6)
    e.set_xlabel("Realized − forecast (pts)")
    e.set_ylabel("Density")
    e.text(0.03, 0.97,
           f"mean = {err.mean():+.2f}\nsd = {err.std():.2f}\nskew = {sps.skew(err):.2f}\nkurt = {sps.kurtosis(err) + 3:.1f}\nn = {len(err)}",
           transform=e.transAxes, ha="left", va="top", fontsize=7.2, family="monospace", color=c.INK_2)

    for ax_, lab in zip((a, b, e), "abc"):
        ax_.text(-0.02 if ax_ is a else -0.14, 1.0, f"({lab})", transform=ax_.transAxes, fontsize=8.5,
                 fontweight="bold", va="bottom", ha="right")
    c.save(fig, "04_forecast_vs_realized_premium")
    print(mz, corr, ic, hit, err.mean(), err.std(), sps.skew(err), sps.kurtosis(err) + 3)


if __name__ == "__main__":
    main()
