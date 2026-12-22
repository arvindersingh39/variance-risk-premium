"""Sizing study for the short-variance roll: scale each day's roll by the forecast VRP, against benchmarks.

Contract: a ladder of short 22-session variance swaps. Each roll start day d may sell a 22-session variance swap at
K = VIX²/12, size w_d / 22; roll P&L in strike units, held to expiry or (rules with an exit) closed on the first
later day with forecast VRP ≤ 0 and the rest marked at that day's VIX. Book P&L per start day = w_d · roll P&L.
All weights use only information known on day d (normalizers are expanding means/medians of past values).

  ALWAYS      always short, w = 1, no exit
  INV_VAR     always short, volatility-targeted: w = median past forecast variance / forecast variance (cap 2)
  NAIVE       binary rule on the naive VRP (VIX − trailing 22-session vol): w = 1 if > 2.6, exit if ≤ 0
  BINARY      the main rule, on HAR-TCJ VRP: w = 1 if > 2.6, exit if ≤ 0
  LINEAR      HAR-TCJ VRP-scaled: w = VRP / (mean past positive VRP), cap 2, w = 0 if VRP ≤ 0, exit if ≤ 0
  LINEAR_TH   as LINEAR but only when VRP > 2.6
Writes output/strategy_metrics.csv, output/strategy_book.csv and figures/05_strategy.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

OUT = c.OUT
H, ENTRY, EXIT, CAP = 22, 2.6, 0.0, 2.0
ANN = np.sqrt(252 / H)


def sharpe(x):
    sd = x.std(ddof=1)
    return float(x.mean() / sd * ANN) if sd > 0 else np.nan


def roll_pnl(d, K, rv, sig, use_exit, n):
    k, cum = K[d], 0.0
    for j in range(1, H + 1):
        cum += rv[d + j]
        if use_exit and j < H and np.isfinite(sig[d + j]) and sig[d + j] <= EXIT:
            return (k * j / H - cum + (k - K[d + j]) * (H - j) / H) / k
    return (k - cum) / k


def main() -> None:
    c.setup_style()
    s = pd.read_csv(OUT / "signals.csv", parse_dates=["date"]).set_index("date")
    dm = pd.read_csv(OUT / "daily_measures.csv", parse_dates=["date"]).set_index("date")
    idx, n = s.index, len(s)
    rv, K = dm["RV"].to_numpy(), s["vix2_12"].to_numpy()
    vix = np.sqrt(12 * K)
    f = s["cv_11"].clip(lower=1e-9)
    vrp = (vix - np.sqrt(f * 252 / H)).to_numpy()
    naive = (vix - np.sqrt(s["rw22"].clip(lower=1e-9) * 252 / H)).to_numpy()
    live = np.isfinite(s["z_11"].to_numpy())
    ok = np.flatnonzero(live & np.isfinite(s["target"].to_numpy()))
    ok = ok[ok + H < n]

    pos = pd.Series(np.where(vrp > 0, vrp, np.nan), index=idx)
    norm_vrp = pos.expanding().mean().shift(1).to_numpy()
    norm_var = f.where(np.isfinite(vrp)).expanding().median().shift(1).to_numpy()

    rules = {}
    rules["ALWAYS"] = (lambda d: 1.0, None)
    rules["INV_VAR"] = (lambda d: float(np.clip(norm_var[d] / f.iloc[d], 0, CAP)), None)
    rules["NAIVE"] = (lambda d: 1.0 if naive[d] > ENTRY else 0.0, naive)
    rules["BINARY"] = (lambda d: 1.0 if vrp[d] > ENTRY else 0.0, vrp)
    rules["LINEAR"] = (lambda d: float(np.clip(vrp[d] / norm_vrp[d], 0, CAP)) if vrp[d] > 0 else 0.0, vrp)
    rules["LINEAR_TH"] = (lambda d: float(np.clip(vrp[d] / norm_vrp[d], 0, CAP)) if vrp[d] > ENTRY else 0.0, vrp)

    book, rows = {}, []
    for name, (wfun, sig) in rules.items():
        w = np.array([wfun(d) for d in ok])
        r = np.array([roll_pnl(d, K, rv, sig, sig is not None, n) if wi > 0 else 0.0 for d, wi in zip(ok, w)])
        p = w * r
        book[name] = p
        eq = np.cumsum(p) / H
        dd = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))
        half = np.arange(len(p)) < len(p) // 2
        rows.append(dict(rule=name, sharpe=sharpe(p), sharpe_1st_half=sharpe(p[half]), sharpe_2nd_half=sharpe(p[~half]),
                         total=float(eq[-1]), max_dd=dd, calmar=float(eq[-1] / dd) if dd > 0 else np.nan,
                         worst_roll=float(p.min()), mean_weight=float(w.mean()), share_days_on=float(np.mean(w > 0)),
                         total_per_unit_weight=float(eq[-1] / w.mean())))
    m = pd.DataFrame(rows).set_index("rule")
    bk = pd.DataFrame(book, index=idx[ok])
    m.to_csv(OUT / "strategy_metrics.csv")
    bk.to_csv(OUT / "strategy_book.csv", index_label="date")
    print(m.round(3).to_string())
    figure(bk, m)


COL = {"ALWAYS": c.MUTED, "INV_VAR": c.AQUA, "NAIVE": c.ORANGE, "BINARY": c.INK, "LINEAR": c.BLUE, "LINEAR_TH": "#8a5cc2"}
LAB = {"ALWAYS": "Always short", "INV_VAR": "Vol-targeted short", "NAIVE": "Naive VRP (trailing RV)",
       "BINARY": "HAR-TCJ binary", "LINEAR": "HAR-TCJ scaled", "LINEAR_TH": "HAR-TCJ scaled > 2.6"}


KEEP = ["ALWAYS", "INV_VAR", "BINARY", "LINEAR"]
SHORT = {"ALWAYS": "Always short", "INV_VAR": "Vol-targeted", "BINARY": "HAR-TCJ binary", "LINEAR": "HAR-TCJ scaled"}
CAPITAL_K = 5.0  # initial capital per unit of maximum exposure, in strike units (absorbs RV = 6x strike variance)


def figure(bk: pd.DataFrame, m: pd.DataFrame) -> None:
    bk, m = bk[KEEP], m.loc[KEEP]
    eq = bk.cumsum() / H / CAPITAL_K * 100
    dd = eq - eq.cummax().clip(lower=0)
    fig = plt.figure(figsize=(7.0, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.75, 0.8])
    a = fig.add_subplot(gs[0, :])
    d = fig.add_subplot(gs[1, :], sharex=a)
    for k in KEEP:
        lw = 1.5 if k in ("BINARY", "LINEAR") else 1.0
        a.plot(eq.index, eq[k], color=COL[k], lw=lw, label=LAB[k])
        d.plot(dd.index, dd[k], color=COL[k], lw=lw)
    a.axhline(0, color=c.MUTED, lw=0.6)
    a.set_ylabel("Return on capital (%)")
    c.legend(a, 4)
    plt.setp(a.get_xticklabels(), visible=False)
    d.axhline(0, color=c.MUTED, lw=0.6)
    d.set_ylabel("Drawdown (%)")
    d.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    d.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    y = np.arange(len(KEEP))[::-1]
    axes = [a, d]
    vals = [("Sharpe ratio", m["sharpe"].to_numpy(), "{:.2f}"),
            ("Max drawdown (%)", m["max_dd"].to_numpy() / CAPITAL_K * 100, "{:.0f}%")]
    for j, (xlab, v, fmt) in enumerate(vals):
        b = fig.add_subplot(gs[2, j])
        b.barh(y, v, color=[COL[k] for k in KEEP], height=0.55, zorder=2)
        for yi, vi in zip(y, v):
            b.text(vi + v.max() * 0.02, yi, fmt.format(vi), va="center", ha="left", fontsize=7.2, color=c.INK_2)
        b.set_yticks(y, [SHORT[k] for k in KEEP], fontsize=7.5)
        b.tick_params(axis="y", length=0)
        b.set_xlim(0, v.max() * 1.22)
        b.set_xlabel(xlab)
        b.grid(axis="y", visible=False)
        b.grid(axis="x", visible=True, color=c.GRID, lw=0.5, zorder=0)
        b.spines["left"].set_visible(False)
        axes.append(b)
    for ax_, lab in zip(axes, "abcd"):
        ax_.text(-0.02 if lab in "ab" else -0.36, 1.0, f"({lab})", transform=ax_.transAxes, fontsize=8.5,
                 fontweight="bold", va="bottom", ha="right")
    c.save(fig, "05_strategy")
    print("return %", (eq.iloc[-1]).round(1).to_dict(), "maxdd %", (m["max_dd"] / CAPITAL_K * 100).round(1).to_dict())


if __name__ == "__main__":
    main()
