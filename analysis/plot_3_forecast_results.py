"""03_forecast_results: model 11 real-time 22-session forecasts on the 681 scored sessions (Jul 2023 – Mar 2026).
(a) forecast vs actual vol over the next 22 sessions (annualized); (b) daily QLIKE loss and its trailing
63-session mean; (c) daily log error ln(F/A) and its trailing 63-session log RMSE.
Full-sample means carry 95% Newey–West intervals (lag 44, for the 22-session target overlap); the log-RMSE
interval is the square root of the interval for the mean squared log error."""

from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

import common as c

COLOR = c.BLUE  # model 11 colour
W, LAG = 63, 44
BREAKS = ("2024-07-01", "2025-07-01")
vol = lambda x: np.sqrt(np.asarray(x, float) * 252 / 22)  # noqa: E731


def nw_ci(x: np.ndarray, lag: int = LAG) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    n, m = len(x), x.mean()
    e = x - m
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(s / n)
    return m, m - 1.96 * se, m + 1.96 * se


def main() -> None:
    c.setup_style()
    f = pd.read_csv(c.OUT / "benchmarks" / "har_forecasts.csv", parse_dates=["date"]).set_index("date")
    f = f[f["common"].astype(bool)]
    y, x = f["target"], f["cv_Model11"]
    ql = y / x - np.log(y / x) - 1
    le = np.log(x / y)
    t = f.index.to_numpy()
    q = nw_ci(ql.to_numpy())
    s2 = nw_ci((le ** 2).to_numpy())
    rm = tuple(np.sqrt(max(v, 0)) for v in s2)
    roll = np.sqrt((le ** 2).rolling(W).mean())

    fig, ax = c.figure(2, height_per_row=1.7)
    ax[0].plot(t, vol(y), color=c.INK, lw=1.0, label="Actual")
    ax[0].plot(t, vol(x), color=COLOR, lw=1.1, label="Model 11")
    ax[0].set_ylabel("Vol, next 22d (%)")
    c.legend(ax[0], 2)

    ax[1].plot(t, ql, color=c.MUTED, lw=0.6, label="Daily")
    ax[1].plot(t, ql.rolling(W).mean(), color=COLOR, lw=1.3, label=f"{W}d mean")
    ax[1].axhline(q[0], color=c.INK, lw=0.8, ls="--", label=f"Mean {q[0]:.3f}")
    ax[1].set_ylim(0, None)
    ax[1].set_ylabel("QLIKE")
    c.legend(ax[1], 3)

    for a, lab in zip(ax, "ab"):
        a.text(-0.075, 1.0, f"({lab})", transform=a.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    c.save(fig, "03_forecast_results")
    print(len(f), q, rm, le.mean())


if __name__ == "__main__":
    main()
