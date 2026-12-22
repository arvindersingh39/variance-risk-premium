"""Bekaert–Hoerova (2014) model 11 on SPY: real-time 22-day forecasts, variance premium, evaluation.

Pipeline (bhvrp package):
  bars    data/spy_1m.parquet → 5-minute regular-session bars (io.load_bars, io.daily_frame)
  daily   RV = Σ 5-minute r² + overnight², split into continuous C and significant jumps J
          (measures.separate_jumps: threshold bipower, C-Tz test at α = 0.999; overnight² goes to J)
  design  zoo.features.build_features: VIX²/12, RV(h), C(h), J(h) for h = 1, 5, 22 (monthly %²) and the target
          RV(22)_{t+22} = Σ_{j=1..22} RV_{t+j}
  model 11  RV(22)_{t+22} = b0 + b1 C(22) + b2 C(5) + b3 C(1) + b4 J(22) + b5 J(5) + b6 J(1)   (no implied vol)
  real time  refit at every month start on an expanding window of origins whose target has closed
          (≥ 252 of them), OLS (realtime.realtime_signals); VP = VIX²/12 − CV; z over a trailing 756 days.
Benchmarks on the same target: RW22 (the last 22 sessions' RV), VIX²/12, and 21-day ATM IV scaled to the
next 22 sessions ((100 IV)² · C22/365, C22 = calendar days to the 22nd following session).
Writes output/daily_measures.csv, output/signals.csv, output/coefficients.csv, output/metrics.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, OUT  # noqa: E402
import evaluation as ev  # noqa: E402
from bhvrp import io  # noqa: E402
from bhvrp.measures import separate_jumps  # noqa: E402
from bhvrp.realtime import realtime_causality, realtime_signals, signal_table  # noqa: E402
from bhvrp.zoo.features import build_features  # noqa: E402
from bhvrp.zoo.fit import fit_model  # noqa: E402
from bhvrp.zoo.registry import MODELS, design_matrix  # noqa: E402

H, MIN_OBS, Z_WINDOW, Z_MIN = 22, 252, 756, 126
BH_MODELS = (11,)
REGIMES = {"calm to Jun 2024": ("2000-01-01", "2024-06-30"), "Jul 2024–Jun 2025 shocks": ("2024-07-01", "2025-06-30"),
           "calm from Jul 2025": ("2025-07-01", "2100-01-01")}


def daily_measures():
    bars5 = io.load_bars(str(DATA / "spy_1m.parquet"))
    daily = io.daily_frame(bars5)
    vix = io.load_vix(str(DATA / "VIX_History.csv"), daily.index)
    dates = bars5.index.tz_localize(None).normalize()
    codes, _ = pd.factorize(dates, sort=False)
    sizes = np.bincount(codes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    out = {k: np.empty(len(daily)) for k in ("RV", "C", "J", "TBPV", "jump_z")}
    overnight = daily["ret_co"].fillna(0.0).to_numpy()
    op, cp = bars5["open"].to_numpy(), bars5["close"].to_numpy()
    for size in np.unique(sizes):  # sessions of equal length in one batch (as bhvrp.study)
        rows = np.flatnonzero(sizes == size)
        pos = starts[rows, None] + np.arange(size)
        closes = cp[pos]
        prev = np.column_stack([op[starts[rows]], closes[:, :-1]])
        m = separate_jumps(100 * np.log(closes / prev), overnight[rows])
        for k, v in (("RV", m.rv), ("C", m.c), ("J", m.j), ("TBPV", m.tbpv), ("jump_z", m.z)):
            out[k][rows] = v
    for k, v in out.items():
        daily[k] = v
    daily["ret"], daily["VIX"], daily["tbill"] = daily["ret_cc"], vix, 0.0
    return daily, vix


def coefficient_paths(features: pd.DataFrame) -> pd.DataFrame:
    """The real-time fits themselves: coefficients and NW(44) SEs at every month-start refit."""
    n = len(features)
    starts = np.flatnonzero(~features.index.to_period("M").duplicated())
    y_ok = features["target"].notna().to_numpy()
    rows = []
    for m in BH_MODELS:
        spec = MODELS[f"level_{m}"]
        usable = np.isfinite(design_matrix(spec, features)).all(axis=1) & y_ok
        for k in starts:
            mask = usable & (np.arange(n) <= k - H)
            if mask.sum() < MIN_OBS:
                continue
            fit = fit_model(spec, features, mask)
            names = ["const", *spec.regressors]
            rows.append(dict(model=m, refit=features.index[k].date(), nobs=fit.nobs, r2=fit.r2,
                             **{f"b_{c}": b for c, b in zip(names, fit.beta)},
                             **{f"se_{c}": s for c, s in zip(names, fit.se_nw)}))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily, vix = daily_measures()
    features = build_features(daily)
    target = features["target"]
    rt = realtime_signals(features, target, vix ** 2, models=BH_MODELS, min_obs=MIN_OBS)
    full = __import__("bhvrp.realtime", fromlist=["full_sample_signals"]).full_sample_signals(
        features, target, vix ** 2, models=BH_MODELS)
    sig = signal_table(full, rt, vix ** 2, z_window=Z_WINDOW, z_min=Z_MIN)
    causality = realtime_causality(features, target, vix ** 2, BH_MODELS, 0, min_obs=MIN_OBS)
    coefs = coefficient_paths(features)

    idx = features.index
    dates = idx.to_numpy(dtype="datetime64[D]")
    c22 = np.full(len(idx), np.nan)
    c22[:-H] = (dates[H:] - dates[:-H]) / np.timedelta64(1, "D")
    atm = pd.read_csv(DATA / "atm_iv21.csv", parse_dates=["date"]).set_index("date")["atm_iv21"].reindex(idx)
    s = pd.DataFrame({"target": target, "vix2_12": vix ** 2 / 12, "rw22": features["rv22"],
                      "atm22": (100 * atm) ** 2 * c22 / 365, "cv_11": rt["cv_11"],
                      "vp_11": rt["vp_11"], "z_11": sig["z_rt_11"], "cv_full_11": full["cv_11"]}, index=idx)
    s.index.name = "date"
    s.to_csv(OUT / "signals.csv")
    daily.to_csv(OUT / "daily_measures.csv")
    coefs.to_csv(OUT / "coefficients.csv", index=False)

    fc = {"Model 11": s["cv_11"], "ATM IV": s["atm22"], "VIX²/12": s["vix2_12"], "RW22": s["rw22"]}
    nonpos = {m: int((f <= 0).sum()) for m, f in fc.items()}
    common = (s["target"] > 0) & np.all([(f > 0) for f in fc.values()], axis=0)
    k = np.flatnonzero(common.to_numpy())
    a = s["target"].to_numpy()[k]
    base_q = ev.qlike_loss(a, s["rw22"].to_numpy()[k])
    blocks = k[::H]
    ab = s["target"].to_numpy()[blocks]
    base_b = np.log(ab / s["rw22"].to_numpy()[blocks]) ** 2
    dk = idx[k]
    res = {}
    for m, f in fc.items():
        f_, fb = f.to_numpy()[k], f.to_numpy()[blocks]
        e, eb = np.log(a / f_), np.log(ab / fb)
        r = dict(qlike=float(ev.qlike_loss(a, f_).mean()), log_rmse=float(np.sqrt(np.mean(e ** 2))),
                 bias_log=float(e.mean()), rmse_vol_points=float(np.sqrt(np.mean(
                     (np.sqrt(a * 252 / H) - np.sqrt(f_ * 252 / H)) ** 2))),
                 mz=ev.mincer_zarnowitz(a, f_, lags=H - 1), block_log_rmse=float(np.sqrt(np.mean(eb ** 2))),
                 by_regime={g: float(np.sqrt(np.mean(e[(dk >= lo) & (dk <= hi)] ** 2))) for g, (lo, hi) in REGIMES.items()})
        if m != "RW22":
            r["dm_qlike_vs_RW22"] = ev.dm_hln(ev.qlike_loss(a, f_), base_q, h=H)
            r["block_dm_vs_RW22"] = ev.dm_hln(eb ** 2, base_b, h=1)
        res[m] = r
    head = {"Model 11 vs ATM IV": ev.dm_hln(ev.qlike_loss(a, s["cv_11"].to_numpy()[k]),
                                            ev.qlike_loss(a, s["atm22"].to_numpy()[k]), h=H)}

    v2 = s["vix2_12"].to_numpy()[k]
    share = 1 - a / v2
    signals = {}
    for m in BH_MODELS:
        z = s[f"z_{m}"].to_numpy()[k]
        ok = np.isfinite(z)
        pos = np.where(z >= 1, 1.0, np.where(z <= -1, -1.0, 0.0))[ok]
        signals[f"Model {m}"] = dict(
            ic_share=ev.block_bootstrap_ic(share[ok], z[ok], block=H), ic_dollar=ev.block_bootstrap_ic((v2 - a)[ok], z[ok], block=H),
            pnl=ev.block_bootstrap_mean(pos * share[ok], block=H), rich_share=float(np.mean(pos == 1)),
            cheap_share=float(np.mean(pos == -1)), vp_negative_share=float(np.mean(s[f"vp_{m}"].to_numpy()[k] < 0)),
            z_days=int(ok.sum()))
    ok = np.isfinite(s["z_11"].to_numpy()[k])
    signals["Always short"] = dict(pnl=ev.block_bootstrap_mean(share[ok], block=H))

    notes = dict(sample=[str(idx[0].date()), str(idx[-1].date())], sessions=len(idx), common_days=int(len(k)),
                 blocks=int(len(blocks)), first=str(dk[0].date()), last=str(dk[-1].date()), min_obs=MIN_OBS,
                 z_window=Z_WINDOW, z_min=Z_MIN, non_positive_forecasts=nonpos, lookahead_max_abs_change=causality,
                 variance_shares=dict(continuous=float(daily["C"].sum() / daily["RV"].sum()),
                                      overnight=float((daily["ret_co"].fillna(0) ** 2).sum() / daily["RV"].sum())),
                 significant_jump_days=int((daily["J"] - daily["ret_co"].fillna(0) ** 2 > 1e-12).sum()))
    (OUT / "metrics.json").write_text(json.dumps(dict(forecasts=res, head_to_head=head, signals=signals, data_notes=notes),
                                                 indent=2, default=str) + "\n")

    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(pd.DataFrame({m: {"QLIKE": r["qlike"], "log RMSE": r["log_rmse"], "bias": r["bias_log"],
                                "RMSE vol": r["rmse_vol_points"], "MZ b": r["mz"]["beta"], "MZ R2": r["mz"]["r2"],
                                "DM p": r.get("dm_qlike_vs_RW22", {}).get("p", np.nan), "blk logRMSE": r["block_log_rmse"],
                                "blk DM p": r.get("block_dm_vs_RW22", {}).get("p", np.nan), **r["by_regime"]}
                            for m, r in res.items()}).T.to_string())
    print({kk: round(v["p"], 3) for kk, v in head.items()})
    fmt = lambda d: f"{d['ic']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"  # noqa: E731
    for m, v in signals.items():
        print(m, {kk: (fmt(x) if kk.startswith("ic_") else x) for kk, x in v.items()})
    print(json.dumps(notes, default=str))


if __name__ == "__main__":
    main()
