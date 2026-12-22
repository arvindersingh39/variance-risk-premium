"""Corsi's HAR as a benchmark for Bekaert–Hoerova model 11 on SPY.

Forecasters, all direct 22-day projections of RV(22)_{t+22} = Σ_{j=1..22} RV_{t+j} (monthly %²), on the
package's aggregates RV(1)_t = 22·RV_t, RV(5)_t, RV(22)_t (bhvrp.zoo.features.build_features):
  H1 HAR-level  RV(22)_{t+22} = β0 + βd RV(1)_t + βw RV(5)_t + βm RV(22)_t + ε          OLS (registry level_9)
  H2 HAR-log    log RV(22)_{t+22} = γ0 + γd log RV(1)_t + γw log RV(5)_t + γm log RV(22)_t + η   OLS in logs;
                level forecast exp(ŷ + ½ŝ²), ŝ² = mean in-window residual²
  H3 WLS-HAR    H1 by weighted least squares, weights 1/RV(22)_t (Clements–Preve WLSRV)
  Model 11      level HAR on C(h), J(h) (bhvrp level_11), the existing model
Real time, identical to bhvrp.realtime: refit on the first trading day k of each month over origins
d ≤ k − 22 (targets closed), at least 252 of them, the last valid fit carried between refits; the fit
forecasts every day of the month. Newey–West (44) standard errors on every fit.
Scored on the days where every forecast exists (RW22, VIX²/12, ATM IV, Model 11, HAR-level, HAR-log,
WLS-HAR): QLIKE, log RMSE, ratios to HAR-log and RW22, MZ (NW 21), DM–HLN (h = 22, NW 44) for the three
contrasts and vs RW22, a 90% Model Confidence Set (Hansen–Lunde–Nason, T_max, moving-block bootstrap of
QLIKE losses), by regime and on the 31 non-overlapping blocks. Premium: VIX²/12 − CV per realized
forecaster, z over 756 days, rank IC with the share kept (block bootstrap, block 22).
Checks (output/benchmarks/har_checks.json): synthetic recovery and lognormal correction, model 11 re-derived by
this loop and its QLIKE / log RMSE unchanged, no look-ahead, determinism, CSV/JSON round trips.
Writes output/benchmarks/{har_comparison.csv, har_dm.json, har_by_regime.csv, har_blocks.csv, premium_ic.csv,
har_coefficients.csv, har_forecasts.csv, har_checks.json}, report.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402
import evaluation as ev  # noqa: E402
from run_bh import H, MIN_OBS, REGIMES, Z_MIN, Z_WINDOW, daily_measures  # noqa: E402
from bhvrp.zoo.features import build_features  # noqa: E402
from bhvrp.zoo.fit import fit_model  # noqa: E402
from bhvrp.zoo.har_sim import population_projection, simulate_har  # noqa: E402
from bhvrp.zoo.ols import nw_cov  # noqa: E402
from bhvrp.zoo.registry import MODELS, design_matrix  # noqa: E402

RES = c.OUT / "benchmarks"
LAG_NW = 44
ALPHA_MCS = 0.10
FORECASTERS = ("RW22", "VIX2", "ATM", "Model11", "HAR_level", "HAR_log", "WLS_HAR")
LABEL = {"RW22": "RW22", "VIX2": "VIX²/12", "ATM": "ATM IV", "Model11": "Model 11", "HAR_level": "HAR-level",
         "HAR_log": "HAR-log", "WLS_HAR": "WLS-HAR"}


# ---- estimators ------------------------------------------------------------------------------

def fit_ols(X, y, w=None):
    """OLS (or WLS with weights w): β, NW(44) s.e., residual variance mean(η²), R²."""
    if w is None:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        u = y - X @ beta
        se = np.sqrt(np.clip(np.diag(nw_cov(X, u, LAG_NW)), 0, None))
    else:
        sw = np.sqrt(w)
        Xw, yw = X * sw[:, None], y * sw
        beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        u = y - X @ beta
        se = np.sqrt(np.clip(np.diag(nw_cov(Xw, yw - Xw @ beta, LAG_NW)), 0, None))
    return dict(beta=beta, se=se, s2=float(np.mean(u ** 2)), r2=float(1 - np.var(u) / np.var(y)), n=len(y))


def spec(name, feats):
    """Design X (constant first), fitting response, weights and the level forecast for one forecaster."""
    tgt = feats["target"].to_numpy()
    if name == "Model11":
        X = design_matrix(MODELS["level_11"], feats)
        return X, tgt, None, lambda f, Xr: Xr @ f["beta"]
    raw = feats[["rv1", "rv5", "rv22"]].to_numpy()
    if name == "HAR_level":
        return np.column_stack((np.ones(len(raw)), raw)), tgt, None, lambda f, Xr: Xr @ f["beta"]
    if name == "WLS_HAR":
        return (np.column_stack((np.ones(len(raw)), raw)), tgt, 1.0 / feats["rv22"].to_numpy(),
                lambda f, Xr: Xr @ f["beta"])
    if name == "HAR_log":
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.column_stack((np.ones(len(raw)), np.log(raw)))
            y = np.log(tgt)
        return X, y, None, lambda f, Xr: np.exp(Xr @ f["beta"] + 0.5 * f["s2"])
    raise ValueError(name)


def realtime(feats, name, min_obs=MIN_OBS, lag=H, refit_every=None):
    """Real-time forecasts on closed targets, last valid fit carried.

    refit_every=None (default): bhvrp.realtime._core's schedule, refits on the first trading day of each month.
    refit_every=N: refit on the first session with at least min_obs closed origins, then every N sessions; the
    forecast for day t uses the latest fit made on or before t. Each fit records its largest origin."""
    X, y, w, predict = spec(name, feats)
    n = len(feats)
    valid = np.isfinite(X).all(axis=1)
    usable = valid & np.isfinite(y)
    cv = np.full(n, np.nan)
    fits = []
    if refit_every is not None:
        closed = np.r_[np.zeros(lag), np.cumsum(usable)[:n - lag]] if n > lag else np.zeros(n)
        eligible = np.flatnonzero(closed >= min_obs)
        if not len(eligible):
            return cv, fits
        days = np.arange(eligible[0], n, int(refit_every))
        for i, k in enumerate(days):
            mask = usable & (np.arange(n) <= k - lag)
            f = fit_ols(X[mask], y[mask], None if w is None else w[mask])
            f["max_origin"] = int(np.flatnonzero(mask).max())
            end = days[i + 1] if i + 1 < len(days) else n
            rows = np.arange(k, end)[valid[k:end]]
            cv[rows] = predict(f, X[rows])
            fits.append((feats.index[k], k, f))
        return cv, fits
    starts = np.flatnonzero(~feats.index.to_period("M").duplicated())
    blocks = np.searchsorted(starts, np.arange(n), side="right") - 1
    for b in np.unique(blocks):
        for k in starts[:b + 1][::-1]:
            mask = usable & (np.arange(n) <= k - lag)
            if mask.sum() >= min_obs:
                f = fit_ols(X[mask], y[mask], None if w is None else w[mask])
                f["max_origin"] = int(np.flatnonzero(mask).max())
                rows = np.flatnonzero((blocks == b) & valid)
                cv[rows] = predict(f, X[rows])
                fits.append((feats.index[starts[b]], k, f))
                break
    return cv, fits


# ---- statistics ------------------------------------------------------------------------------

def mbb_indices(n, block, B, seed):
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    st = rng.integers(0, n - block + 1, size=(B, k))
    return (st[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]


def mcs(losses: dict, alpha=ALPHA_MCS, block=H, B=2000, seed=0):
    """Hansen–Lunde–Nason MCS with the T_max statistic; returns MCS p-values and elimination order."""
    names = list(losses)
    L = np.column_stack([losses[k] for k in names])
    idx = mbb_indices(len(L), block, B, seed)
    Lb = L[idx].mean(axis=1)  # B × m bootstrap mean losses
    lbar = L.mean(axis=0)
    alive = list(range(len(names)))
    pvals, order, running = {}, [], 0.0
    while len(alive) > 1:
        a = np.array(alive)
        dbar = lbar[a] - lbar[a].mean()
        db = Lb[:, a] - Lb[:, a].mean(axis=1, keepdims=True)
        var = np.mean((db - dbar) ** 2, axis=0)
        t = dbar / np.sqrt(var)
        tmax = t.max()
        tb = ((db - dbar) / np.sqrt(var)).max(axis=1)
        p = float(np.mean(tb >= tmax))
        running = max(running, p)
        worst = int(a[np.argmax(t)])
        if p >= alpha:
            break
        pvals[names[worst]] = running
        order.append(names[worst])
        alive.remove(worst)
    for i in alive:
        pvals[names[i]] = 1.0 if len(alive) == 1 else max(running, p)
    return dict(p_values=pvals, eliminated_in_order=order, survivors=[names[i] for i in alive], alpha=alpha)


def scores(a, f):
    e = np.log(a / f)
    return dict(qlike=float(ev.qlike_loss(a, f).mean()), log_rmse=float(np.sqrt(np.mean(e ** 2))), bias_log=float(e.mean()))


# ---- synthetic checks ------------------------------------------------------------------------

def synthetic_checks():
    out = {}
    coefs = dict(c=0.05, bd=0.4, bw=0.3, bm=0.2)
    pop = population_projection(coefs, seed=1)  # unscaled means: const, daily, weekly mean, monthly mean
    path = simulate_har(500_000, coefs, seed=2)
    df = pd.DataFrame({"RV": path, "C": path, "J": 0.0 * path, "ret": 0.0 * path, "VIX": 0.0 * path + 20})
    f = build_features(df)
    X, y, _, _ = spec("HAR_level", f)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    fit = fit_ols(X[ok], y[ok])
    planted = np.array([pop[0], pop[1] / 22, pop[2] / 22, pop[3] / 22])  # rv1 = 22·RV, rv5 = 22·mean5, rv22 = 22·mean22
    rel = np.abs(fit["beta"] / planted - 1)
    out["har_level_recovery"] = dict(planted_population_projection=planted.tolist(), estimated=fit["beta"].tolist(),
                                     max_relative_error=float(rel.max()), passes_10pct=bool(rel.max() < 0.10),
                                     days=len(path), note="planted = million-day population projection (bhvrp har_sim)")
    # log model: planted log coefficients on regressors from a log-HAR daily path (the level HAR path above is
    # too smooth in logs to identify them); x_t = 0.4 x_{t-1} + 0.35 mean5 + 0.2 mean22 + 0.4 ε, RV = exp(x)
    rng = np.random.default_rng(3)
    nlog = 60_000
    x = np.zeros(nlog + 522)
    for t in range(22, len(x)):
        x[t] = -0.3 * 0.05 + 0.4 * x[t - 1] + 0.35 * x[t - 5:t].mean() + 0.2 * x[t - 22:t].mean() + 0.4 * rng.normal()
    rvl = np.exp(x[522:])
    fl_ = build_features(pd.DataFrame({"RV": rvl, "C": rvl, "J": 0 * rvl, "ret": 0 * rvl, "VIX": 0 * rvl + 20}))
    raw = fl_[["rv1", "rv5", "rv22"]].to_numpy()
    okl = np.isfinite(raw).all(axis=1)
    Xl = np.column_stack((np.ones(okl.sum()), np.log(raw[okl])))
    g = np.array([0.4, 0.15, 0.30, 0.45])
    s_true = 0.35
    yl = Xl @ g + rng.normal(0, s_true, okl.sum())
    fl = fit_ols(Xl, yl)
    relg = np.abs(fl["beta"] / g - 1)
    yhat = Xl @ fl["beta"]
    lvl = np.exp(yhat + 0.5 * fl["s2"])
    mc = np.exp(yhat[:, None] + rng.normal(0, np.sqrt(fl["s2"]), (len(yhat), 200))).mean(axis=1)
    out["har_log_recovery"] = dict(planted=g.tolist(), estimated=fl["beta"].tolist(), max_relative_error=float(relg.max()),
                                   passes_10pct=bool(relg.max() < 0.10), s2_planted=s_true ** 2, s2_estimated=fl["s2"],
                                   level_vs_monte_carlo_mean_ratio=float(lvl.mean() / mc.mean()),
                                   passes_2pct=bool(abs(lvl.mean() / mc.mean() - 1) < 0.02))
    Y = np.exp(yl)
    no_corr = np.exp(yhat)
    mz_with = ev.mincer_zarnowitz(Y, lvl, lags=0)
    mz_without = ev.mincer_zarnowitz(Y, no_corr, lags=0)
    perfect = np.exp(Xl @ g + 0.5 * s_true ** 2)
    mz_perfect = ev.mincer_zarnowitz(Y, perfect, lags=0)
    out["lognormal_correction"] = dict(
        qlike_with=float(ev.qlike_loss(Y, lvl).mean()), qlike_without=float(ev.qlike_loss(Y, no_corr).mean()),
        without_is_worse=bool(ev.qlike_loss(Y, no_corr).mean() > ev.qlike_loss(Y, lvl).mean()),
        mean_forecast_over_mean_realized_with=float(lvl.mean() / Y.mean()),
        mean_forecast_over_mean_realized_without=float(no_corr.mean() / Y.mean()),
        mz_with=mz_with, mz_without=mz_without, perfect_information_mz=mz_perfect,
        note="Without ½ŝ² the forecast is biased low by exp(−ŝ²/2); regressing realized on it gives MZ slope "
             "exp(ŝ²/2) > 1 (the plan's 'slope < 1' has the sign reversed: an under-forecast raises the slope).")
    wfit = fit_ols(X[ok], y[ok], np.ones(ok.sum()))
    out["wls_equals_ols_with_constant_weights"] = float(np.max(np.abs(wfit["beta"] - fit["beta"])))
    return out


# ---- main ------------------------------------------------------------------------------------

def run_all(daily):
    feats = build_features(daily)
    cvs, fitlog = {}, {}
    for name in ("Model11", "HAR_level", "HAR_log", "WLS_HAR"):
        cvs[name], fitlog[name] = realtime(feats, name)
    return feats, cvs, fitlog


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    checks = dict(synthetic=synthetic_checks())
    daily, vix = daily_measures()
    feats, cvs, fitlog = run_all(daily)
    s = pd.read_csv(c.OUT / "signals.csv", parse_dates=["date"]).set_index("date")
    assert s.index.equals(feats.index)
    idx = feats.index
    tgt = feats["target"].to_numpy()
    fc = {"RW22": s["rw22"].to_numpy(), "VIX2": s["vix2_12"].to_numpy(), "ATM": s["atm22"].to_numpy(), **cvs}

    # fairness: this loop re-derives model 11 exactly; bhvrp's level_9 fit equals HAR-level's
    checks["model11_loop_vs_bhvrp_max_abs_diff"] = float(np.nanmax(np.abs(cvs["Model11"] - s["cv_11"].to_numpy())))
    last_k = fitlog["HAR_level"][-1][1]
    X9 = design_matrix(MODELS["level_9"], feats)
    m9 = np.isfinite(X9).all(axis=1) & np.isfinite(tgt) & (np.arange(len(idx)) <= last_k - H)
    b9 = fit_model(MODELS["level_9"], feats, m9).beta  # registry order: const, rv22, rv5, rv1
    checks["har_level_vs_bhvrp_level9_beta_max_abs_diff"] = float(np.max(np.abs(
        b9[[0, 3, 2, 1]] - fitlog["HAR_level"][-1][2]["beta"])))

    common = (tgt > 0) & np.all([np.isfinite(fc[k]) & (fc[k] > 0) for k in FORECASTERS], axis=0)
    nonpos = {k: int(np.sum(np.isfinite(fc[k]) & (fc[k] <= 0))) for k in FORECASTERS}
    k_ = np.flatnonzero(common)
    a = tgt[k_]
    m = json.loads((c.OUT / "metrics.json").read_text())
    s11 = scores(a, fc["Model11"][k_])
    checks["model11_reproduced"] = dict(qlike=s11["qlike"], log_rmse=s11["log_rmse"],
                                        reported_qlike=m["forecasts"]["Model 11"]["qlike"],
                                        reported_log_rmse=m["forecasts"]["Model 11"]["log_rmse"],
                                        identical=bool(np.isclose(s11["qlike"], m["forecasts"]["Model 11"]["qlike"], rtol=0, atol=1e-12)
                                                       and np.isclose(s11["log_rmse"], m["forecasts"]["Model 11"]["log_rmse"], rtol=0, atol=1e-12)),
                                        common_days=int(len(k_)), reported_common_days=m["data_notes"]["common_days"])

    lq = {k: ev.qlike_loss(a, fc[k][k_]) for k in FORECASTERS}
    mc = mcs(lq)
    base_log, base_rw = lq["HAR_log"].mean(), lq["RW22"].mean()
    rows = []
    for k in FORECASTERS:
        sc = scores(a, fc[k][k_])
        mz = ev.mincer_zarnowitz(a, fc[k][k_], lags=H - 1)
        rows.append(dict(forecaster=LABEL[k], key=k, qlike=sc["qlike"], log_rmse=sc["log_rmse"], bias_log=sc["bias_log"],
                         qlike_ratio_to_HAR_log=sc["qlike"] / base_log, qlike_ratio_to_RW22=sc["qlike"] / base_rw,
                         mz_alpha=mz["alpha"], mz_beta=mz["beta"], mz_se_beta=mz["se_beta"], mz_r2=mz["r2"],
                         mcs_p_value=mc["p_values"][k], in_mcs_90=k in mc["survivors"]))
    comp = pd.DataFrame(rows)
    comp.to_csv(RES / "har_comparison.csv", index=False, float_format="%.17g")

    contrasts = {"jump separation: Model 11 vs HAR-level": ("Model11", "HAR_level"),
                 "log estimator: HAR-log vs HAR-level": ("HAR_log", "HAR_level"),
                 "benchmark: Model 11 vs HAR-log": ("Model11", "HAR_log"),
                 "robust weighting: WLS-HAR vs HAR-level": ("WLS_HAR", "HAR_level"),
                 "WLS-HAR vs HAR-log": ("WLS_HAR", "HAR_log")}
    dm = {name: ev.dm_hln(lq[x], lq[y], h=H, lags=LAG_NW) for name, (x, y) in contrasts.items()}
    dm.update({f"{LABEL[k]} vs RW22": ev.dm_hln(lq[k], lq["RW22"], h=H, lags=LAG_NW)
               for k in FORECASTERS if k != "RW22"})
    dm_out = dict(note="DM–HLN, h = 22, Newey–West 44 lags, QLIKE losses; negative stat = first forecaster better",
                  contrasts=dm, mcs=mc)
    (RES / "har_dm.json").write_text(json.dumps(dm_out, indent=2, default=float) + "\n")

    dk = idx[k_]
    reg_rows = []
    for g, (lo, hi) in REGIMES.items():
        w = (dk >= lo) & (dk <= hi)
        for k in FORECASTERS:
            sc = scores(a[w], fc[k][k_][w])
            reg_rows.append(dict(regime=g, forecaster=LABEL[k], days=int(w.sum()), **sc,
                                 qlike_ratio_to_HAR_log=sc["qlike"] / lq["HAR_log"][w].mean()))
        for name, (x, y) in list(contrasts.items())[:3]:
            d = ev.dm_hln(lq[x][w], lq[y][w], h=H, lags=LAG_NW)
            reg_rows.append(dict(regime=g, forecaster=f"DM {name}", days=int(w.sum()), qlike=d["stat"], log_rmse=d["p"]))
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(RES / "har_by_regime.csv", index=False, float_format="%.17g")

    b = k_[::H]
    ab = tgt[b]
    blk = []
    for k in FORECASTERS:
        e = np.log(ab / fc[k][b])
        blk.append(dict(forecaster=LABEL[k], blocks=len(b), qlike=float(ev.qlike_loss(ab, fc[k][b]).mean()),
                        log_rmse=float(np.sqrt(np.mean(e ** 2))),
                        dm_qlike_vs_HAR_log_p=np.nan if k == "HAR_log" else
                        ev.dm_hln(ev.qlike_loss(ab, fc[k][b]), ev.qlike_loss(ab, fc["HAR_log"][b]), h=1)["p"]))
    blocks = pd.DataFrame(blk)
    blocks.to_csv(RES / "har_blocks.csv", index=False, float_format="%.17g")

    v2 = s["vix2_12"].to_numpy()
    share = 1 - tgt / v2
    zs = {}
    for k in ("Model11", "HAR_level", "HAR_log", "WLS_HAR", "RW22"):
        vp = pd.Series(v2 - fc[k], index=idx)
        roll = vp.rolling(Z_WINDOW, min_periods=Z_MIN)
        sd = roll.std(ddof=0)
        zs[k] = ((vp - roll.mean()) / sd).where(sd > 0).to_numpy()
    zok = np.all([np.isfinite(zs[k][k_]) for k in zs], axis=0)
    ic = []
    for k, z in zs.items():
        r = ev.block_bootstrap_ic(share[k_][zok], z[k_][zok], block=H)
        ic.append(dict(forecaster=LABEL[k], days=int(zok.sum()), ic_share_kept=r["ic"], lo=r["lo"], hi=r["hi"],
                       qlike=float(lq[k].mean())))
    pic = pd.DataFrame(ic)
    pic.to_csv(RES / "premium_ic.csv", index=False, float_format="%.17g")
    checks["z_matches_run_bh_for_model11"] = float(np.nanmax(np.abs(zs["Model11"] - s["z_11"].to_numpy())))

    coef_rows = []
    names = {"Model11": ["const", "c22", "c5", "c1", "j22", "j5", "j1"]}
    for k in ("Model11", "HAR_level", "HAR_log", "WLS_HAR"):
        nm = names.get(k, ["const", "log_rv1", "log_rv5", "log_rv22"] if k == "HAR_log" else ["const", "rv1", "rv5", "rv22"])
        for month, origin_k, f in fitlog[k]:
            coef_rows.append(dict(forecaster=LABEL[k], month=month.date(), refit_origin=idx[origin_k].date(), nobs=f["n"],
                                  r2=f["r2"], s2=f["s2"], **{f"b_{x}": v for x, v in zip(nm, f["beta"])},
                                  **{f"se_{x}": v for x, v in zip(nm, f["se"])}))
    coefs = pd.DataFrame(coef_rows).drop_duplicates(subset=["forecaster", "refit_origin"])
    coefs.to_csv(RES / "har_coefficients.csv", index=False, float_format="%.17g")
    pd.DataFrame({"target": tgt, **{f"cv_{k}": fc[k] for k in FORECASTERS}, **{f"z_{k}": v for k, v in zs.items()},
                  "common": common}, index=pd.Index(idx.date, name="date")).to_csv(RES / "har_forecasts.csv",
                                                                                  float_format="%.17g")

    # no look-ahead: perturb every input after d, rebuild, refit; forecasts at d must be bit-identical
    rng = np.random.default_rng(11)
    look = []
    for d in k_[:: max(1, len(k_) // 5)][:5]:
        pert = daily.copy()
        later = np.arange(len(pert)) > d
        for col in ("RV", "C", "J", "VIX"):
            pert.loc[later, col] = pert.loc[later, col].to_numpy() * rng.uniform(0.3, 3.0, later.sum())
        pert.loc[later, "ret"] = rng.normal(0, 2, later.sum())
        _, cv2, _ = run_all(pert)
        look.append(dict(date=str(idx[d].date()), **{k: bool(cv2[k][d] == cvs[k][d]) for k in cv2}))
    checks["no_lookahead"] = look
    checks["no_lookahead_all_identical"] = bool(all(all(v for kk, v in r.items() if kk != "date") for r in look))
    starts = set(idx[np.flatnonzero(~idx.to_period("M").duplicated())])
    checks["refits_only_on_month_starts"] = bool(all(idx[kk] - pd.Timedelta(0) == idx[kk] and
                                                     (pd.Timestamp(month) in starts) for k in fitlog for month, kk, _ in fitlog[k]))
    # determinism and round trips
    _, cv3, _ = run_all(daily)
    checks["deterministic"] = bool(all(np.array_equal(cv3[k], cvs[k], equal_nan=True) for k in cvs))
    back = pd.read_csv(RES / "har_comparison.csv", float_precision="round_trip")
    checks["csv_round_trip"] = bool(np.array_equal(back["qlike"].to_numpy(), comp["qlike"].to_numpy()))
    checks["json_round_trip"] = bool(json.loads((RES / "har_dm.json").read_text())["contrasts"]["benchmark: Model 11 vs HAR-log"]["p"]
                                     == dm["benchmark: Model 11 vs HAR-log"]["p"])
    checks["non_positive_forecasts"] = nonpos
    checks["evaluation"] = dict(common_days=int(len(k_)), first=str(dk[0].date()), last=str(dk[-1].date()), blocks=int(len(b)),
                                premium_ic_days=int(zok.sum()))
    (RES / "har_checks.json").write_text(json.dumps(checks, indent=2, default=float) + "\n")

    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(comp.drop(columns="key").to_string(index=False))
        print(pd.DataFrame({k2: {"stat": v["stat"], "p": v["p"]} for k2, v in dm.items()}).T.to_string())
        print("MCS", json.dumps(mc, default=float))
        print(reg.to_string(index=False))
        print(blocks.to_string(index=False))
        print(pic.to_string(index=False))
        print(coefs.groupby("forecaster").tail(1).T.to_string())
    print(json.dumps(checks, indent=1, default=float))
    report(comp, dm, mc, reg, blocks, pic, checks, coefs)


def report(comp, dm, mc, reg, blocks, pic, checks, coefs) -> None:
    C = comp.set_index("key")
    def verdict(name, x, y):
        d = dm[name]
        better = LABEL[x] if d["stat"] < 0 else LABEL[y]
        sig = "significant at 5%" if d["p"] < 0.05 else ("significant at 10%" if d["p"] < 0.10 else "not significant")
        return (f"{better} has the lower QLIKE ({C.loc[x, 'qlike']:.3f} vs {C.loc[y, 'qlike']:.3f}); "
                f"DM t = {d['stat']:.2f}, p = {d['p']:.2f} ({sig}).")
    lines = ["# HAR benchmark vs Bekaert–Hoerova model 11 (SPY)", "",
             f"{checks['evaluation']['common_days']} common sessions {checks['evaluation']['first']} to "
             f"{checks['evaluation']['last']} ({checks['evaluation']['blocks']} non-overlapping 22-day blocks); every "
             "forecaster refitted on the first trading day of each month over origins whose 22-day target has closed "
             "(≥ 252), exactly as model 11.", "",
             "| Forecaster | QLIKE | log RMSE | QLIKE / HAR-log | QLIKE / RW22 | MZ α | MZ β | MZ R² | MCS p | in 90% MCS |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r['forecaster']} | {r['qlike']:.3f} | {r['log_rmse']:.3f} | {r['qlike_ratio_to_HAR_log']:.2f} | "
                     f"{r['qlike_ratio_to_RW22']:.2f} | {r['mz_alpha']:.2f} | {r['mz_beta']:.2f} | {r['mz_r2']:.2f} | "
                     f"{r['mcs_p_value']:.2f} | {'yes' if r['in_mcs_90'] else 'no'} |")
    lines += ["", "## The three verdicts", "",
              f"1. **Jump separation (Model 11 vs HAR-level):** {verdict('jump separation: Model 11 vs HAR-level', 'Model11', 'HAR_level')}",
              f"2. **Log estimator (HAR-log vs HAR-level):** {verdict('log estimator: HAR-log vs HAR-level', 'HAR_log', 'HAR_level')}",
              f"3. **Benchmark (Model 11 vs HAR-log):** {verdict('benchmark: Model 11 vs HAR-log', 'Model11', 'HAR_log')}",
              f"   Robust weighting (WLS-HAR vs HAR-level): {verdict('robust weighting: WLS-HAR vs HAR-level', 'WLS_HAR', 'HAR_level')}",
              "", "## By regime (QLIKE)", "", "| Regime | " + " | ".join(LABEL[k] for k in FORECASTERS) + " |",
              "|---|" + "---|" * len(FORECASTERS)]
    for g in REGIMES:
        rr = reg[(reg["regime"] == g) & ~reg["forecaster"].str.startswith("DM")].set_index("forecaster")
        lines.append(f"| {g} | " + " | ".join(f"{rr.loc[LABEL[k], 'qlike']:.3f}" for k in FORECASTERS) + " |")
    lines += ["", "## Premium timing (rank IC of the premium z-score with the share of implied variance kept)", "",
              "| Forecaster | QLIKE | IC | 95% CI |", "|---|---|---|---|"]
    for _, r in pic.iterrows():
        lines.append(f"| {r['forecaster']} | {r['qlike']:.3f} | {r['ic_share_kept']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] |")
    lines += ["", "## Checks", "",
              f"- Synthetic HAR-level recovery of the million-day projection: max relative error "
              f"{checks['synthetic']['har_level_recovery']['max_relative_error']:.1%} (limit 10%).",
              f"- Synthetic HAR-log: coefficient error {checks['synthetic']['har_log_recovery']['max_relative_error']:.1%}; "
              f"exp(ŷ + ½ŝ²) / Monte Carlo mean = {checks['synthetic']['har_log_recovery']['level_vs_monte_carlo_mean_ratio']:.4f}.",
              f"- Lognormal correction: QLIKE {checks['synthetic']['lognormal_correction']['qlike_with']:.4f} with vs "
              f"{checks['synthetic']['lognormal_correction']['qlike_without']:.4f} without; MZ slope without = "
              f"{checks['synthetic']['lognormal_correction']['mz_without']['beta']:.3f} (> 1: the plan's 'slope < 1' has the "
              "sign reversed); perfect-information MZ (α, β) = "
              f"({checks['synthetic']['lognormal_correction']['perfect_information_mz']['alpha']:.3f}, "
              f"{checks['synthetic']['lognormal_correction']['perfect_information_mz']['beta']:.3f}).",
              f"- Model 11 re-derived by the HAR loop: max |Δ| {checks['model11_loop_vs_bhvrp_max_abs_diff']:.1e}; reported "
              f"QLIKE {checks['model11_reproduced']['qlike']:.3f} / log RMSE {checks['model11_reproduced']['log_rmse']:.3f} "
              f"unchanged: {checks['model11_reproduced']['identical']}.",
              f"- HAR-level equals bhvrp's registry level_9 fit: max |Δβ| {checks['har_level_vs_bhvrp_level9_beta_max_abs_diff']:.1e}.",
              f"- No look-ahead (5 dates, all forecasters bit-identical with every later input perturbed): "
              f"{checks['no_lookahead_all_identical']}; deterministic: {checks['deterministic']}; CSV/JSON round trips: "
              f"{checks['csv_round_trip'] and checks['json_round_trip']}."]
    (RES / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
