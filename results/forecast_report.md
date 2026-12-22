# HAR benchmark vs Bekaert–Hoerova model 11 (SPY)

681 common sessions 2023-07-03 to 2026-03-19 (31 non-overlapping 22-day blocks); every forecaster refitted on the first trading day of each month over origins whose 22-day target has closed (≥ 252), exactly as model 11.

| Forecaster | QLIKE | log RMSE | QLIKE / HAR-log | QLIKE / RW22 | MZ α | MZ β | MZ R² | MCS p | in 90% MCS |
|---|---|---|---|---|---|---|---|---|---|
| RW22 | 0.308 | 0.709 | 1.24 | 1.00 | 15.50 | 0.25 | 0.06 | 0.29 | yes |
| VIX²/12 | 0.248 | 0.736 | 1.00 | 0.81 | 4.48 | 0.62 | 0.15 | 0.29 | yes |
| ATM IV | 0.216 | 0.594 | 0.87 | 0.70 | 2.60 | 0.94 | 0.18 | 0.29 | yes |
| Model 11 | 0.218 | 0.601 | 0.88 | 0.71 | 5.36 | 0.82 | 0.17 | 0.29 | yes |
| HAR-level | 0.275 | 0.696 | 1.11 | 0.89 | 11.98 | 0.40 | 0.07 | 0.29 | yes |
| HAR-log | 0.248 | 0.624 | 1.00 | 0.81 | 7.12 | 0.73 | 0.12 | 0.29 | yes |
| WLS-HAR | 0.257 | 0.649 | 1.04 | 0.84 | 11.84 | 0.44 | 0.08 | 0.29 | yes |

## The three verdicts

1. **Jump separation (Model 11 vs HAR-level):** Model 11 has the lower QLIKE (0.218 vs 0.275); DM t = -2.15, p = 0.03 (significant at 5%).
2. **Log estimator (HAR-log vs HAR-level):** HAR-log has the lower QLIKE (0.248 vs 0.275); DM t = -1.35, p = 0.18 (not significant).
3. **Benchmark (Model 11 vs HAR-log):** Model 11 has the lower QLIKE (0.218 vs 0.248); DM t = -1.31, p = 0.19 (not significant).
   Robust weighting (WLS-HAR vs HAR-level): WLS-HAR has the lower QLIKE (0.257 vs 0.275); DM t = -1.42, p = 0.16 (not significant).

## By regime (QLIKE)

| Regime | RW22 | VIX²/12 | ATM IV | Model 11 | HAR-level | HAR-log | WLS-HAR |
|---|---|---|---|---|---|---|---|
| calm to Jun 2024 | 0.063 | 0.120 | 0.064 | 0.063 | 0.065 | 0.054 | 0.053 |
| Jul 2024–Jun 2025 shocks | 0.677 | 0.404 | 0.457 | 0.447 | 0.575 | 0.561 | 0.578 |
| calm from Jul 2025 | 0.138 | 0.211 | 0.095 | 0.116 | 0.153 | 0.085 | 0.097 |

## Premium timing (rank IC of the premium z-score with the share of implied variance kept)

| Forecaster | QLIKE | IC | 95% CI |
|---|---|---|---|
| Model 11 | 0.218 | +0.23 | [+0.02, +0.44] |
| HAR-level | 0.275 | +0.08 | [-0.11, +0.31] |
| HAR-log | 0.248 | +0.18 | [-0.02, +0.38] |
| WLS-HAR | 0.257 | +0.16 | [-0.03, +0.36] |
| RW22 | 0.308 | +0.23 | [+0.04, +0.41] |

## Checks

- Synthetic HAR-level recovery of the million-day projection: max relative error 1.3% (limit 10%).
- Synthetic HAR-log: coefficient error 1.7%; exp(ŷ + ½ŝ²) / Monte Carlo mean = 1.0000.
- Lognormal correction: QLIKE 0.0614 with vs 0.0633 without; MZ slope without = 1.057 (> 1: the plan's 'slope < 1' has the sign reversed); perfect-information MZ (α, β) = (0.212, 0.989).
- Model 11 re-derived by the HAR loop: max |Δ| 2.8e-14; reported QLIKE 0.218 / log RMSE 0.601 unchanged: True.
- HAR-level equals bhvrp's registry level_9 fit: max |Δβ| 3.6e-15.
- No look-ahead (5 dates, all forecasters bit-identical with every later input perturbed): True; deterministic: True; CSV/JSON round trips: True.
