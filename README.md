# Harvesting the Variance Risk Premium (Selectively)

[![CI](https://github.com/arvindersingh39/variance-risk-premium/actions/workflows/ci.yml/badge.svg)](https://github.com/arvindersingh39/variance-risk-premium/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Selling volatility earns a premium on most days and loses heavily in shocks. This project forecasts
the realized variance of the next 22 trading days on SPY, compares it with the variance priced into
options, and sells variance only when the forecast premium is large.

*By Arvinder Singh. My part of a larger team project; this page follows the presentation.*

## 1. Variance risk premia

The variance risk premium (VRP) is the gap between the variance implied by option prices and the
variance that is later realized. Shaded areas are periods when at-the-money implied volatility was
above the volatility realized over the next 22 sessions.

![Implied volatility against the volatility realized over the next 22 sessions](figures/01_variance_risk_premium.png)

## 2. Timing the VRP

- **The premium is usually there:** $\sigma^2_{IV} - \sigma^2_{RV} > 0$ on 71% of days.
- **Losses cluster in shocks,** such as August 2024 and April 2025.
- **So the trade needs a conditional view** of when the premium is worth selling.

## 3. The idea

- **Entry and exit:** trade only when the premium is high.
- **Sizing:** scale the position to the forecast premium.
- **Risk:** losses are larger when the forecast is close to implied volatility.

All three need a good enough forecast of $\sigma^2_{RV}$, the variance that will be realized.

## 4. The simplest model

Today's variance already says a lot about the next 22 sessions. Its continuous part $C_t$ (left), with
jumps and overnight gaps removed, is a slightly better predictor than total realized variance (right):
a correlation of 0.61 against 0.57 in logs. That motivates modelling the parts separately.

![Today's variance against the variance of the next 22 sessions](figures/02_simplest_model.png)

## 5. HAR-TCJ

The forecast is a heterogeneous autoregression on continuous variance $C$ and jump variance $J$ over
the last day, week and month. It is model 11 of Bekaert and Hoerova (2014), and it uses no option
prices, so the premium compares the market's price with a purely statistical forecast.

```math
\begin{aligned}
RV_{(22),t+22} = \beta_0 &+ \beta_{C,1}\,22\,C_t + \beta_{C,5}\,\frac{22}{5}\sum_{i=0}^{4} C_{t-i} + \beta_{C,22}\sum_{i=0}^{21} C_{t-i} \\
&+ \beta_{J,1}\,22\,(J_t + o_t^2) + \beta_{J,5}\,\frac{22}{5}\sum_{i=0}^{4} (J_{t-i} + o_{t-i}^2) + \beta_{J,22}\sum_{i=0}^{21} (J_{t-i} + o_{t-i}^2) + \varepsilon_{t+22}
\end{aligned}
```

The target is the variance of the next 22 sessions, and each day's variance has three parts:

```math
RV_{(22),t+22} = \sum_{i=1}^{22}\left(C_{t+i} + J_{t+i} + o_{t+i}^2\right)
```

```math
C_t = \begin{cases} \sum_{j=1}^{78} r_{t,j}^2 & z_t \le \Phi^{-1}(0.999) \\ TBPV_t & z_t > \Phi^{-1}(0.999) \end{cases}
\qquad
J_t = \mathbf{1}\{z_t > \Phi^{-1}(0.999)\}\,\max\Big(\sum_{j=1}^{78} r_{t,j}^2 - TBPV_t,\ 0\Big)
```

Here $r_{t,j}$ are the 78 five-minute returns of the session in percent, and $o_t$ is the overnight
return. $TBPV_t$ is threshold bipower variation, an estimate of variance that ignores jumps, and
$z_t$ is the jump test of Corsi, Pirino and Renò (2010). The paper counts any excess over $TBPV_t$ as
a jump; this version counts only significant ones, because the paper's rule also finds jumps on most
simulated days that have none.

## 6. Regression fit and testing

- **Data:** April 2022 to April 2026, five-minute returns plus overnight gaps.
- **Estimation:** OLS on an expanding window, refitted monthly. Refitting weekly or daily makes the
  forecast slightly noisier and no more accurate.
- **Warm start:** at least 252 days before the first forecast.
- **No look-ahead:** each fit uses only days whose 22-day outcome is already known. Changing all later
  data leaves every forecast unchanged.
- **Forecast:** every day, with the latest coefficients.
- **Test set:** 681 days, which contain 31 non-overlapping 22-day blocks.

## 7. Results

**The forecast tracks calm periods well and lags the start of a shock.** (a) Forecast against actual
volatility. "Model 11" is HAR-TCJ. (b) The daily QLIKE loss, where lower is better.

![Forecast against actual volatility, and the forecast loss over time](figures/03_forecast_results.png)

**HAR-TCJ matches implied volatility without using option prices:**

| Forecast | Based on | QLIKE | QLIKE / HAR | log RMSE | MZ β | MZ R² |
|---|---|---|---|---|---|---|
| **HAR-TCJ** | **C/J split, levels** | **0.218** | **0.79** | **0.601** | **0.82** | **0.17** |
| HAR (Corsi) | RV, levels | 0.275 | 1.00 | 0.696 | 0.40 | 0.07 |
| log-HAR | RV, logs | 0.248 | 0.90 | 0.624 | 0.73 | 0.12 |
| WLS-HAR | RV, weighted | 0.257 | 0.93 | 0.649 | 0.44 | 0.08 |
| ATM IV | implied, 22 days | 0.216 | 0.79 | 0.594 | 0.94 | 0.18 |
| VIX²/12 | implied, 30 days | 0.248 | 0.90 | 0.736 | 0.62 | 0.15 |
| RW22 | last 22 sessions | 0.308 | 1.12 | 0.709 | 0.25 | 0.06 |

*MZ is the Mincer–Zarnowitz regression of actual on forecast; a perfect forecast has β = 1.*

Splitting out jumps improves significantly on the standard HAR (Diebold–Mariano p = 0.03). The
advantage over log-HAR (p = 0.19) and the small gap to ATM IV (p = 0.94) are not significant, and with
31 independent blocks no forecast can be ruled out as the best.

**The forecast premium gets the sign right on 80% of days.** (a) Forecast and realized premium, VIX
minus volatility. (b) Realized on forecast. (c) The error has a long left tail, which is the shocks.

![Forecast against realized variance risk premium](figures/04_forecast_vs_realized_premium.png)

## 8. Strategy

| | |
|---|---|
| **Instrument** | Short monthly variance swaps on the S&P 500 |
| **Strike** | VIX²/12 on the day of sale |
| **Floating leg** | Variance realized over the next 22 sessions |
| **Entry** | Forecast VRP > 2.6 volatility points |
| **Exit** | Forecast VRP ≤ 0 |

![Returns, drawdowns, Sharpe ratios and maximum drawdowns of the four rules](figures/05_strategy.png)

| Rule | Sharpe ratio | Maximum drawdown |
|---|---|---|
| Always short | 0.60 | 71% |
| Volatility-targeted short | 0.97 | 35% |
| **HAR-TCJ binary** (sell or stay out) | **1.59** | **14%** |
| HAR-TCJ scaled (size follows the forecast) | 1.31 | 37% |

Trading only when the premium is high cuts the drawdown by four fifths. Scaling by the forecast earns
more in total but gives back most of the risk reduction.

**Read these numbers with care:**
- **The thresholds were chosen on this same sample,** so the results are not out of sample.
- **There were two shocks in the test period,** and much of the gain comes from one of them, April 2025.
- **The trade is stylised:** swaps are struck and closed at VIX, with no transaction costs or margin.
- **Returns are on an assumed capital** of five times the strike variance.

## 9. Future directions

- **Longer history:** go from 4 years to 15–20 years of ES or SPY data, for more shocks and more test
  power.
- **Learning shocks:** a model fitted without April 2025 does much better in calm periods (QLIKE 0.11
  against 0.32) but still misses the shock itself. Including the shock shifts the coefficients sharply:
  the monthly continuous term goes from 0.94 to 1.97. The model needs many shocks in training, not
  just one.
- **Full strategy:** the signal is one layer, when to sell. Still to model are a delta-hedged
  at-the-money straddle, hedge frequency and bands, roll frequency, and transaction costs and sizing.

---

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for you.

```bash
git clone https://github.com/arvindersingh39/variance-risk-premium.git
cd variance-risk-premium
./scripts/setup.sh
./scripts/run_pipeline.sh --demo
```

The demo runs the whole study on synthetic prices and writes to `demo/`. The SPY and option data behind
the figures above are licensed and not included. [data/README.md](data/README.md) lists the three files
to supply to run `./scripts/run_pipeline.sh` on real data.

```
analysis/        # the study: forecasts, benchmarks, strategy, and one script per figure
src/bhvrp/       # realized measures, jump test, the Bekaert-Hoerova models, real-time fitting
figures/         # the figures above (PNG and PDF)
results/         # the numbers behind the tables, with every test statistic
scripts/         # setup, pipeline and synthetic data
tests/           # measures, no look-ahead, losses and the P&L of a roll
```

The `bhvrp` package was implemented with my
[research and coding agent](https://github.com/arvindersingh39/Research_and_coding-agent). Commits by
`r2r` are the agent's.

## References

- Bekaert, G. and Hoerova, M. (2014). *The VIX, the variance premium and stock market volatility.*
  Journal of Econometrics 183, 181–192.
- Corsi, F. (2009). *A simple approximate long-memory model of realized volatility.* Journal of
  Financial Econometrics 7, 174–196.
- Corsi, F., Pirino, D. and Renò, R. (2010). *Threshold bipower variation and the impact of jumps on
  volatility forecasting.* Journal of Econometrics 159, 276–288.

## License

[MIT](LICENSE) © 2026 Arvinder Singh. Research code, not investment advice.
