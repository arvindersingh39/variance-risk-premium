# Data

The market data is not in this repository, because the SPY and option prices come from a licensed data
set. To run the study on real data, put three files in this folder:

| File | Columns | Source |
|---|---|---|
| `spy_1m.parquet` | `timestamp` (with time zone), `open`, `high`, `low`, `close` | SPY one-minute or five-minute bars, from your own provider |
| `VIX_History.csv` | `DATE`, `CLOSE` | Daily VIX history, free from [CBOE](https://www.cboe.com/tradable_products/vix/vix_historical_data/) |
| `atm_iv21.csv` | `date`, `atm_iv21` | 21-session at-the-money implied volatility as a decimal (0.18 = 18%), from option quotes |

`atm_iv21` was built from quotes in each session's last trading hour with a strike within 1% of spot:
volume-weighted per expiry, then total variance interpolated to the 21st following session.

Everything here except this file is git-ignored, and so are the pipeline's day-by-day outputs.
Without data, `./scripts/run_pipeline.sh --demo` runs the same code on synthetic prices.
