#!/usr/bin/env bash
# Run the whole study: measures and forecasts, benchmarks, the trading rules and the five figures.
#
#   ./scripts/run_pipeline.sh          use the market data in data/ (see data/README.md)
#   ./scripts/run_pipeline.sh --demo   use synthetic data; writes to demo/ and leaves figures/ alone
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
  --demo)
    export VRP_DATA="$PWD/demo/data" VRP_OUTPUT="$PWD/demo/output"
    uv run python scripts/make_demo_data.py "$VRP_DATA"
    ;;
  "")
    if [ ! -f data/spy_1m.parquet ]; then
      echo "No market data in data/. See data/README.md, or try: ./scripts/run_pipeline.sh --demo" >&2
      exit 1
    fi
    ;;
  *) sed -n 2,5p "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

uv run python analysis/run_bh.py

# The remaining steps only read what run_bh.py wrote, so they run side by side.
pids=()
(uv run python analysis/har_benchmark.py && uv run python analysis/plot_3_forecast_results.py) & pids+=($!)
uv run python analysis/plot_1_variance_risk_premium.py & pids+=($!)
uv run python analysis/plot_2_simplest_model.py & pids+=($!)
(uv run python analysis/plot_4_forecast_vs_realized_premium.py && uv run python analysis/strategy.py) & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done
