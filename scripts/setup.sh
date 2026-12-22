#!/usr/bin/env bash
# One-command setup after cloning: installs Python 3.12 and the locked dependencies, then runs the tests.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required and manages Python 3.12 for you. Install it, then run this again:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh    (or on macOS: brew install uv)" >&2
  exit 1
fi

uv sync
uv run pytest -q
echo
echo "Setup finished. Run the study on synthetic data with: ./scripts/run_pipeline.sh --demo"
