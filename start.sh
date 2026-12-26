#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Python environment is missing. See README.md for setup." >&2
  exit 1
fi
if [[ ! -f models/local/joint.joblib ]]; then
  echo "Local model is missing. See docs/JOINT_CEFR.md for setup." >&2
  exit 1
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
