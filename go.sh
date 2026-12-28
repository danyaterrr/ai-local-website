#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f models/local/joint.joblib ]]; then
  echo "Model file is missing. Update the project from GitHub and try again." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    base_python=python3.12
  elif command -v python3.13 >/dev/null 2>&1; then
    base_python=python3.13
  else
    echo "Install Python 3.12 or 3.13, then run bash go.sh again." >&2
    exit 1
  fi
  echo "Creating an environment with $base_python..."
  "$base_python" -m venv .venv
fi
if [[ "$(.venv/bin/python -c 'import sys; print(sys.version_info[:2] in ((3, 12), (3, 13)))')" != True ]]; then
  echo "The existing .venv uses an unsupported Python version. Rename that folder and run bash go.sh again." >&2
  exit 1
fi
required_hash="$(shasum -a 256 requirements.txt | cut -d ' ' -f 1)"
installed_hash="$(cat .venv/requirements.sha256 2>/dev/null || true)"
if [[ "$installed_hash" != "$required_hash" ]]; then
  echo "Installing dependencies. The first run may take several minutes and needs internet access..."
  .venv/bin/python -m pip install --disable-pip-version-check --timeout 60 --retries 5 -r requirements.txt
  printf '%s' "$required_hash" > .venv/requirements.sha256
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
