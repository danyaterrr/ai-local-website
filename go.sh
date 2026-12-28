#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f models/local/joint.joblib ]]; then
  echo "Model file is missing. Update the project from GitHub and try again." >&2
  exit 1
fi
if [[ "$(uname -s)" == Darwin ]]; then
  if [[ "$(uname -m)" != arm64 || "$(sw_vers -productVersion | cut -d . -f 1)" -lt 14 ]]; then
    echo "This build needs an Apple Silicon Mac with macOS 14 or newer." >&2
    exit 1
  fi
fi

supported_python() {
  [[ -x "$1" ]] && [[ "$("$1" -c 'import sys; print(sys.version_info[:2] in ((3, 12), (3, 13)))' 2>/dev/null)" == True ]]
}

venv=.venv
if ! supported_python "$venv/bin/python" && [[ -e .venv ]]; then
  # Leave a virtual environment created with another Python version in place.
  venv=.runtime/venv
fi

uv_binary=.runtime/tools/uv
if ! supported_python "$venv/bin/python"; then
  if command -v python3.12 >/dev/null 2>&1 && python3.12 -c 'import sys; assert sys.version_info[:2] == (3, 12)' 2>/dev/null; then
    base_python=python3.12
  elif command -v python3.13 >/dev/null 2>&1 && python3.13 -c 'import sys; assert sys.version_info[:2] == (3, 13)' 2>/dev/null; then
    base_python=python3.13
  else
    base_python=
  fi

  mkdir -p "$(dirname "$venv")"
  if [[ -n "$base_python" ]]; then
    echo "Creating an environment with $base_python..."
    "$base_python" -m venv "$venv"
  else
    if [[ "$(uname -s):$(uname -m)" != Darwin:arm64 ]]; then
      echo "Automatic Python setup supports Apple Silicon Macs." >&2
      exit 1
    fi
    arch=aarch64
    expected_hash=6705a3fdf9d789910aeb02bcd0b5aa865c62e7a524c5ef997599f263d98ec94c
    if [[ ! -x "$uv_binary" ]]; then
      mkdir -p "$(dirname "$uv_binary")"
      archive="$(dirname "$uv_binary")/uv-$arch.tar.gz"
      echo "Downloading the verified uv runtime manager..."
      curl --proto '=https' --tlsv1.2 -fLsS \
        "https://releases.astral.sh/github/uv/releases/download/0.13.16/uv-$arch-apple-darwin.tar.gz" \
        -o "$archive"
      actual_hash="$(shasum -a 256 "$archive" | cut -d ' ' -f 1)"
      if [[ "$actual_hash" != "$expected_hash" ]]; then
        echo "The downloaded uv archive failed its SHA-256 check." >&2
        exit 1
      fi
      tar -xzf "$archive" -C "$(dirname "$uv_binary")" "uv-$arch-apple-darwin/uv"
      mv "$(dirname "$uv_binary")/uv-$arch-apple-darwin/uv" "$uv_binary"
      rmdir "$(dirname "$uv_binary")/uv-$arch-apple-darwin"
      rm -f "$archive"
      chmod +x "$uv_binary"
    fi
    echo "Creating an environment with a managed Python 3.12..."
    "$uv_binary" venv --python 3.12 --managed-python "$venv"
  fi
fi

if ! supported_python "$venv/bin/python"; then
  echo "Could not prepare a supported Python environment." >&2
  exit 1
fi
required_hash="$(shasum -a 256 requirements.txt | cut -d ' ' -f 1)"
installed_hash="$(cat "$venv/requirements.sha256" 2>/dev/null || true)"
if [[ "$installed_hash" != "$required_hash" ]]; then
  echo "Installing dependencies. The first run may take several minutes and needs internet access..."
  if [[ -x "$uv_binary" ]]; then
    "$uv_binary" pip install --python "$venv/bin/python" -r requirements.txt
  else
    "$venv/bin/python" -m pip install --disable-pip-version-check --timeout 60 --retries 5 -r requirements.txt
  fi
  printf '%s' "$required_hash" > "$venv/requirements.sha256"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$venv/bin/python" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
