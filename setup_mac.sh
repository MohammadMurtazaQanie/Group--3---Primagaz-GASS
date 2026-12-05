#!/bin/bash
# One-time setup on a Mac (Apple silicon uses the GPU through mps). Run from anywhere:
#   bash setup_mac.sh
# Needs Python 3.10-3.12: rapidocr_onnxruntime has no build for 3.13 yet.
set -e
cd "$(dirname "$0")"

PY=""
for candidate in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
    if command -v brew >/dev/null 2>&1; then
        echo "No Python 3.10-3.12 found, installing python@3.12 with Homebrew..."
        brew install python@3.12
        PY="$(brew --prefix)/bin/python3.12"
    else
        echo "Need Python 3.12. Install it (brew install python@3.12 or python.org) and run this again."
        exit 1
    fi
fi
echo "Using $($PY --version) at $(command -v $PY || echo $PY)"

# throw away an old venv made with another Python version
if [ -x .venv/bin/python ] && ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2] <= (3, 12) else 1)'; then
    echo "Removing .venv (wrong Python version)"
    rm -rf .venv
fi
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import ultralytics, rapidocr_onnxruntime, torch; print('setup ok, mps:', torch.backends.mps.is_available())"
