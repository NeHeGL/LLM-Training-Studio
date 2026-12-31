#!/usr/bin/env bash
# The studio in your browser (http://localhost:5001). Installs first if needed. Ctrl+C stops it.
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONPYCACHEPREFIX="$PWD/__pycache__"
[ -x .venv/bin/python ] || LLM_AUTO_INSTALL=1 bash install.sh || exit 1
exec .venv/bin/python train/server.py "$@"
