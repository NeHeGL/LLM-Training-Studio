#!/usr/bin/env bash
# The studio in its own window (PyQt6); where that cannot open, in your browser. Ctrl+C stops it.
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONPYCACHEPREFIX="$PWD/__pycache__"
[ -x .venv/bin/python ] || LLM_AUTO_INSTALL=1 bash install.sh || exit 1
if { [ -n "$DISPLAY" ] || [ -n "$WAYLAND_DISPLAY" ]; } && .venv/bin/python -c "import PyQt6.QtWebEngineWidgets" 2>/dev/null; then
    .venv/bin/python desktop-view/launch_app.py &
    window=$!
    .venv/bin/python train/server.py --no-open &
    server=$!
    trap 'kill $server $window 2>/dev/null' EXIT INT TERM
    sleep 20
    # a window that could not start (a missing system library) has gone by now: open the browser instead
    kill -0 $window 2>/dev/null || .venv/bin/python -c "import webbrowser; webbrowser.open('http://localhost:5001')"
    wait $server
else
    exec .venv/bin/python train/server.py
fi
