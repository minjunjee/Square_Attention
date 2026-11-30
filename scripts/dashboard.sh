#!/bin/bash
# Live dashboard at http://localhost:8765 : the data collector (every 60 s) and a static web server, both in the background.
# It reads only the canonical sources: notes/ frontmatter, the notebooks' TAG/FLAGS/GRID, and the run logs on the servers.
# Anything that does not match shows up as "규칙 위반" at the top of the page.
#   scripts/dashboard.sh          start (idempotent)        scripts/dashboard.sh stop
cd "$(dirname "$0")/.."
if [ "${1:-}" = stop ]; then kill $(cat dashboard/.pids 2>/dev/null) 2>/dev/null; rm -f dashboard/.pids; exit 0; fi
[ -f dashboard/.pids ] && kill -0 $(head -1 dashboard/.pids) 2>/dev/null && { echo "already running: http://localhost:8765"; exit 0; }
[ -x .venv_dash/bin/python ] || { python3 -m venv .venv_dash && .venv_dash/bin/pip install -q nbformat; }
nohup bash -c 'while true; do dashboard/collect.sh; echo "collector exited \$(date), restarting"; sleep 5; done' > dashboard/collect.log 2>&1 < /dev/null & echo $! > dashboard/.pids   # restarts the collector if it ever dies
nohup python3 -m http.server 8765 --bind 127.0.0.1 --directory dashboard > /dev/null 2>&1 < /dev/null & echo $! >> dashboard/.pids
echo "http://localhost:8765"
