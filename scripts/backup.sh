#!/bin/bash
# Copies every result file and every run log from both servers to this machine, so that the numbers a paper will cite
# never exist in one place only.
#   backup/cs103/results/   backup/cs103/run_logs/      (cs103: /data/daehan/Square_Attention/results, logs)
#   backup/penguin/results/ backup/penguin/run_logs/    (penguin: ~/Square_Attention/results, logs)
# Results are small and append-only and are committed to git by this script; run logs stay on this machine as a second
# copy (they change on every step, so committing them would only bloat the history). Checkpoints are not copied (12 GB+).
# Nothing on the servers is changed or deleted. The collector calls this in the background on every cycle and the script
# limits itself to once every ten minutes; by hand: scripts/backup.sh force
cd "$(dirname "$0")/.."
F=dashboard/.backup_last; now=$(date +%s)
if [ "${1:-}" != force ] && [ -f "$F" ] && [ $((now - $(cat "$F"))) -lt 600 ]; then exit 0; fi
echo "$now" > "$F"
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }
mkdir -p backup/cs103/results backup/cs103/run_logs backup/penguin/results backup/penguin/run_logs
ok=""
TO 300 scripts/cs103.sh pull /data/daehan/Square_Attention/results/ backup/cs103/results/ 2>/dev/null && ok="$ok cs103:results"
TO 300 scripts/cs103.sh pull /data/daehan/Square_Attention/logs/ backup/cs103/run_logs/ 2>/dev/null && ok="$ok cs103:logs"
TO 300 scripts/penguin.sh pull /home/penguin/Square_Attention/results/ backup/penguin/results/ 2>/dev/null && ok="$ok penguin:results"
TO 300 scripts/penguin.sh pull /home/penguin/Square_Attention/logs/ backup/penguin/run_logs/ 2>/dev/null && ok="$ok penguin:logs"
echo "$(date '+%Y-%m-%d %H:%M KST')$ok" >> backup/backup.log
# commit the results (only when something changed); never push
if [ -n "$(git status --porcelain backup/cs103/results backup/penguin/results 2>/dev/null)" ]; then
  git add backup/cs103/results backup/penguin/results backup/backup.log >/dev/null 2>&1
  git commit -q -m "backup: results from both servers ($(date '+%m-%d %H:%M'))" -- backup/cs103/results backup/penguin/results backup/backup.log >/dev/null 2>&1
fi
