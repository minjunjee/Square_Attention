#!/bin/bash
# Runs a notebook as a plain Python script: converts it mechanically (jupyter nbconvert --to script) and executes it.
#   scripts/nbrun.sh code/0.0/notebooks/02_e1_e4_effect.ipynb --train --model tied ... --tag e1 --out results/res_server.jsonl
# With --train the notebook trains one run and stops before its analysis cells; without it the whole notebook runs.
# The converted .py goes to /data/daehan/tmp/nbrun (outside the repo) and is reused while the notebook is unchanged.
set -eu
cd "$(dirname "$0")/.."
NB=$1; shift
OUT=/data/daehan/tmp/nbrun; [ -d /data/daehan ] || OUT=${TMPDIR:-/tmp}/nbrun
mkdir -p "$OUT"
# ASCII-only file name (version prefix + content hash): Triton embeds the source path in its debug info,
# and ptxas for Blackwell rejects non-ASCII characters there.
B=$(basename "$NB" .ipynb); B=${B%% *}
PY="$OUT/nb_${B}_$(sha1sum "$NB" 2>/dev/null | cut -c1-10 || shasum "$NB" | cut -c1-10).py"
export TRITON_DISABLE_LINE_INFO=1
if [ ! -f "$PY" ]; then
  jupyter nbconvert --to script --stdout "$NB" 2>/dev/null > "$PY.tmp.$$" && mv "$PY.tmp.$$" "$PY"
fi
exec python "$PY" "$@"
