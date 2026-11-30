#!/bin/bash
# Runs every line of a jobs file as one command, PER jobs at a time on each GPU in CUDA_VISIBLE_DEVICES (UUIDs,
# set by scripts/cs103.sh). Each job sees exactly one GPU. Several pools may share one jobs file: a job is
# claimed by creating locks/<name>/<line> first. Output: logs/<name>/<line>.log, start/end records in
# logs/<name>/pool.log. A jobs line that starts with # is skipped.
#   usage (on the server): scripts/run_pool.sh jobs/e11.txt [jobs per GPU, default 4]
#   from the laptop:       scripts/cs103.sh bg e11 'scripts/run_pool.sh jobs/e11.txt 4'
# Before launching, check memory with scripts/cs103.sh gpus: PER x (peak memory of one job) must fit with room to spare.
set -u
cd "$(dirname "$0")/.."
JOBS=$1
PER=${2:-4}
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to GPU UUIDs}"
SLOT=()
for g in "${GPUS[@]}"; do for ((s = 0; s < PER; s++)); do SLOT+=("$g"); done; done
name=${JOBS#jobs/}; name=${name%.txt}                          # jobs/0.1/0.1_A.txt -> logs/0.1/0.1_A
logdir=logs/$name; lockdir=locks/$name
mkdir -p "$logdir" "$lockdir" ckpt
declare -A pid
n=0
while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue
  [[ "$cmd" == \#* ]] && continue
  n=$((n + 1))
  while true; do
    for s in "${!SLOT[@]}"; do
      if [ -z "${pid[$s]:-}" ] || ! kill -0 "${pid[$s]}" 2>/dev/null; then
        mkdir "$lockdir/$n" 2>/dev/null || continue 3                # another pool has this job
        CUDA_VISIBLE_DEVICES=${SLOT[$s]} bash -c "$cmd" > "$logdir/$n.log" 2>&1 < /dev/null &
        pid[$s]=$!
        echo "$(TZ=Asia/Seoul date '+%F %T KST') start $n slot $s ${SLOT[$s]} (pool $$): $cmd" >> "$logdir/pool.log"
        continue 3
      fi
    done
    sleep 5
  done
done < "$JOBS"
wait
echo "$(TZ=Asia/Seoul date '+%F %T KST') pool $$ reached the end of $JOBS" >> "$logdir/pool.log"
