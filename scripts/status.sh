#!/bin/bash
# One-screen status on the server: results per tag, pools, failed job logs, GPU 6/7 memory.
#   from the laptop: scripts/cs103.sh run scripts/status.sh
cd "$(dirname "$0")/.."
echo "== $(TZ=Asia/Seoul date '+%F %T KST')"
python3 -c "
import json, collections
c = collections.Counter(json.loads(l)['tag'] for l in open('results/res_server.jsonl'))
print('results by tag:', dict(sorted(c.items())))"
for d in logs/*/; do
  [ -f "$d/pool.log" ] || continue
  name=$(basename "$d"); started=$(grep -c " start " "$d/pool.log")
  done_=$(grep -l "^RESULT" "$d"/[0-9]*.log 2>/dev/null | wc -l)
  alive=$(pgrep -fc "run_pool.sh jobs/$name.txt")
  echo "pool $name: started $started, finished $done_, pool processes $alive"
done
echo "logs with Traceback/Killed/OOM: $(grep -l 'Traceback\|Killed\|out of memory' logs/*/[0-9]*.log 2>/dev/null | tr '\n' ' ')"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader | grep -E "${CUDA_VISIBLE_DEVICES//,/|}"
