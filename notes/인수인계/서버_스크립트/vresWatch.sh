#!/bin/bash
# vresWatch.sh (main 21:4x): resume the three paused 0.9_Q vres rows before any priority-3 0.10 line. GPU7 is kept from the scheduler
# (reserve 100) while any is pending; every 20 s the first pending row starts (direct.sh, the notebook's own ledger check) on the card
# with ledger room >= its booking + 0.5 (GPU7 first, else the tightest fit). Original micro-batches: plain_vres_s1 4, the s0 rows 16.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
S=7db4700b2df6b82f7c707b910b19fc9246840f2a142bd59e5a72d4697e477ebf
G7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
echo "{\"$G7\": 100}" > $D/reserve.json; log "vresWatch: GPU7 kept from the scheduler until the three paused vres rows run again"
PEND="plain_vres:1:4:8.5 gdn_vres:0:16:20.6 plain_vres:0:16:22.7"
for k in $(seq 1 720); do
  [ -z "$PEND" ] && break
  set -- $PEND; IFS=: read -r row sd m cap <<< "$1"; need=$(python3 -c "print($cap + 2.5)")
  card=$(python3 $D/room.py --json | python3 -c "
import json,sys
r=json.load(sys.stdin); resv=json.load(open('$D/reserve.json'))
raw={u: v + float(resv.get(u,0)) for u,v in r.items()}
ok=[u for u,v in raw.items() if v >= $need]
print('$G7' if '$G7' in ok else (min(ok, key=lambda u: raw[u]) if ok else ''))")
  if [ -n "$card" ]; then
    bash $D/direct.sh $card 0.9_Q $S 1 $row $sd $m $cap > /dev/null 2>&1
    if grep -q "^0.9_Q_${row}_s${sd} started" $D/sched_state.txt; then shift; PEND="$*"; continue; fi
  fi
  sleep 20
done
echo "{}" > $D/reserve.json; log "vresWatch: done (pending: '${PEND}'); reserve on GPU7 released"
