#!/bin/bash
# wlane2.sh (main 22:2x): Part W seeds 1-2 of the 0.8_J models at NB_TOK_BUDGET 32768, cap 16.6 (the 16384 probe ran out of memory at
# cap 10, so the budget does not lower the peak enough). Each eval starts on the first card (not GPU7, which runs seed 0) whose ledger
# room is >= 19.1 GiB; then 0.9_H plain_810_s1 (card limit 90, needs 17.8 by the 93 count); then the W and R analyses on the CPU.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
S=faa7934b873a2ca1c08b8221e25b1523f90da7e56e87a3043075fd84cf70cd78
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
pick() { python3 $D/room.py --json | python3 -c "
import json,sys
r=json.load(sys.stdin); ok=[u for u,v in r.items() if v >= $1 and not u.endswith('8cf9')]
print(min(ok, key=lambda u: r[u]) if ok else '')"; }
IDS=""
for m in gdn_s1 plain_hs2-4-8_s1 gdn_s2 plain_hs2-4-8_s2; do
  id=W_${m%%_hs*}${m##*_hs2-4-8}_010H
  for k in $(seq 1 720); do
    c=$(pick 19.1)
    if [ -n "$c" ]; then
      bash $D/directcmd.sh $id $c 0.10_H $S "NB_PART=W NB_MODE=eval NB_MEM_CAP_GB=16.6 NB_ONLY=0.8_J/$m" > /dev/null 2>&1
      grep -q "^CMD_$id started" $D/sched_state.txt && { IDS="$IDS $id"; break; }
      mv logs/sched/CMD_$id.out logs/sched/CMD_$id.try$k.out 2>/dev/null
    fi
    sleep 10
  done
done
for k in $(seq 1 720); do
  grep -q "^0.9_H_plain_810_s1 started" $D/sched_state.txt && break
  c=$(pick 17.8)
  if [ -n "$c" ]; then
    LIMIT=90 bash $D/direct.sh $c 0.9_H 4cdff85ac6bff7c82c969afa470a76bdd159c495adfb7874fb3be3097914c46e 2 plain_810 1 8 12.3 > /dev/null 2>&1
    grep -q "^0.9_H_plain_810_s1 started" $D/sched_state.txt && break
    grep -v "^0.9_H_plain_810_s1 failed" $D/sched_state.txt > $D/st.w && cat $D/st.w > $D/sched_state.txt; rm -f $D/st.w
  fi
  sleep 20
done &
for id in $IDS; do while ! grep -q "LAUNCHER EXIT" logs/sched/CMD_$id.out; do sleep 20; done; log "CMD_$id finished: $(grep -h 'LAUNCHER EXIT' logs/sched/CMD_$id.out | tail -1)"; done
while ! grep -q "LAUNCHER EXIT" logs/sched/CMD_W_plain_s0_010H.out 2>/dev/null; do sleep 20; done
NB=$(ls code/0.10/0.10_H\ *.ipynb)
CUDA_VISIBLE_DEVICES= NB_PART=W NB_MODE=analyze timeout 3600 scripts/nbrun.sh "$NB" > logs/analyze_010H_W2.out 2>&1; log "0.10_H W analysis (all six): $(grep -h 'LAUNCHER EXIT\|Error' logs/analyze_010H_W2.out | tail -1)"
wait
