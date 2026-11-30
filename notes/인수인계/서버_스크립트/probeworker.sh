#!/bin/bash
# probeworker.sh (main 21:3x-21:4x): probes in this order, each started as soon as the notebook's own ledger check lets it start on some
# card, the next one tried right after (so they run side by side where the ledger allows):
#   0.10_A Part B (GPU7 only; then its run) -> 0.10_B v3 -> 0.10_E -> 0.10_F -> 0.10_D -> 0.10_G.
# The training notebooks' probes see all seven cards (ledger-based busy cap, NB_PROBE_CAP_MAX 28 so that two fit side by side) and
# measure micro 8 then 4; after each, its runs' lines are queued (micro 8, then micro 4 right behind).
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
G7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9
ALL=GPU-50776127-27b1-9aa1-3419-85b292da4f04,GPU-37da427c-e23c-7d0f-9283-075083ce9ac9,GPU-a7b392fa-70f7-934d-38c5-898360e57d31,GPU-6c3df329-6760-6320-4613-e6a25973be69,GPU-446f0d79-347a-62cb-f394-be4a9f8b410e,GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419,$G7
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
okpat="capped itself\|cap checked\|: started \|probe_c\|measurement mode on\|probe on NVIDIA"
refpat="no quiet GPU with room\|is busy\|below NB_PROBE_BUSY_MIN_GB\|below PROBE_BUSY_MIN_GB\|no visible GPU has room\|does not fit\|held by another start\|less than"
# start <id> <cards> <nb> <sha> <envs>: one try under the hold; echoes started|refused|failed
start() {
  local id=$1 cards=$2 nb=$3 s=$4 envs=$5 out=logs/sched/$1.out res="" lp
  touch $D/hold
  nohup timeout 0 bash -c "[ \"\$(sha256sum \"$nb\"|cut -c1-64)\" = $s ] || { echo HASH MISMATCH; exit 9; }; CUDA_VISIBLE_DEVICES=$cards $envs NB_GPU_LIMIT_GB=93 scripts/nbrun.sh \"$nb\"; echo LAUNCHER EXIT \$?" > $out 2>&1 < /dev/null &
  lp=$!
  for i in $(seq 1 48); do sleep 5
    grep -q "$okpat" $out && { res=started; break; }
    grep -q "LAUNCHER EXIT" $out && { if grep -q "$refpat" $out; then res=refused; else res=failed; fi; break; }
  done
  [ -z "$res" ] && res=started
  [ $res = started ] && echo "$id started $(TZ=Asia/Seoul date +%H:%M) launcher $lp card multi" >> $D/sched_state.txt
  rm -f $D/hold
  [ $res = refused ] || log "$id: $res: $(grep -h "$okpat\|Error\|not starting\|HASH\|EXIT" $out | tail -1 | cut -c1-200)"
  echo $res
}
waitexit() { while ! grep -q "LAUNCHER EXIT" logs/sched/$1.out; do sleep 15; done; grep -h "LAUNCHER EXIT" logs/sched/$1.out | tail -1; }
# keep trying <id> until it starts (refusals retried every 30 s, up to 4 h); returns 1 on a real failure
until_started() {
  local k r
  for k in $(seq 1 480); do
    r=$(start "$@" | tail -1)
    case $r in started) return 0;; failed) return 1;; esac
    [ $((k % 20)) -eq 1 ] && log "$1: no card has ledger room yet (try $k): $(grep -ho "GPU-[0-9a-f-]*': '[^']*" logs/sched/$1.out | sed "s/GPU-[0-9a-f-]*\(....\)': '/\1: /" | grep -o "^....: .*leaves [0-9.]* GiB" | tr '\n' ';' | cut -c1-260)"
    mv logs/sched/$1.out logs/sched/$1.refused.out; sleep 30
  done; return 1
}
peaks() { python3 -c "
import json
for l in open('results/probe_$1.jsonl'):
    r=json.loads(l)
    if not r.get('kind') or r.get('kind')=='probe': print(r.get('row'), r.get('micro_bs'), r.get('reserved_gb'), 'oom' if r.get('oom') else '', r.get('step_s'), sep=' ')
" 2>&1 | tr '\n' ';' | cut -c1-500; }
after_train_probe() {   # <id> <V> <sha> <prio> <rows>
  local e; e=$(waitexit $1); log "$1 finished: $e; peaks (row micro reserved oom step_s): $(peaks $2)"
  echo "$e" | grep -q "EXIT 0" || return
  for m in 8 4; do python3 $D/addlines.py $2 $3 $4 $m $5 0,1 2>&1 | tee -a $D/sched.log; done
}
NBA=$(ls code/0.10/0.10_A\ *.ipynb); SA=077029d6b57468395952936fd2068c96bcbec5169ab26b332d2774f066771870
# 0.10_A Part B: probe on GPU7, then its run there
( if until_started CMD_probeB2_010A $G7 "$NBA" $SA "NB_PART=B NB_MODE=probe NB_B_PROBE_CAP_GB=14"; then
    e=$(waitexit CMD_probeB2_010A); log "CMD_probeB2_010A finished: $e; $(grep -o "peak reserved [0-9.]* GiB ([0-9.]* s); NB_B_MEM_CAP_GB at least [0-9.]*" logs/sched/CMD_probeB2_010A.out | tr '\n' ';')"
    P=$(grep -o "peak reserved [0-9.]* GiB ([0-9.]* s); NB_B_MEM_CAP_GB" logs/sched/CMD_probeB2_010A.out | awk '{print $3}' | sort -n | tail -1)
    if echo "$e" | grep -q "EXIT 0" && [ -n "$P" ]; then
      CAP=$(python3 -c "import math; print(min(16.0, math.ceil(round(1.25*$P+0.5,6)*10)/10))")
      log "0.10_A Part B: peak $P GiB -> NB_B_MEM_CAP_GB $CAP"
      if until_started CMD_runB2_010A $G7 "$NBA" $SA "NB_PART=B NB_MODE=run NB_B_MEM_CAP_GB=$CAP"; then
        e=$(waitexit CMD_runB2_010A); log "CMD_runB2_010A finished: $e"
        log "PARTB files: $(ls -l --time-style=+%H:%M:%S results/figures/0.10_A_partB_* 2>&1 | awk '{print $6, $7}' | tr '\n' ' ')"
      fi
    fi
  fi ) &
sleep 20
PE="NB_MODE=probe NB_MICRO_BS=8 NB_PROBE_MBS=8,4 NB_PROBE_BUSY_OK=1 NB_PROBE_CAP_MAX=28"
while IFS='|' read -r id V S P ROWS; do
  [ -n "$id" ] || continue
  NB=$(ls code/0.10/${V}\ *.ipynb)
  if until_started $id $ALL "$NB" $S "$PE"; then after_train_probe $id $V $S $P $ROWS & sleep 20; fi
done <<'JOBS'
CMD_probe_010Bv3|0.10_B|b85e5aef2cc18c31e26404399e691bd3dd1229cd7cdaa8d7145fc4f556a25fc8|3|square_final_noaux,square_pow_noaux,square_clean_noaux,square_clean2_noaux
CMD_probe_010Ev2|0.10_E|f754ec3c20142d08558e354ad551b62e2286b85bb57e3fd953399d8d7ee825c4|2|sel,sel_hop,rand_sel
CMD_probe_010Fv2|0.10_F|63ea0d7488843e977b4d91b5489c390c994f345ddb8987546376d0eda9283817|3|dtt,dtt_hop
CMD_probe_010Dv2|0.10_D|a512d72fca988edfd0064e90db38d79cfd9342d13f17d6676730e8cec3fafede|3|gdn_k2,plain_k2
CMD_probe_010Gv3|0.10_G|ea5f00b4ee9d5f34d73384ad06643a1ec9e7c497c4d257d3facd3ce82eaf704e|3|slow2,fast2_hop,slow2_hop,slow2_fix_hop,slow2_hop_clean
JOBS
wait
echo "{}" > $D/reserve.json; log "probeworker: all probes and Part B done; reserve on GPU7 released"
