#!/bin/bash
# c4plan.sh <0.10_C v4 sha> (main 22:0x): on GPU3 pause 0.9_L R2_za_p2 s0/s1, probe 0.10_C rows stack_nowin_plain and sg_vres there
# (ledger-based cap, micro 4 then 8), queue their s0/s1 lines at priority 1, and start stack_nowin_plain_s0 on GPU3 at once.
# GPU3 is kept from the scheduler (reserve) from the pause until s0 has started.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
SC=$1; G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
resv() { python3 -c "
import json; p='$D/reserve.json'
try: r=json.load(open(p))
except Exception: r={}
if $2 > 0: r['$1']=$2
else: r.pop('$1', None)
json.dump(r, open(p,'w'))"; }
NB=$(ls code/0.10/0.10_C\ *.ipynb); [ "$(sha256sum "$NB" | cut -c1-64)" = $SC ] || { log "c4plan: 0.10_C sha is not $SC; nothing done"; exit 9; }
# 1) pause R2_za_p2 s0/s1 on GPU3 (TERM, last.pt kept; main 22:0x: not resumed, lines commented)
touch $D/hold; resv $G3 100
LPS=""
for q in 0.9_L_R2_za_p2_s0 0.9_L_R2_za_p2_s1; do
  lp=$(grep "^$q " $D/sched_state.txt | tail -1 | sed -n "s/.* launcher \([0-9]*\) card 7d31.*/\1/p")
  [ -n "$lp" ] && ps -o args= -p $lp | grep -q "0.9_L " && { kill -TERM -- -$lp; LPS="$LPS $lp"; log "c4plan: TERM to $q (launcher group $lp; 3e8 screen of the old read, main 21:51)"; }
done
for i in $(seq 1 48); do n=0; for lp in $LPS; do n=$((n + $(ps -eo pgid= | awk -v g=$lp '$1==g' | wc -l))); done; [ $n -eq 0 ] && break; sleep 5; done
for q in 0.9_L_R2_za_p2_s0 0.9_L_R2_za_p2_s1; do
  r=${q#0.9_L_}; sd=${r##*_s}
  log "$q paused: $(grep -h 'stopped by a signal' logs/0.9/0.9_L_tok3e8/$r.log | tail -1 | cut -c1-100)"
  grep -v "^$q " $D/sched_state.txt > $D/st.new && cat $D/st.new > $D/sched_state.txt && rm -f $D/st.new
  sed -i "s/^[0-9]* \(0.9_L [0-9a-f]* [0-9] R2_za_p2 $sd \)/#not_resumed_main2205 \1/" $D/queue.txt   # main 22:0x: 3e8 screens are not resumed (last.pt kept)
done
rm -f $D/hold
# 2) probe the two rows on GPU3
out=logs/sched/CMD_probe4_010C.out; [ -f $out ] && mv $out $out.prev_$(date +%H%M%S)
nohup timeout 0 bash -c "[ \"\$(sha256sum \"$NB\"|cut -c1-64)\" = $SC ] || exit 9; CUDA_VISIBLE_DEVICES=$G3 NB_MODE=probe NB_MICRO_BS=8 NB_PROBE_MBS=4,8 NB_PROBE_BUSY_OK=1 NB_PROBE_ROWS=stack_nowin_plain,sg_vres NB_GPU_LIMIT_GB=93 scripts/nbrun.sh \"$NB\"; echo LAUNCHER EXIT \$?" > $out 2>&1 < /dev/null &
log "c4plan: 0.10_C probe (stack_nowin_plain, sg_vres; micro 4, 8) launched on 7d31"
while ! grep -q "LAUNCHER EXIT" $out; do sleep 10; done
e=$(grep -h "LAUNCHER EXIT" $out | tail -1)
log "c4plan: 0.10_C probe finished: $e; $(python3 -c "
import json
for l in open('results/probe_0.10_C.jsonl'):
    r=json.loads(l)
    if r.get('row') in ('stack_nowin_plain','sg_vres'): print(r.get('row'), r.get('micro_bs'), r.get('reserved_gb'), 'oom' if r.get('oom') else '')
" | tr '\n' ';')"
echo "$e" | grep -q "EXIT 0" || { resv $G3 0; log "c4plan: probe failed; GPU3 released to the scheduler"; exit 4; }
for m in 8 4; do python3 $D/addlines.py 0.10_C $SC 1 $m stack_nowin_plain,sg_vres 0,1 2>&1 | tee -a $D/sched.log; done
# 3) stack_nowin_plain_s0 on GPU3 at once (micro 8 if the room fits, else micro 4)
L8=$(grep "^1 0.10_C $SC [0-9] stack_nowin_plain 0 8 " $D/queue.txt | head -1); L4=$(grep "^1 0.10_C $SC [0-9] stack_nowin_plain 0 4 " $D/queue.txt | head -1)
room=$(python3 $D/room.py --json | python3 -c "import json,sys; print(json.load(sys.stdin)['$G3'] + 100)")   # raw room (reserve 100 added back)
for L in "$L8" "$L4"; do
  [ -n "$L" ] || continue; set -- $L; g=$4; m=$7; cap=$8
  python3 -c "import sys; sys.exit(0 if $room >= $cap + 2.5 else 1)" || continue
  bash $D/direct.sh $G3 0.10_C $SC $g stack_nowin_plain 0 $m $cap | tail -1
  grep -q "^0.10_C_stack_nowin_plain_s0 started" $D/sched_state.txt && break
done
grep -q "^0.10_C_stack_nowin_plain_s0 started" $D/sched_state.txt || log "c4plan: stack_nowin_plain_s0 did not start on GPU3 (room $room); its lines wait at priority 1"
resv $G3 0; log "c4plan: GPU3 back to the scheduler"
