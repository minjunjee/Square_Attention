#!/bin/bash
# wchain2.sh (main 22:1x-22:2x, Part W priority 0; sha faa7934b): two lanes, each seed pair at one token budget.
#  GPU7: 0.8_J gdn_s0 (running) -> plain_s0 at NB_TOK_BUDGET 32768, cap 16.6 -> R valtok of the 0.7_B rows only (cap 16.6).
#  GPU6: W probe at NB_TOK_BUDGET 16384 (cap 10) -> gdn_s1, plain_s1, gdn_s2, plain_s2 at 16384, cap = ceil(1.25 x peak + 0.5).
#  Both cards stay reserved from the scheduler until their lane ends; then the W and R analyses on the CPU.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
S=faa7934b873a2ca1c08b8221e25b1523f90da7e56e87a3043075fd84cf70cd78; G7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9; G6=GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
resv() { python3 -c "
import json; p='$D/reserve.json'
try: r=json.load(open(p))
except Exception: r={}
if $2 > 0: r['$1']=$2
else: r.pop('$1', None)
json.dump(r, open(p,'w'))"; }
waitx() { while ! grep -q "LAUNCHER EXIT" logs/sched/CMD_$1.out; do sleep 15; done; grep -h "LAUNCHER EXIT" logs/sched/CMD_$1.out | tail -1; }
run() {   # run <id> <card> <envs>: start (retry while refused) and wait for the end
  local id=$1 card=$2 envs=$3 k
  for k in $(seq 1 120); do
    bash $D/directcmd.sh $id $card 0.10_H $S "$envs" > /dev/null 2>&1
    grep -q "^CMD_$id started" $D/sched_state.txt && break
    mv logs/sched/CMD_$id.out logs/sched/CMD_$id.try$k.out 2>/dev/null; sleep 20
  done
  grep -q "^CMD_$id started" $D/sched_state.txt || { log "wchain2: $id never started"; return 1; }
  log "CMD_$id finished: $(waitx $id); $(grep -ho 'W: [^:]*: done.*\|valtok.*wrote.*' logs/sched/CMD_$id.out | tail -1 | cut -c1-120)"
}
resv $G7 100; resv $G6 100
( log "W lane GPU7: gdn_s0 $(waitx W_gdn_s0_010H)"
  run W_plain_s0_010H $G7 "NB_PART=W NB_MODE=eval NB_MEM_CAP_GB=16.6 NB_ONLY=0.8_J/plain_hs2-4-8_s0"
  run valtokR3_010H $G7 "NB_PART=R NB_MODE=valtok NB_MEM_CAP_GB=16.6 NB_ONLY=0.7_B/gdn_shift_hs2-4-8_s0,0.7_B/square_final_hs2-4-8_s0"
  resv $G7 0; log "wchain2: GPU7 lane done; GPU7 back to the scheduler" ) &
( run probeW3b_010H $G6 "NB_PART=W NB_MODE=probe NB_PROBE_CAP_GB=10 NB_TOK_BUDGET=16384"
  P=$(python3 -c "
import json
pk=[r.get('peak_gb') for r in map(json.loads, open('results/probe_0.10_H.jsonl')) if r.get('part')=='ours' and r.get('tok_budget')==16384 and not r.get('oom') and r.get('peak_gb')]
print(max(pk) if pk else '')")
  if [ -n "$P" ]; then
    C=$(python3 -c "import math; print(math.ceil(round(1.25*$P+0.5,6)*10)/10)"); log "W lane GPU6: probe at 16384 peak $P GiB -> cap $C"
    for m in gdn_s1 plain_hs2-4-8_s1 gdn_s2 plain_hs2-4-8_s2; do
      run W_${m%%_hs*}${m##*_hs2-4-8}_010H $G6 "NB_PART=W NB_MODE=eval NB_MEM_CAP_GB=$C NB_TOK_BUDGET=16384 NB_ONLY=0.8_J/$m"
    done
  else log "W lane GPU6: no fitted probe at 16384; seeds 1-2 not started"; fi
  resv $G6 0; log "wchain2: GPU6 lane done; GPU6 back to the scheduler" ) &
wait
NB=$(ls code/0.10/0.10_H\ *.ipynb)
CUDA_VISIBLE_DEVICES= NB_PART=W NB_MODE=analyze timeout 3600 scripts/nbrun.sh "$NB" > logs/analyze_010H_W.out 2>&1; log "0.10_H W analysis: $(grep -h 'LAUNCHER EXIT\|Error' logs/analyze_010H_W.out | tail -1)"
bash $D/an010H_R.sh > logs/analyze_010H_R3.out 2>&1; log "0.10_H R analysis (3): $(grep -h 'ANALYZE EXIT\|R 판정' logs/analyze_010H_R3.out | tr '\n' ' ')"
