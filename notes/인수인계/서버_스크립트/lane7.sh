#!/bin/bash
# lane7.sh (main 22:2x): GPU7 Part W s0 pair and the R valtok of the 0.7_B rows, with 0.10_H 83cd9c50 (probe records match by
# kind/version/part/key/eval_bs/tok_budget/seq_len/max_gen, not by code hash). Then the W and R analyses on the CPU.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
S=83cd9c50557da23edaf1be7d0664f6c0e97e9972a549d021761af19b0403ca1c; G7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
waitx() { while ! grep -q "LAUNCHER EXIT" logs/sched/CMD_$1.out; do sleep 15; done; grep -h "LAUNCHER EXIT" logs/sched/CMD_$1.out | tail -1; }
run() { local id=$1 envs=$2 k
  for k in $(seq 1 120); do
    bash $D/directcmd.sh $id $G7 0.10_H $S "$envs" > /dev/null 2>&1
    grep -q "^CMD_$id started" $D/sched_state.txt && break
    mv logs/sched/CMD_$id.out logs/sched/CMD_$id.try$k.out 2>/dev/null; sleep 20
  done
  grep -q "^CMD_$id started" $D/sched_state.txt || { log "lane7: $id never started"; return 1; }
  log "CMD_$id finished: $(waitx $id)"; }
log "lane7: W gdn_s0 $(waitx W_gdn_s0_010H)"
run W_plain_s0_010H "NB_PART=W NB_MODE=eval NB_MEM_CAP_GB=16.6 NB_ONLY=0.8_J/plain_hs2-4-8_s0"
run valtokR3_010H "NB_PART=R NB_MODE=valtok NB_MEM_CAP_GB=16.6 NB_ONLY=0.7_B/gdn_shift_hs2-4-8_s0,0.7_B/square_final_hs2-4-8_s0"
python3 -c "
import json; p='$D/reserve.json'
r=json.load(open(p)); r.pop('$G7', None); json.dump(r, open(p,'w'))"; log "lane7: GPU7 back to the scheduler"
NB=$(ls code/0.10/0.10_H\ *.ipynb)
CUDA_VISIBLE_DEVICES= NB_PART=W NB_MODE=analyze timeout 3600 scripts/nbrun.sh "$NB" > logs/analyze_010H_W.out 2>&1; log "0.10_H W analysis (s0 pair on cs103): $(grep -h 'LAUNCHER EXIT\|Error' logs/analyze_010H_W.out | tail -1)"
CUDA_VISIBLE_DEVICES= NB_PART=R NB_MODE=analyze timeout 3600 scripts/nbrun.sh "$NB" > logs/analyze_010H_R3.out 2>&1; log "0.10_H R analysis (3): $(grep -h 'R 판정\|LAUNCHER EXIT' logs/analyze_010H_R3.out | tr '\n' ' ')"
