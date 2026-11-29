#!/bin/bash
# powRule.sh (main 22:35): 0.10_B square_pow_noaux s0 / s1 run to their next evaluation (s0: step 429, s1: step 286) and are ended
# when the validation loss is still more than +0.15 nats above the same-seed 0.8_J gdn at that step. Never touches other runs.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
one() {  # seed step gdn_value
  local s=$1 st=$2 g=$3 f=logs/0.10/0.10_B_tok6e8/square_pow_noaux_s$1.log x d
  while ! grep -q "eval step $st val loss" $f; do
    grep -q "^0.10_B_square_pow_noaux_s$s started" $D/sched_state.txt || { log "powRule: square_pow_noaux_s$s is not running; stopped watching"; return; }
    sleep 20
  done
  x=$(grep -h "eval step $st val loss" $f | head -1 | awk '{print $6}'); d=$(python3 -c "print(f'{$x-$g:+.4f}')")
  log "0.10_B square_pow_noaux_s$s step $st: $x vs 0.8_J gdn_s$s $g -> $d nats (end above +0.15, main 22:35)"
  python3 -c "import sys; sys.exit(0 if $x-$g > 0.15 else 1)" && bash $D/endrun.sh 0.10_B_square_pow_noaux_s$s "main 22:35 rule: step $st $d nats vs gdn (> +0.15); the exact read looks broken in LM training" > /dev/null 2>&1
}
one 0 429 3.7789 &
one 1 286 4.1148 &
wait
