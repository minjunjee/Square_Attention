#!/bin/bash
# ahop2Rule.sh (main 21:5x): 0.9_S interim rule at step 1001 (note 0.9_S, 6e8 frame): d_s = val loss(ahop2, s) - val loss(0.8_J gdn, s)
# at eval step 1001. Stop the row when mean(d) > -0.004 and no seed is below -0.006. ahop3 is already stopped, so the control ahop2_x
# stops with ahop2. Freed room goes to the scheduler (queue priorities).
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
v() { grep -h "eval step 1001 val loss" "$1" 2>/dev/null | head -1 | awk '{print $6}'; }
R0=$(v logs/0.8/0.8_J_tok6e8/gdn_s0.log); R1=$(v logs/0.8/0.8_J_tok6e8/gdn_s1.log)
while :; do
  a0=$(v logs/0.9/0.9_S_tok6e8/ahop2_s0.log); a1=$(v logs/0.9/0.9_S_tok6e8/ahop2_s1.log)
  [ -n "$a0" ] && [ -z "$said0" ] && { log "0.9_S ahop2_s0 step 1001: $a0 vs 0.8_J gdn_s0 $R0 -> d $(python3 -c "print(f'{$a0-$R0:+.4f}')") (rule waits for s1)"; said0=1; }
  [ -n "$a0" ] && [ -n "$a1" ] && break
  pgrep -f "[n]b_0.9_S" > /dev/null || { log "ahop2Rule: no 0.9_S process left; stopped watching"; exit 0; }
  sleep 30
done
read d0 d1 stop <<< $(python3 -c "
d0=$a0-$R0; d1=$a1-$R1; m=(d0+d1)/2
print(f'{d0:+.4f} {d1:+.4f}', 'stop' if (m > -0.004 and min(d0,d1) >= -0.006) else 'keep')")
log "0.9_S ahop2 interim rule at step 1001: d_s0 $d0, d_s1 $d1 -> $stop"
if [ "$stop" = stop ]; then
  for q in 0.9_S_ahop2_s0 0.9_S_ahop2_s1 0.9_S_ahop2_x_s0 0.9_S_ahop2_x_s1; do
    bash $D/endrun.sh $q "interim rule at step 1001 (ahop2 d $d0, $d1; ahop2_x stops with ahop2 since ahop3 stopped)"
  done
fi
