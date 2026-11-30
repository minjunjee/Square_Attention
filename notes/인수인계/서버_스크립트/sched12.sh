#!/bin/bash
# cs103 launch scheduler v12 (launch agent, 2026-11-29 20:3x; v11 + notebooks of any period folder (code/<period>/, e.g. 0.10); v10 without the grant rules: the user continued the GPU 1-3
# grant, so no 23:59 timeout on any card, 6e8 notebooks on all five cards, no 20:15 / 23:45 cut-offs; v9 + item kind "<prio> CMD <sha> <V> <id> <booking> <limit> <k=v,k=v>"
# for a one-off notebook process (e.g. 0.9_C probe / fine-tunes) with its own NB_GPU_LIMIT_GB; v8 + the per-card limit is read from /data/daehan/tmp/l09/limit
# (default 90; 93 once the notebooks accept it) and passed as NB_GPU_LIMIT_GB; v7 + main 19:18: 0.9_J kda/kda_plain may use GPUs 1-3 until 20:15
# too (their 40 % point comes before 23:50; grant_end.sh stops them at 23:50); v6 + a refusal lowers that card's room estimate for the rest of
# the pass below the refused booking, so the pass does not retry the same card with as large a run; v5 + placement by the GPU 1-3 grant (ends 23:59 KST): 6e8-token
# notebooks only on GPUs 6/7; other rows on 1/2/3 only before 20:15 (to end by ~23:45), never after 23:45; a run on 6/7 gets
# no 23:59 timeout, a run on 1/2/3 keeps it. After every start the pass begins again from the top; every launch re-checks the
# live queue.txt and the hold file). Every 45 s walks queue.txt in priority order and, for each item
# not started, picks ONE card itself (room.py estimate: 90 - used - what the live ledger runs may still take; best fit with
# room >= booking + 0.5) and starts its process with only that card visible; the notebook checks room, lock and ledger again.
# Item kinds (one per line):
#   <prio> <V> <sha> <group> <rows> <seed> <micro> <cap>          training run (0.9_A-family launcher, NB_PARALLEL=1)
#   <prio> BPROBE <sha> <keys,comma> <pcap>                         0.9_B probe (NB_MODE=probe, NB_EVAL_BS=8) once any key's model is done
#   <prio> BEVAL <sha> <key> <kinds> <cap>                          0.9_B eval of one model once it is done and its row has a probe record
# Never stops or signals anything.
D=/data/daehan/tmp/l09
cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
mkdir -p logs/sched; touch $D/sched_state.txt
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" >> $D/sched.log; }
model_done() {  # <fam/name> -> 0 if its done.json and final .pt are here
  local fam=${1%%/*} name=${1#*/} dir
  case "$fam" in 0.8_J) dir=ckpt/0.8/0.8_J_tok6e8;; 0.8_L) dir=ckpt/0.8/0.8_L_tok6e8;; 0.7_B) dir=ckpt/0.7/0.7_B_tok6e8;; 0.9_A) dir=ckpt/0.9/0.9_A_tok6e8;; *) return 1;; esac
  [ -f $dir/$name.run/done.json ] && [ -f $dir/$name.pt ]
}
row_of() { local n=${1#*/}; n=${n%_s[0-9]}; echo ${n%_hs2-4-8}; }
probe_rec() {   # <row> -> 0 if results/probe_0.9_B.jsonl has a fitting record of this row at eval_bs 8
  python3 -c "
import json, sys
ok = False
for l in open('results/probe_0.9_B.jsonl'):
    r = json.loads(l)
    if r.get('row') == '$1' and r.get('eval_bs') == 8 and not r.get('oom'): ok = True
sys.exit(0 if ok else 1)" 2>/dev/null
}
log "scheduler v12 start pid $$"
while :; do
  [ -f $D/hold ] && { sleep 45; continue; }
  TL=$(( $(TZ=Asia/Seoul date -d '2026-11-29 23:59' +%s) - $(date +%s) )); [ $TL -gt 60 ] || TL=60
  again=0
  LIM=$(cat $D/limit 2>/dev/null || echo 90); case $LIM in 90|93) ;; *) LIM=90;; esac
  ROOMJSON=$(python3 $D/room.py --json)                       # once per pass: a start ends the pass, and the launcher re-checks
  sort -n -k1,1 -s $D/queue.txt > $D/queue.sorted
  while read -r line; do
    read -r prio V S A1 A2 A3 A4 A5 <<< "$line"
    case "$prio" in ''|\#*) continue;; esac
    case "$V" in
      BPROBE) id=BPROBE_${A1}; bk=$(python3 -c "print($A2 + 2)"); ready=0
              for k in ${A1//,/ }; do model_done $k && ready=1; done
              [ $ready = 1 ] || continue
              allrec=1; for k in ${A1//,/ }; do probe_rec $(row_of $k) || allrec=0; done
              [ $allrec = 1 ] && { grep -q "^$id " $D/sched_state.txt || echo "$id done $(TZ=Asia/Seoul date +%H:%M) (records there)" >> $D/sched_state.txt; continue; }
              nbv=0.9_B;;
      BEVAL)  id=BEVAL_${A1}_${A2}; bk=$(python3 -c "print($A3 + 2)")
              model_done $A1 || continue
              probe_rec $(row_of $A1) || continue
              nbv=0.9_B;;
      CMD)    id=CMD_${A2}; bk=$A3; nbv=$A1; CMDLIM=$A4; CMDENV=$(echo "$A5" | tr ',' ' ');;
      *)      id=${V}_${A2}_s${A3}; bk=$(python3 -c "print($A5 + 2)"); nbv=$V;;
    esac
    grep -q "^$id \(started\|failed\|done\)" $D/sched_state.txt && continue
    card=$(echo "$ROOMJSON" | python3 -c "
import json, sys, time, datetime
r = json.load(sys.stdin); bk = $bk
G67 = {'GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419', 'GPU-cff86157-308b-5bfb-7f38-3a9801628cf9'}
now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))
big = '$nbv' in ('0.9_J', '0.9_E', '0.9_A', '0.9_K', '0.9_G', '0.9_H', '0.9_I')   # 6e8-token notebooks: cannot end before 23:59
big = big and not ('$nbv' == '0.9_J' and '$A2' in ('kda', 'kda_plain'))   # main 19:18 exception
early = (now.hour, now.minute) < (20, 15)
allowed = set(r)                                            # v11: every card (grant continued)
ok = sorted((v, u) for u, v in r.items() if u in allowed and v >= bk + 0.5)
print(ok[0][1] if ok else '')")
    [ -n "$card" ] || continue
    [ -f $D/hold ] && break                                    # held during the pass: stop the pass
    grep -qxF -- "$line" $D/queue.txt || { log "$id: line no longer in queue.txt; not launched"; continue; }
    ILIM=$LIM; [ "$V" = CMD ] && ILIM=$CMDLIM
    NB=$(ls code/${nbv%_*}/${nbv}\ *.ipynb 2>/dev/null)
    if [ -z "$NB" ] || [ "$(sha256sum "$NB" | cut -c1-64)" != "$S" ]; then log "$id: notebook sha is not $S; skipped"; continue; fi
    out=logs/sched/$(echo $id | tr '/,' '__').out; [ -f $out ] && mv $out $out.prev
    case "$V" in
      BPROBE) ENVS="NB_MODE=probe NB_EVAL_BS=8 NB_PROBE_CAP_GB=$A2 NB_ONLY=$A1"; okpat="0.9_B probe .*: peak reserved\|PROBE EXIT";;
      BEVAL)  ENVS="NB_MODE=eval NB_EVAL_BS=8 NB_KINDS=$A2 NB_MEM_CAP_GB=$A3 NB_ONLY=$A1"; okpat="function check passed\|: started 20";;
      CMD)    ENVS="$CMDENV"; okpat="capped itself\|cap checked\|: started \|probe_c\|peak reserved";;
      *)      ENVS="NB_MODE=train NB_GROUP=$A1 NB_ROWS=$A2 NB_SEEDS=$A3 NB_MICRO_BS=$A4 NB_MEM_CAP_GB=$A5 NB_PARALLEL=1"; okpat=": started ";;
    esac
    TLR=0                                                      # v11: no timeout on any card
    nohup timeout $TLR bash -c "[ \"\$(sha256sum \"$NB\"|cut -c1-64)\" = $S ] || exit 9; CUDA_VISIBLE_DEVICES=$card $ENVS NB_GPU_LIMIT_GB=$ILIM scripts/nbrun.sh \"$NB\"; echo LAUNCHER EXIT \$?" > $out 2>&1 < /dev/null &
    lp=$!; res=""
    for i in $(seq 1 48); do
      sleep 5
      if grep -q "$okpat" $out; then res=started; break; fi
      if grep -q "no visible GPU has room\|does not fit\|held by another start" $out; then res=refused; break; fi
      if grep -q "LAUNCHER EXIT" $out; then res=failed; break; fi
    done
    case "$res" in
      started) echo "$id started $(TZ=Asia/Seoul date +%H:%M) launcher $lp card ${card: -4}" >> $D/sched_state.txt; log "$id STARTED on ${card: -4} (booking $bk): $(grep -h "$okpat" $out | tail -1 | cut -c1-140)"; again=1; break;;
      refused) log "$id refused on ${card: -4} (estimate said room)"; ROOMJSON=$(echo "$ROOMJSON" | python3 -c "import json,sys; r=json.load(sys.stdin); r['$card']=min(r['$card'], $bk - 0.6); print(json.dumps(r))"); for j in 1 2 3 4 5 6; do ps -p $lp > /dev/null || break; sleep 5; done;;
      failed) if grep -q "LAUNCHER EXIT 0" $out; then echo "$id done $(TZ=Asia/Seoul date +%H:%M)" >> $D/sched_state.txt; log "$id finished at once (nothing to do?): $(tail -2 $out | head -1 | cut -c1-160)";
              else echo "$id failed $(TZ=Asia/Seoul date +%H:%M)" >> $D/sched_state.txt; log "$id FAILED: $(grep -h 'Error\|not starting\|Traceback\|EXIT\|stopping' $out | tail -2 | cut -c1-200)"; fi;;
      *) echo "$id started $(TZ=Asia/Seoul date +%H:%M) launcher $lp card ${card: -4} (no start line within 240 s)" >> $D/sched_state.txt; log "$id alive without a start line after 240 s on ${card: -4}; counted as started";;
    esac
  done < $D/queue.sorted
  [ $again = 1 ] && { sleep 5; continue; }
  sleep 45
done
