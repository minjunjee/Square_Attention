#!/bin/bash
# swapX.sh <pause|end> <card uuid> <old run ids, comma (e.g. 0.9_S_ahop3_s1)> <items "V:sha:group:row:seed:micro:cap;..."> [reason]
# Stop the named runs on that card and start the replacements there at once. Nothing is stopped unless the card's room after the
# stop covers every replacement (cap + 2 each, + 0.5). pause: last.pt kept, queue lines to priority 50. end: lines marked done.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
MODE=$1; U=$2; OLD=$3; ITEMS=$4; WHY=${5:-}
case $MODE in pause|end) ;; *) echo "mode must be pause or end"; exit 2;; esac
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
for it in ${ITEMS//;/ }; do IFS=: read -r V S g row sd m cap <<< "$it"; NB=$(ls code/${V%_*}/${V}\ *.ipynb); [ "$(sha256sum "$NB" | cut -c1-64)" = $S ] || { log "swapX: $V sha mismatch; nothing done"; exit 9; }; done
touch $D/hold
room=$(python3 $D/room.py --json | python3 -c "import json,sys; print(json.load(sys.stdin)['$U'])")
free=0; LPS=""
for q in ${OLD//,/ }; do
  ov=$(echo $q | cut -d_ -f1-2); r=${q#${ov}_}
  set -- $(grep "^$q " $D/sched_state.txt | tail -1 | sed -n "s/.*launcher \([0-9]*\) card \(....\).*/\1 \2/p")
  [ "${2:-}" = "${U: -4}" ] || { log "swapX: $q is not live on ${U: -4}; nothing done"; rm -f $D/hold; exit 3; }
  ps -o args= -p $1 | grep -q "$ov " || { log "swapX: launcher $1 of $q is not a $ov launcher; nothing done"; rm -f $D/hold; exit 3; }
  cap=$(python3 -c "
import json
d=json.load(open('ckpt/0.6/gpu_ledger/$U.json'))
print(sum(e['cap_gb'] for e in d['runs'] if e['what']=='$r' or e['what']=='${r%_s*}_hs2-4-8_s${r##*_s}'))")
  python3 -c "import sys; sys.exit(0 if $cap > 0 else 1)" || { log "swapX: no ledger entry '$r' on ${U: -4}; nothing done"; rm -f $D/hold; exit 3; }
  free=$(python3 -c "print($free + $cap + 2)"); LPS="$LPS $1"
done
need=$(python3 -c "print(sum(float(x.split(':')[6]) + 2 for x in '$ITEMS'.split(';') if x) + 0.5)")
python3 -c "import sys; sys.exit(0 if $room + $free >= $need else 1)" || { log "swapX ${U: -4}: room $room + freed $free < need $need; nothing stopped"; rm -f $D/hold; exit 4; }
log "swapX ${U: -4}: room $room + freed $free >= need $need; $MODE $OLD ${WHY:+($WHY) }for [$ITEMS]"
for lp in $LPS; do kill -TERM -- -$lp; done
for i in $(seq 1 48); do n=0; for lp in $LPS; do n=$((n + $(ps -eo pgid= | awk -v g=$lp '$1==g' | wc -l))); done; [ $n -eq 0 ] && break; sleep 5; done
[ $n -eq 0 ] || { log "swapX: stopped groups still have $n process(es) after 240 s; replacements NOT started (hold kept for a check)"; exit 5; }
for q in ${OLD//,/ }; do
  ov=$(echo $q | cut -d_ -f1-2); r=${q#${ov}_}; row=${r%_s*}; sd=${r##*_s}
  log "$q ${MODE}ed: $(grep -h 'stopped by a signal' logs/0.9/${ov}_tok*/$r.log | tail -1 | cut -c1-110)"
  grep -v "^$q " $D/sched_state.txt > $D/st.new && cat $D/st.new > $D/sched_state.txt && rm -f $D/st.new
  if [ $MODE = pause ]; then sed -i "s/^[0-9]* \($ov [0-9a-f]* [0-9] $row $sd \)/50 \1/" $D/queue.txt
  else sed -i "s/^\([0-9]* $ov [0-9a-f]* [0-9] $row $sd \)/#ended \1/" $D/queue.txt; echo "$q done $(TZ=Asia/Seoul date +%H:%M) (ended: $WHY)" >> $D/sched_state.txt; fi
done
sleep 5
for it in ${ITEMS//;/ }; do
  IFS=: read -r V S g row sd m cap <<< "$it"; NB=$(ls code/${V%_*}/${V}\ *.ipynb); id=${V}_${row}_s${sd}; out=logs/sched/$id.out
  grep -q "^$id " $D/sched_state.txt && { log "$id already in the state file; skipped"; continue; }
  [ -f $out ] && mv $out $out.prev_$(date +%H%M%S)
  nohup timeout 0 bash -c "[ \"\$(sha256sum \"$NB\"|cut -c1-64)\" = $S ] || exit 9; CUDA_VISIBLE_DEVICES=$U NB_MODE=train NB_GROUP=$g NB_ROWS=$row NB_SEEDS=$sd NB_MICRO_BS=$m NB_MEM_CAP_GB=$cap NB_PARALLEL=1 NB_GPU_LIMIT_GB=${LIMIT:-93} scripts/nbrun.sh \"$NB\"; echo LAUNCHER EXIT \$?" > $out 2>&1 < /dev/null &
  lp=$!; res=""
  for i in $(seq 1 48); do sleep 5; grep -q ": started " $out && { res=started; break; }; grep -q "LAUNCHER EXIT\|no visible GPU has room\|does not fit" $out && { res=failed; break; }; done
  [ -z "$res" ] && res=started
  [ $res = started ] && echo "$id started $(TZ=Asia/Seoul date +%H:%M) launcher $lp card ${U: -4}" >> $D/sched_state.txt
  log "$id $res on ${U: -4} (booking $(python3 -c "print($cap+2)"), in place of $OLD): $(grep -h ': started \|Error\|not starting\|EXIT' $out | tail -1 | cut -c1-140)"
done
rm -f $D/hold; log "swapX ${U: -4}: hold off"
