#!/bin/bash
# direct.sh <card uuid> <V> <sha> <group> <row> <seed> <micro> <cap>: start one queued training run on that card now through the normal
# launcher (same command as the scheduler), under the hold; writes the state line.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
U=$1; V=$2; S=$3; g=$4; row=$5; sd=$6; m=$7; cap=$8; id=${V}_${row}_s${sd}; out=logs/sched/$id.out
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
NB=$(ls code/${V%_*}/${V}\ *.ipynb); [ "$(sha256sum "$NB" | cut -c1-64)" = $S ] || { log "direct: $V sha mismatch"; exit 9; }
grep -q "^$id " $D/sched_state.txt && { log "direct: $id already in the state file"; exit 3; }
touch $D/hold
room=$(python3 $D/room.py --json | python3 -c "import json,sys; print(json.load(sys.stdin)['$U'])")
[ -f $out ] && mv $out $out.prev_$(date +%H%M%S)
nohup timeout 0 bash -c "[ \"\$(sha256sum \"$NB\"|cut -c1-64)\" = $S ] || exit 9; CUDA_VISIBLE_DEVICES=$U NB_MODE=train NB_GROUP=$g NB_ROWS=$row NB_SEEDS=$sd NB_MICRO_BS=$m NB_MEM_CAP_GB=$cap NB_PARALLEL=1 NB_GPU_LIMIT_GB=${LIMIT:-93} scripts/nbrun.sh \"$NB\"; echo LAUNCHER EXIT \$?" > $out 2>&1 < /dev/null &
lp=$!; res=""
for i in $(seq 1 48); do sleep 5; grep -q ": started " $out && { res=started; break; }; grep -q "LAUNCHER EXIT\|no visible GPU has room\|does not fit" $out && { res=failed; break; }; done
[ -z "$res" ] && res=started
[ $res = started ] && echo "$id started $(TZ=Asia/Seoul date +%H:%M) launcher $lp card ${U: -4}" >> $D/sched_state.txt
log "$id $res on ${U: -4} (direct, booking $(python3 -c "print($cap+2)"), scheduler room was $room incl. reserve): $(grep -h ': started \|resumed\|Error\|not starting\|EXIT' $out | tail -1 | cut -c1-150)"
rm -f $D/hold
