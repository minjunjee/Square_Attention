#!/bin/bash
# directcmd.sh <id> <card uuid> <V> <sha> "<env k=v ...>": start one non-training command (probe / eval / valtok) of notebook V on that
# card now, under the hold; writes the state line CMD_<id>. The notebook's own cap and ledger checks apply.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
export PATH=/data/daehan/tmp/smi_id:$PATH
id=CMD_$1; U=$2; V=$3; S=$4; ENVS=$5; out=logs/sched/$id.out
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
NB=$(ls code/${V%_*}/${V}\ *.ipynb); [ "$(sha256sum "$NB" | cut -c1-64)" = $S ] || { log "directcmd: $V sha mismatch"; exit 9; }
grep -q "^$id started" $D/sched_state.txt && { log "directcmd: $id already started"; exit 3; }
touch $D/hold; [ -f $out ] && mv $out $out.prev_$(date +%H%M%S)
nohup timeout 0 bash -c "[ \"\$(sha256sum \"$NB\"|cut -c1-64)\" = $S ] || exit 9; CUDA_VISIBLE_DEVICES=$U $ENVS NB_GPU_LIMIT_GB=93 scripts/nbrun.sh \"$NB\"; echo LAUNCHER EXIT \$?" > $out 2>&1 < /dev/null &
lp=$!; res=""
for i in $(seq 1 48); do sleep 5; grep -q "capped itself\|cap checked\|capped at\|measurement mode on\|: started " $out && { res=started; break; }; grep -q "LAUNCHER EXIT" $out && { res=failed; break; }; done
[ -z "$res" ] && res=started
[ $res = started ] && echo "$id started $(TZ=Asia/Seoul date +%H:%M) launcher $lp card ${U: -4}" >> $D/sched_state.txt
rm -f $D/hold
log "$id $res on ${U: -4} (direct): $(grep -h 'capped itself\|cap checked\|capped at\|measurement mode on\|Error\|not starting\|EXIT' $out | tail -1 | cut -c1-170)"
