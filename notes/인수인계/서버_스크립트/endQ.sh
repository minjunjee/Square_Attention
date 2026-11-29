#!/bin/bash
# endQ.sh <Q id> <card suffix> <reserve GiB for that card or -> <reason>: end (stop, not pause) one 0.9_Q run; its lines are marked done.
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
q=$1; C=$2; RV=$3; WHY=$4
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
lp=$(grep "^$q " $D/sched_state.txt | tail -1 | sed -n "s/.* launcher \([0-9]*\) card $C.*/\1/p")
[ -n "$lp" ] && ps -o args= -p $lp | grep -q "0.9_Q " || { log "endQ: $q is not a live 0.9_Q launcher on $C; nothing done"; exit 3; }
touch $D/hold
kill -TERM -- -$lp && log "endQ: TERM sent to launcher group $lp ($q, $WHY)"
for i in $(seq 1 48); do n=$(ps -eo pgid= | awk -v g=$lp '$1==g' | wc -l); [ $n -eq 0 ] && break; sleep 5; done
r=${q#0.9_Q_}; row=${r%_s*}; sd=${r##*_s}
log "$q ended: $(grep -h 'stopped by a signal' logs/0.9/0.9_Q_tok3e8/$r.log | tail -1 | cut -c1-110) ($n process(es) left)"
grep -v "^$q " $D/sched_state.txt > $D/st.new && cat $D/st.new > $D/sched_state.txt && rm -f $D/st.new
echo "$q done $(TZ=Asia/Seoul date +%H:%M) (ended: $WHY)" >> $D/sched_state.txt
sed -i "s/^\([0-9]* 0.9_Q [0-9a-f]* [0-9] $row $sd \)/#ended_not_needed_win64 \1/" $D/queue.txt
[ "$RV" != - ] && { python3 -c "
import json; p='$D/reserve.json'
try: r=json.load(open(p))
except Exception: r={}
r['GPU-cff86157-308b-5bfb-7f38-3a9801628cf9' if '$C'=='8cf9' else '$C']=float('$RV'); json.dump(r,open(p,'w'))"; log "reserve on $C set to $RV GiB"; }
rm -f $D/hold
grep " $row $sd " $D/queue.txt | cut -c1-60
