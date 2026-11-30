#!/bin/bash
# pauseonly.sh <run id> <reason>: pause one training run (TERM to its launcher group, last.pt kept). Its queue lines are commented
# (#paused_main2208) so it does not come back by itself (main 22:08: compute goes to the stack line; 3e8 screens are not resumed).
D=/data/daehan/tmp/l09; cd /data/daehan/Square_Attention || exit 1
q=$1; WHY=$2; ov=$(echo $q | cut -d_ -f1-2); r=${q#${ov}_}; row=${r%_s*}; sd=${r##*_s}
log() { echo "$(TZ=Asia/Seoul date +%H:%M:%S) $*" | tee -a $D/sched.log; }
lp=$(grep "^$q " $D/sched_state.txt | tail -1 | sed -n "s/.* launcher \([0-9]*\) card.*/\1/p")
[ -n "$lp" ] && ps -o args= -p $lp | grep -q "$ov " || { log "pauseonly: $q has no live $ov launcher; nothing done"; exit 3; }
kill -TERM -- -$lp && log "pauseonly: TERM to $q (launcher group $lp): $WHY"
for i in $(seq 1 48); do n=$(ps -eo pgid= | awk -v g=$lp '$1==g' | wc -l); [ $n -eq 0 ] && break; sleep 5; done
log "$q paused: $(grep -h 'stopped by a signal' logs/0.9/${ov}_tok*/$r.log | tail -1 | cut -c1-110) ($n left)"
grep -v "^$q " $D/sched_state.txt > $D/st.new && cat $D/st.new > $D/sched_state.txt && rm -f $D/st.new
sed -i "s/^\([0-9]* $ov [0-9a-f]* [0-9] $row $sd \)/#paused_main2208 \1/" $D/queue.txt
