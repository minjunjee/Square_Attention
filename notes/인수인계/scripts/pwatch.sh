#!/bin/bash
# Mac-side watch of penguin (read-only). Every 30 s reads the last 30 samples (about 60 s) of logs/hw_penguin.log.
# Emits one line only when the level changes: OK (<90C), WARM (some sample >=90C), CRIT (any sample >=95C: the user's
# limit since 2026-11-29 16:59; above 95 C the penguin-side loop tmp/ops/heatloop.sh stops one thing, at most every 3 min; reported here), plus memory used >115 GiB, a stale logger (>30 s), and
# unreachable twice in a row.
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Square_Attention || exit 1
prev=""; n=0
while :; do
  o=$(scripts/penguin.sh run 'tail -30 logs/hw_penguin.log | awk "{for(i=1;i<=NF;i++){split(\$i,a,\"=\"); if(a[1]==\"hottest_zone_c\"){v=a[2]+0; if(v>mx)mx=v; if(mn==\"\"||v<mn)mn=v}; if(a[1]==\"mem_avail_gib\")ma=a[2]}; ts=\$1} END{print mx, mn, ma, ts}"; date +%s; date -d "$(tail -1 logs/hw_penguin.log | cut -d" " -f1)" +%s' 2>&1) || o="UNREACHABLE $o"
  case "$o" in
    UNREACHABLE*) n=$((n+1)); [ $n -eq 2 ] && echo "$(TZ=Asia/Seoul date +%H:%M:%S) penguin unreachable twice: $(printf '%s' "$o" | tr '\n' ' ' | cut -c1-160)" ;;
    *) n=0
       set -- $(printf '%s' "$o" | tr '\n' ' ')
       mx=${1:-0}; mn=${2:-0}; ma=${3:-0}; now=${5:-0}; last=${6:-0}
       lvl=OK
       awk -v x="$mx" 'BEGIN{exit !(x>=90)}' && lvl=WARM
       awk -v x="$mx" 'BEGIN{exit !(x>=95)}' && lvl=CRIT
       awk -v a="$ma" 'BEGIN{exit !(a>0 && 121-a>115)}' && lvl="$lvl+MEM"
       [ $((now - last)) -gt 30 ] && lvl="$lvl+STALE"
       hg=$(scripts/penguin.sh run 'cat logs/heatguard.out' 2>/dev/null)   # actions of the penguin-side loop (tmp/ops/heatloop.sh: above 95 C stop one thing)
       nl=$(printf '%s\n' "$hg" | grep -c . || true)
       if [ -n "${hgn:-}" ] && [ "$nl" -gt "$hgn" ]; then printf '%s\n' "$hg" | tail -n $((nl - hgn)) | sed "s/^/$(TZ=Asia/Seoul date +%H:%M:%S) penguin HEATGUARD: /"; fi
       hgn=$nl
       if [ "$lvl" != "$prev" ]; then echo "$(TZ=Asia/Seoul date +%H:%M:%S) penguin $lvl: zone max ${mx} min ${mn} C over last minute, mem avail ${ma} GiB, logger age $((now - last)) s"; prev=$lvl; fi ;;
  esac
  sleep 30
done
