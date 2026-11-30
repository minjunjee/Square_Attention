#!/bin/bash
# penguin auto-filler v4. v3 counted only lines started in the last 10 minutes, so on 2026-11-29 a probe started at 20:14
# (cap 47.5) was counted at its current use after 10 min and a training run was added at 20:34 (machine 106/115 GiB).
# The practical audit caught it at 20:37. v4 counts budgets, not current use: every live job started by this filler keeps
# its full budget until its scope ends.
# Every 60 s, start the FIRST pending line of tmp/ops/pqueue.txt (name|GiB|command) whose budget fits. All of these must hold:
#   - sum of budgets of live jobs (tmp/ops/pqueue.live) + this budget <= 115 GiB (the user's machine limit, margin already included: "115까지 위험이 아니라니까? 내가 애초에 여유 잡아서 한 거야", 2026-11-29);
#   - used now + this budget <= 115 GiB;
#   - the hottest zone over the last minute < 94 C (the user's limit is 95; below it only watch);
#   - at least 90 s since the last start;
#   - for a 'probe*' line, no other probe live.
# budget = 13 GiB for eval* lines (cap 9.5 + CPU ~2.3 + slack; their GiB field stays the cgroup MemoryMax), else the line's GiB.
# Started lines go to tmp/ops/pqueue.done ('name epoch GiB'); log logs/pfill.out. The notebooks' own memory rules still apply.
cd /home/penguin/Square_Attention || exit 1
Q=tmp/ops/pqueue.txt; DONE=tmp/ops/pqueue.done; LIVE=tmp/ops/pqueue.live; touch $Q $DONE $LIVE
last=0
budget() { case "$1" in eval*) echo 13 ;; *) echo "$2" ;; esac; }
while :; do
  now=$(date +%s)
  t=$(mktemp)
  while read -r unit b name; do
    [ -n "$unit" ] || continue
    systemctl --user is-active --quiet "$unit" && echo "$unit $b $name"
  done < $LIVE > "$t"; mv "$t" $LIVE
  committed=$(awk '{s+=$2} END {print s+0}' $LIVE)
  used=$(free -g | awk '/Mem:/ {print $3}')
  hot=$(tail -30 logs/hw_penguin.log | awk '{for(i=1;i<=NF;i++){split($i,a,"="); if(a[1]=="hottest_zone_c"){v=a[2]+0; if(v>m)m=v}}} END{print m+0}')
  probing=$(awk '$3 ~ /^probe/ {n++} END {print n+0}' $LIVE)
  if [ $((now - last)) -ge 90 ] && awk -v h="$hot" 'BEGIN{exit !(h<94)}'; then
    while IFS='|' read -r name gib cmd; do
      case "$name" in ''|\#*) continue;; esac
      awk -v n="$name" '$1==n {f=1} END {exit !f}' $DONE && continue
      case "$name" in probe*) [ "$probing" -gt 0 ] && continue ;; esac
      b=$(budget "$name" "$gib")
      [ $((committed + b)) -le 115 ] && [ $((used + b)) -le 115 ] || continue
      unit="pq-$(printf '%s' "$name" | tr -c 'A-Za-z0-9_-' '_')-$now"
      echo "$(date '+%F %T') start $name (live budgets ${committed} + ${b} GiB, used ${used}, hottest ${hot} C, unit ${unit})"
      setsid nohup systemd-run --user --scope --unit="$unit" --quiet -p MemoryMax=${gib}G -p MemorySwapMax=0 -- bash -c "$cmd" > logs/pq_$name.out 2>&1 < /dev/null &
      echo "$name $now $gib" >> $DONE; echo "$unit.scope $b $name" >> $LIVE; last=$now
      break
    done < $Q
  fi
  sleep 60
done
