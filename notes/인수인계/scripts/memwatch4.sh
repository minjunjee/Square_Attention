#!/bin/bash
# Mac-side memory watch with the safety action (bash 3.2 safe). Every 20 s, memory.used of our seven cs103 GPUs (1,2,3,4,5,6,7) (by
# UUID only). Prints a line when a GPU level changes: EMPTY (<1), UNDER80 (<80, idle by the user rule), ok, WARN85 (>85), OVER94 (>94). While a GPU is
# above 94 GiB (user rule 2026-11-30: peak sum per card up to 94) it TERMs the newest training run of this project on that GPU (cs103 /data/daehan/tmp/dbg/newest_term.py,
# the run saves last.pt), at most once per 60 s per GPU, and prints what it did. Two failed reads in a row: one line.
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Square_Attention || exit 1
p1=ok; p2=ok; p3=ok; p4=ok; p5=ok; p6=ok; p7=ok; a1=0; a2=0; a3=0; a4=0; a5=0; a6=0; a7=0; nf=0
while :; do
  if o=$(scripts/cs103.sh run 'nvidia-smi --id=GPU-50776127-27b1-9aa1-3419-85b292da4f04,GPU-37da427c-e23c-7d0f-9283-075083ce9ac9,GPU-a7b392fa-70f7-934d-38c5-898360e57d31,GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419,GPU-cff86157-308b-5bfb-7f38-3a9801628cf9,GPU-6c3df329-6760-6320-4613-e6a25973be69,GPU-446f0d79-347a-62cb-f394-be4a9f8b410e --query-gpu=uuid,memory.used --format=csv,noheader,nounits' 2>/dev/null) && [ -n "$o" ]; then
    nf=0
    while IFS=, read -r u m; do
      u=$(echo "$u" | tr -d ' '); m=$(echo "$m" | tr -d ' ')
      case "$u" in *50776127*) g=1 ;; *37da427c*) g=2 ;; *a7b392fa*) g=3 ;; *23d6f53a*) g=6 ;; *cff86157*) g=7 ;; *6c3df329*) g=4 ;; *446f0d79*) g=5 ;; *) continue ;; esac
      gib=$(awk -v m="$m" 'BEGIN{printf "%.1f", m/1024}')
      case "$m" in ''|*[!0-9]*) continue ;; esac
      l=ok
      [ "$m" -lt $((80 * 1024)) ] && l=UNDER80
      [ "$m" -lt 1024 ] && l=EMPTY
      [ "$m" -gt $((85 * 1024)) ] && l=WARN85
      [ "$m" -gt $((94 * 1024)) ] && l=OVER94
      eval "pv=\$p$g; la=\$a$g"
      if [ "$pv" != "$l" ]; then echo "$(TZ=Asia/Seoul date +%H:%M:%S) GPU$g $l: ${gib} GiB used"; eval "p$g=$l"; fi
      now=$(date +%s)
      if [ "$l" = OVER94 ] && [ $((now - la)) -ge 60 ]; then
        r=$(scripts/cs103.sh run "python /data/daehan/tmp/dbg/newest_term.py $u" 2>&1 | tail -1)
        echo "$(TZ=Asia/Seoul date +%H:%M:%S) GPU$g over 94 GiB (${gib}): $r"
        eval "a$g=$now"
      fi
    done <<< "$o"
  else
    nf=$((nf+1)); [ $nf -eq 2 ] && echo "$(TZ=Asia/Seoul date +%H:%M:%S) cs103 memory read failed twice"
  fi
  sleep 20
done
