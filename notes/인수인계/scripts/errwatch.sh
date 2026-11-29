#!/bin/bash
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Square_Attention
seen=""
while true; do
  out=$( {
    cat dashboard/sync_problems.txt 2>/dev/null | grep -E "RULE|HOST|DISK|TEST|SYNC" | grep -v "검증 기록의 해시와 지금 노트북 파일의 해시가 다르다" | sed 's/^/SYNC /'
    age=$(( $(date +%s) - $(stat -f %m dashboard/status.json) )); [ "$age" -gt 150 ] && echo "STALE 대시보드 수집이 2분 넘게 멈춤"
    python3 - <<'PY' 2>/dev/null
import json
d=json.load(open("dashboard/status.json"))
for r in d.get("runs",[]):
    st=str(r.get("status",""))
    if st in ("error","failed","오류") or "error" in st.lower():
        print("RUNERR", r.get("tag") or r.get("version") or r.get("nb") or "", r.get("name") or r.get("run") or "", str(r.get("err") or r.get("error") or r.get("msg") or "")[:160])
PY
  } | sort -u )
  new=$(comm -13 <(echo "$seen" | sort -u) <(echo "$out" | sort -u))
  [ -n "$new" ] && echo "$new"
  seen="$out"
  sleep 30
done
