#!/bin/bash
# One command for a verdict. It stops every run of the candidate on both servers, writes the verdict into the
# candidate's note, and logs the decision. The dashboard reads all three by itself (stage, verdict, numbers),
# so nothing else has to be edited by hand.
#   scripts/decide.sh <version> <채택|일부 채택|기각|우위 확인|다시 실행> "<headline>" "<gain_s>" "<adopt_s>" ["<analysis_s>" "<next_s>"]
#   scripts/decide.sh <version> stop "<reason>"        stops the runs and logs why, without a verdict
# Only this project's own processes are touched: python processes of this user whose script is the converted
# notebook of that version (…/nbrun/nb_<version>_<hash>.py). They are found by listing and killed by PID.
set -eu
cd "$(dirname "$0")/.."
[ "$#" -ge 3 ] || { sed -n 2,7p "$0" >&2; exit 64; }
V=$1; VERDICT=$2
NOTE=$(ls notes/*/"$V "*.md 2>/dev/null | head -1)
[ -n "$NOTE" ] || { echo "no note for $V" >&2; exit 66; }
case "$VERDICT" in 채택|"일부 채택"|기각|"우위 확인"|"다시 실행"|stop) ;; *) echo "unknown verdict: $VERDICT" >&2; exit 64 ;; esac

# 1. stop the runs. The pattern is written with [.] so that the remote shell running this line does not match itself.
RE="nbrun/nb_$(printf '%s' "$V" | sed 's/\./[.]/g')_"
REMOTE="for s in TERM KILL; do P=\$(ps -u \"\$(id -un)\" -o pid=,args= | grep -E \"$RE\" | sed -E \"s/^ *([0-9]+) .*/\\\\1/\"); [ -z \"\$P\" ] && break; kill -\$s \$P 2>/dev/null; sleep 10; done; echo \"still running: \$(ps -u \"\$(id -un)\" -o pid=,args= | grep -cE \"$RE\")\""
for H in cs103 penguin; do
  printf '%s: ' "$H"; "scripts/$H.sh" run "$REMOTE" 2>&1 | tail -1 || echo "(could not reach $H)"
done

# 2. the verdict in the note's frontmatter
if [ "$VERDICT" = stop ]; then
  scripts/note.sh decision "$V 실행 중지" "$3" "$V" done
  echo "stopped $V"; exit 0
fi
[ "$#" -ge 5 ] || { echo "a verdict needs headline, gain_s and adopt_s" >&2; exit 64; }
python3 - "$NOTE" "$VERDICT" "$3" "$4" "$5" "${6:-}" "${7:-}" <<'PY'
import re, sys
path, verdict, headline, gain, adopt, analysis, nxt = sys.argv[1:8]
head, body = open(path).read().split("\n---\n", 1)
kv = dict(verdict=verdict, headline=headline, gain_s=gain, adopt_s=adopt)
if analysis: kv["analysis_s"] = analysis
if nxt: kv["next_s"] = nxt
for k, v in kv.items():
    line = f'{k}: "' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if re.search(rf"^{k}:.*$", head, re.M):
        head = re.sub(rf"^{k}:.*$", lambda m: line, head, count=1, flags=re.M)
    else:
        head += "\n" + line
open(path, "w").write(head + "\n---\n" + body)
PY

# 3. the research log
scripts/note.sh decision "$V 판정: $VERDICT" "$3 / 달라진 것: $4 / 가져갈 것: $5" "$V" done
echo "decided $V: $VERDICT  ($NOTE)"
