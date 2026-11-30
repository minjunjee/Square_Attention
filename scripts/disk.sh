#!/bin/sh
# Disk report and retention check, the same on every GPU server.
#   scripts/disk.sh <server|all> report      read-only: free space, the project by category, what the rule may remove
#   scripts/disk.sh <server> clean           dry run: exactly the paths the rule marks removable, with size and reason
#   scripts/disk.sh <server> clean --apply   deletes exactly that list after a confirmation (type DELETE at a terminal;
#                                            without one, DISK_CONFIRM=yes), path by path, each checked again on the
#                                            server just before it goes; every path is logged in <project>/logs/disk_clean.log
#                                            there and the run gets one line in notes/research_log.csv (scripts/note.sh)
# The rule (CLAUDE.md): per run keep the final model, best.pt and the newest milestones; last.pt goes once the run has
# finished; results, logs and meaningful bests are never removed. Categories (ckpt = <project>/ckpt, tmp = the tmp root):
#   (a) final models: *.pt in ckpt outside .run folders                                   keep
#   (b) best.pt, best.json inside .run folders                                            keep
#   (c) last.pt of a run whose folder has done.json                                       removable
#   (d) last.pt of a run without done.json                                                keep (needed to resume)
#   (e) step_<N>.pt beyond the newest KEEP_MILESTONES of a run                            removable
#   (f) tmp/smoke_* and tmp/probe_* folders (or, when a folder holds <YYYYmmdd_HHMMSS> run folders, those run folders;
#       the files beside them, e.g. probe.json, stay) with nothing newer than SMOKE_AGE_H hours and no live process of
#       that notebook                                                                     removable
#   (g) tmp/nbrun/*.py converted notebooks older than NBRUN_AGE_D days and in no live command line     removable
#   (h) package and kernel caches in tmp (uv_cache, pip_cache, triton_cache, torchinductor_*)          listed, never removed
#   (i) logs/ and results/, with the file count of the local copy in backup/<server>/ (scripts/backup.sh)   keep
#   (j) ckpt per period, and whether every candidate of the period is decided (dashboard/status.json)   listed, never removed
# Live: a process of the server user (ps -u, read once per scan and again before every delete) whose command line holds
# the run's candidate version (0.6_B) or <folder>/<run>, the version or name of a smoke_/probe_ folder, or the hash part of
# a converted script's name. Anything whose version cannot be read, a scan that did not finish, or an unreadable process
# list makes nothing removable. Nothing is ever killed. Only the project root and the tmp root are scanned.
# Deletes: never a symlink or a path through one, only under the server's project ckpt (c, e) or tmp root (f, g),
# rm -rf only for an (f) folder in which nothing is newer than the age limit, and only if the list the server computes at
# that moment is byte for byte the list that was shown (sha256), so nothing that was not shown can go.
set -u
SELF=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/$(basename -- "$0")
cd "$(dirname "$SELF")/.."

# ---- thresholds
FREE_MIN_GB=100          # ALARM when the project's filesystem has less free space than this (GiB) ...
FREE_MIN_PCT=10          # ... or less than this share free (%)
SYS_MAX_PCT=92           # ALARM when the system filesystem is fuller than this (%)
SMOKE_AGE_H=24           # (f) smoke_/probe_ folders: nothing inside newer than this many hours
NBRUN_AGE_D=7            # (g) converted notebook scripts older than this many days
KEEP_MILESTONES=2        # (e) milestones kept per run (the newest)
TIMEOUT_S=90             # one server's scan, including the ssh connection
APPLY_TIMEOUT_S=600
MLML_RELEASED=${MLML_RELEASED:-0}   # the operator sets 1 when hinton, bengio and lecun are released to this project

# ---- servers: name, helper (script[:first argument]), project root, tmp root, system filesystem, state
SERVERS='
cs103    scripts/cs103.sh        /data/daehan/Square_Attention   /data/daehan/tmp                    /  released
penguin  scripts/penguin.sh      /home/penguin/Square_Attention  /home/penguin/Square_Attention/tmp  /  released
hinton   scripts/mlml.sh:hinton  /work/daehan/Square_Attention   /work/daehan/tmp                    /  mlml
bengio   scripts/mlml.sh:bengio  /work/daehan/Square_Attention   /work/daehan/tmp                    /  mlml
lecun    scripts/mlml.sh:lecun   /work/daehan/Square_Attention   /work/daehan/tmp                    /  mlml
'

usage() { echo "usage: $0 <cs103|penguin|hinton|bengio|lecun|all> report | $0 <server> clean [--apply]" >&2; exit 64; }
kst() { TZ=Asia/Seoul date '+%Y-%m-%d %H:%M KST'; }

# sets H_SCRIPT H_ARG R_ROOT R_TMP R_SYS R_STATE for server $1; fails for an unknown name
server_row() {
  line=$(printf '%s\n' "$SERVERS" | awk -v s="$1" '$1 == s && NF == 6')
  [ -n "$line" ] || return 1
  set -- $line
  H_SCRIPT=${2%%:*}; H_ARG=""; [ "$H_SCRIPT" = "$2" ] || H_ARG=${2#*:}
  R_ROOT=$3; R_TMP=$4; R_SYS=$5; R_STATE=$6
}

# 0 when the server may be contacted; prints why not otherwise
reachable_rules() {
  if [ "$R_STATE" = mlml ] && [ "$MLML_RELEASED" != 1 ]; then
    echo "$1: not released (the MLML servers stay untouched until the operator sets MLML_RELEASED=1)"; return 1
  fi
  [ -f "$H_SCRIPT" ] || { echo "$1: helper $H_SCRIPT is missing"; return 1; }
  return 0
}

# runs the remote part below on server $1 in mode $2 (scan | apply) with the list hash $3; prints its output
remote() {
  body=$(awk 'f && $0 !~ /^[ \t]*#/ { print } /^# ==== remote part/ { f = 1 }' "$SELF")
  cmd="ROOT='$R_ROOT' TMP='$R_TMP' SYSM='$R_SYS' MODE='$2' WANT='${3:-}' SMOKE_S=$((SMOKE_AGE_H * 3600)) NBRUN_S=$((NBRUN_AGE_D * 86400)) KEEPM=$KEEP_MILESTONES
$body"
  to=$TIMEOUT_S; [ "$2" = apply ] && to=$APPLY_TIMEOUT_S
  if [ -n "$H_ARG" ]; then set -- "$H_SCRIPT" "$H_ARG" run "$cmd"; else set -- "$H_SCRIPT" run "$cmd"; fi
  perl -e 'alarm shift; exec @ARGV' "$to" "$@" 2>/dev/null
}

ended() { [ "$(printf '%s\n' "$1" | tail -n 1)" = END ]; }

count_files() { if [ -d "$1" ]; then find "$1" -type f 2>/dev/null | wc -l | tr -d ' '; else echo -1; fi; }

# period <TAB> closed/open, from the candidate notes the dashboard collected (verdict; older notes without one: status)
period_states() {
  python3 -I - 2>/dev/null <<'PY' || true
import json, re
try:
    d = json.load(open("dashboard/status.json"))
except Exception:
    raise SystemExit(0)
closed = {"done", "adopted", "rejected", "partial", "replaced", "best-so-far"}
per = {}
for n in d.get("notes", []):
    if n.get("type") != "candidate" or not n.get("version"):
        continue
    v = (n.get("verdict") or "").strip()
    dec = (not re.search("진행 중|다시 실행", v)) if v else n.get("status") in closed
    per.setdefault(n["version"].split("_")[0], []).append((n["version"], dec))
for p, cs in sorted(per.items()):
    op = sorted(v for v, dec in cs if not dec)
    if not op:
        print(f"{p}\tclosed: all {len(cs)} candidates decided")
    else:
        more = " ..." if len(op) > 4 else ""
        print(f"{p}\topen: {len(op)} of {len(cs)} undecided ({', '.join(op[:4])}{more})")
PY
}

format_report() {   # stdin: the scan output of server $1
  PSTATE=$(period_states) WHEN=$(kst) awk -F '\t' -v S="$1" -v ROOT="$R_ROOT" -v TMPR="$R_TMP" \
    -v FMIN="$FREE_MIN_GB" -v FPCT="$FREE_MIN_PCT" -v SPCT="$SYS_MAX_PCT" -v KEEPM="$KEEP_MILESTONES" \
    -v AGEH="$SMOKE_AGE_H" -v AGED="$NBRUN_AGE_D" \
    -v LL="$(count_files "backup/$1/run_logs")" -v LR="$(count_files "backup/$1/results")" '
function hum(b,  i, u) { split("B K M G T P", u, " "); i = 1; while (b >= 1024 && i < 6) { b /= 1024; i++ }
  return i == 1 ? sprintf("%dB", b) : sprintf("%.1f%s", b, u[i]) }
function v(k) { return (k in B) ? B[k] : 0 }
function c(k) { return (k in N) ? N[k] : 0 }
function row(lab, k, rule) { printf "%-48s %8s %8d  %s\n", lab, hum(v(k)), c(k), rule }
function held(k, why) { return c(k) ? sprintf(" (held back, %s: %s in %d)", why, hum(v(k)), c(k)) : "" }
function bk(loc, rem) { if (loc < 0) return "no local backup folder"
  return loc >= rem ? sprintf("local backup has %d files (all, by count)", loc) : sprintf("local backup has %d of %d files", loc, rem) }
function top3(arr,   k, i, bk_, bv, s, used) { split("", used); s = ""
  for (i = 1; i <= 3; i++) { bk_ = ""; bv = 0
    for (k in arr) if (!(k in used) && arr[k] > bv) { bv = arr[k]; bk_ = k }
    if (bk_ == "") break
    used[bk_] = 1; s = s (s == "" ? "" : ", ") bk_ " " hum(bv) }
  return s == "" ? "none" : s }
$1 == "F" { FZ[$2] = $3 + 0; FA[$2] = $4 + 0; FP[$2] = $5; FM[$2] = $6; next }
$1 == "K" { B[$2] = $3 + 0; N[$2] = $4 + 0; next }
$1 == "P" { PB[$2] = $3 + 0; PN[$2] = $4 + 0; np++; PK[np] = $2; next }
$1 == "O" { if ($2 == "proj") OP[$3] = $4 + 0; else OT[$3] = $4 + 0; next }
$1 == "W" { W[++nw] = $2; next }
END {
  printf "== %s  %s\n", S, ENVIRON["WHEN"]
  printf "%-30s %9s %9s %5s\n", "filesystem", "size", "free", "use"
  if ("project" in FZ) printf "  project %-20s %9s %9s %5s\n", FM["project"], hum(FZ["project"]), hum(FA["project"]), FP["project"]
  if ("system" in FZ) printf "  system  %-20s %9s %9s %5s%s\n", FM["system"], hum(FZ["system"]), hum(FA["system"]), FP["system"], (FM["system"] == FM["project"] ? "  (same filesystem)" : "")
  printf "project %s: %s in %d files; tmp %s: %s in %d files\n", ROOT, hum(v("tot_proj")), c("tot_proj"), TMPR, hum(v("tot_tmp")), c("tot_tmp")
  printf "%-48s %8s %8s  %s\n", "category", "size", "files", "rule"
  row("(a) final models (*.pt outside .run folders)", "a", "keep" (c("a_nodone") ? sprintf(" (%d without a finished run folder)", c("a_nodone")) : ""))
  row("(b) best.pt and best.json", "b", "keep")
  row("(c) last.pt of finished runs (done.json)", "c", "REMOVABLE" held("c_held", "live run or unsure"))
  row("(d) last.pt of unfinished runs", "d", "keep: needed to resume" (c("d_idle") ? sprintf("; no live process: %s in %d", hum(v("d_idle")), c("d_idle")) : ""))
  row("(e) milestones beyond the newest " KEEPM " of a run", "e", "REMOVABLE" held("e_held", "live run or unsure"))
  row("    milestones, the newest " KEEPM " of each run", "e_keep", "keep")
  row("(f) smoke_/probe_ folders idle over " AGEH " h", "f", "REMOVABLE" held("f_held", "unsure"))
  row("    smoke_/probe_ folders recent, live or unclear", "f_keep", "keep")
  row("(g) tmp/nbrun scripts unused over " AGED " days", "g", "REMOVABLE" held("g_held", "unsure"))
  row("    tmp/nbrun scripts recent or in use", "g_keep", "keep")
  hs = 0; hn = 0; for (k in B) if (k ~ /^h_/) { hs += B[k]; hn += N[k]; HC[substr(k, 3)] = B[k] }
  printf "%-48s %8s %8d  %s\n", "(h) package and kernel caches", hum(hs), hn, "never removed here: " top3(HC)
  row("(i) logs", "logs", "keep; " bk(LL, c("logs")))
  row("    results", "results", "keep; " bk(LR, c("results")))
  print "(j) checkpoints by period (listed for the owner; never removed by this tool)"
  n = split(ENVIRON["PSTATE"], PL, "\n"); for (i = 1; i <= n; i++) if (split(PL[i], q, "\t") == 2) ST[q[1]] = q[2]
  for (i = 2; i <= np; i++) { t = PK[i]; for (j = i - 1; j >= 1 && PK[j] > t; j--) PK[j + 1] = PK[j]; PK[j + 1] = t }
  for (i = 1; i <= np; i++) printf "    %-6s %8s %8d  %s\n", PK[i], hum(PB[PK[i]]), PN[PK[i]], ((PK[i] in ST) ? ST[PK[i]] : "no candidate notes")
  printf "other: project %s in %d files (%s); run records (done.json, ...) %s in %d; other ckpt files %s in %d; other tmp %s in %d (%s)\n", hum(v("other_proj")), c("other_proj"), top3(OP), hum(v("runrec")), c("runrec"), hum(v("ckpt_other")), c("ckpt_other"), hum(v("tmp_other")), c("tmp_other"), top3(OT)
  for (i = 1; i <= nw; i++) print "WARNING " S ": " W[i]
  printf "removable by the rule: %.2f GB in %d files\n", (v("c") + v("e") + v("f") + v("g")) / 1073741824, c("c") + c("e") + c("f") + c("g")
  if (!("project" in FZ) || !("system" in FZ)) print "WARNING " S ": filesystem sizes could not be read"
  if ("project" in FZ) { fa = FA["project"]; pct = FZ["project"] > 0 ? 100 * fa / FZ["project"] : 0
    if (fa < FMIN * 1073741824 || pct < FPCT) printf "ALARM %s: project filesystem %s has %s free (%.0f%%), under %d GB or %d%%\n", S, FM["project"], hum(fa), pct, FMIN, FPCT }
  if ("system" in FZ) { sp = FP["system"]; sub(/%/, "", sp)
    if (sp + 0 > SPCT) printf "ALARM %s: system filesystem %s is %s%% full, over %d%%\n", S, FM["system"], sp, SPCT }
}'
}

format_list() {   # stdin: the scan output of server $1; the removable paths and their sum
  awk -F '\t' -v S="$1" '
function hum(b,  i, u) { split("B K M G T P", u, " "); i = 1; while (b >= 1024 && i < 6) { b /= 1024; i++ }
  return i == 1 ? sprintf("%dB", b) : sprintf("%.1f%s", b, u[i]) }
$1 == "R" { n++; printf "%s  %8s  %6d files  %s  (%s)\n", $2, hum($3), $4, $5, $6; B[$2] += $3; N[$2] += $4; tb += $3; tn += $4 }
$1 == "W" { print "WARNING " S ": " $2 }
END { s = ""; split("c e f g", K, " ")
  for (i = 1; i <= 4; i++) if (N[K[i]]) s = s sprintf("%s%s %s in %d", (s == "" ? "" : ", "), K[i], hum(B[K[i]]), N[K[i]])
  printf "removable by the rule: %.2f GB in %d files (%d paths)%s\n", tb / 1073741824, tn, n, (s == "" ? "" : ": " s) }'
}

report_one() {
  server_row "$1" || { echo "$1: unknown server"; return 64; }
  reachable_rules "$1" || return 3
  out=$(remote "$1" scan) || true
  ended "$out" || { echo "$1: unreachable at $(kst)"; return 2; }
  printf '%s\n' "$out" | format_report "$1"
}

clean_one() {   # $1 server, $2 = --apply or empty
  server_row "$1" || { echo "$1: unknown server" >&2; return 64; }
  reachable_rules "$1" || return 3
  out=$(remote "$1" scan) || true
  ended "$out" || { echo "$1: unreachable at $(kst)"; return 2; }
  echo "== $1 $(kst): paths the rule marks removable (c finished last.pt, e old milestones, f idle smoke_/probe_, g old nbrun)"
  printf '%s\n' "$out" | format_list "$1"
  if [ "$2" != --apply ]; then
    echo "dry run: nothing deleted. To delete exactly these paths: scripts/disk.sh $1 clean --apply"; return 0
  fi
  hash=$(printf '%s\n' "$out" | awk -F '\t' '$1 == "H" { print $2 }')
  case "$hash" in *[!0-9a-f]*|'') echo "no list hash from $1: nothing deleted" >&2; return 1 ;; esac
  [ ${#hash} -eq 64 ] || { echo "bad list hash from $1: nothing deleted" >&2; return 1; }
  nr=$(printf '%s\n' "$out" | awk -F '\t' '$1 == "R"' | wc -l | tr -d ' ')
  [ "$nr" -gt 0 ] || { echo "nothing to delete"; return 0; }
  if [ -t 0 ]; then
    printf 'Type DELETE to delete exactly these %s paths on %s: ' "$nr" "$1"; read -r ans || ans=""
    [ "$ans" = DELETE ] || { echo "not confirmed: nothing deleted"; return 1; }
  elif [ "${DISK_CONFIRM:-}" != yes ]; then
    echo "no terminal: set DISK_CONFIRM=yes to confirm; nothing deleted" >&2; return 1
  fi
  res=$(remote "$1" apply "$hash") || true
  printf '%s\n' "$res" | grep -v '^END$'
  ended "$res" || echo "WARNING: the connection ended before the server finished; see $R_ROOT/logs/disk_clean.log there"
  summary=$(printf '%s\n' "$res" | awk -F '\t' '
    $1 == "DELETED" { n++; b += $3; f += $4; B[$2] += $3 } $1 == "REFUSED" { r++ } $1 == "FAILED" { x++ }
    END { s = ""; for (k in B) s = s sprintf(" %s %.2f GB", k, B[k] / 1073741824)
          printf "%d paths, %d files, %.2f GB deleted (%s); refused %d, failed %d", n, f, b / 1073741824, (s == "" ? "none" : substr(s, 2)), r, x }')
  echo "$1: $summary"
  scripts/note.sh change "디스크 정리 $1" "scripts/disk.sh $1 clean --apply: $summary. 경로별 기록은 서버의 $R_ROOT/logs/disk_clean.log." disk >/dev/null 2>&1 \
    || echo "WARNING: scripts/note.sh failed; record this clean by hand" >&2
}

[ "$#" -ge 2 ] || usage
target=$1; mode=$2; flag=${3:-}
case "$mode" in
  report)
    [ "$#" -eq 2 ] || usage
    if [ "$target" = all ]; then
      for s in $(printf '%s\n' "$SERVERS" | awk 'NF == 6 { print $1 }'); do report_one "$s" || true; echo; done
      exit 0
    fi
    report_one "$target"; exit $? ;;
  clean)
    [ "$target" != all ] || { echo "clean takes one server, not all" >&2; exit 64; }
    case "$#:$flag" in 2:|3:--apply) ;; *) usage ;; esac
    clean_one "$target" "$flag"; exit $? ;;
  *) usage ;;
esac
exit 0

# ==== remote part: sent as the command of the server helper, runs on the server (POSIX sh, GNU find/coreutils, any awk)
# Inputs set in front of it: ROOT TMP SYSM MODE (scan | apply) WANT (list hash for apply) SMOKE_S NBRUN_S KEEPM.
# Output lines (tab separated): F filesystem, K category total, P period total, O other top-level size, W warning,
# R removable path, H list hash; in apply mode DELETED / REFUSED / FAILED per path; the last line is END.
# The marker word below is in this program text only, so the process list leaves out this shell and its subshells.
set -f
export LC_ALL=C
TAB=$(printf '\t')
U=$(id -un)
NOW=$(date +%s)
case "$ROOT" in /?*/?*) ;; *) echo "W${TAB}bad project root $ROOT"; echo END; exit 3 ;; esac
case "$TMP" in /?*/?*) ;; *) echo "W${TAB}bad tmp root $TMP"; echo END; exit 3 ;; esac

pslist() { ps -u "$U" -ww -o args= 2>/dev/null | grep -v -e DISKSH_SELF_7f3a; }
dfl() { df -P -B1 "$2" 2>/dev/null | awk -v t="$1" 'NR == 2 { printf "F\t%s\t%s\t%s\t%s\t%s\n", t, $2, $4, $5, $6 }'; }
vtag() { printf '%s\n' "$1" | awk '{ if (match($0, /[0-9]+\.[0-9]+_[A-Z]+/)) print substr($0, RSTART, RLENGTH) }'; }
nbkey() { k=$(printf '%s\n' "$1" | sed -n 's/.*\(_[0-9a-f][0-9a-f]*\.py\)$/\1/p'); [ -n "$k" ] || k=$1; printf '%s\n' "$k"; }
islive() { case "$P" in *"$1"*) return 0 ;; esac; return 1; }

scan() {
  [ -n "$PS" ] && printf '%s\n' "$PS" | sed "s/^/S$TAB/"
  if [ -d "$ROOT" ]; then
    timeout 40 find "$ROOT" -xdev -ignore_readdir_race -path "$TMP" -prune -o ! -path "*[[:cntrl:]]*" -printf "%y\t%s\t%T@\t%p\n" 2>/dev/null
    echo "X${TAB}$?"
  else
    echo "X${TAB}1"
  fi
  if [ -d "$TMP" ]; then
    timeout 40 find "$TMP" -xdev -ignore_readdir_race ! -path "*[[:cntrl:]]*" -printf "%y\t%s\t%T@\t%p\n" 2>/dev/null
    echo "X${TAB}$?"
  else
    echo "W${TAB}no tmp folder $TMP"
  fi
}

AWKPROG='
function add(k, s, n) { KB[k] += s; KN[k] += n }
function pre(q, r) { return substr(q, 1, length(r) + 1) == r "/" }
function vt(q) { if (match(q, /[0-9]+\.[0-9]+_[A-Z]+/)) return substr(q, RSTART, RLENGTH); return "" }
function live(t, k2) { if (!PSOK || t == "") return 1; if (index(PS, t)) return 1; if (k2 != "" && index(PS, k2)) return 1; return 0 }
function out(c, s, n, q, why) { if (INC || !PSOK) { add(c "_held", s, n); return }
  add(c, s, n); printf "R\t%s\t%.0f\t%d\t%s\t%s\n", c, s, n, q, why }
function unit(u, b1) { if (f) { US[u] += s; UF[u]++ } else { US[u] += 0; UF[u] += 0 }
  if (m > UM[u]) UM[u] = m; if (y != "f" && y != "d") UBAD[u] = 1; UB[u] = b1 }
function projent(  rel, a, n, d, b, rel2, t, k2, rb) {
  if (!f) return
  add("tot_proj", s, 1)
  if (pre(p, LG)) { add("logs", s, 1); return }
  if (pre(p, RE)) { add("results", s, 1); return }
  if (!pre(p, CK)) { rel = substr(p, length(ROOT) + 2); sub(/\/.*/, "", rel); OP[rel] += s; add("other_proj", s, 1); return }
  rel = substr(p, length(CK) + 2); n = split(rel, a, "/")
  if (n < 2) { add("ckpt_other", s, 1); return }
  PB[a[1]] += s; PN[a[1]]++
  d = p; sub(/\/[^\/]*$/, "", d); b = a[n]
  if (d !~ /\.run$/) {
    if (b ~ /\.pt$/) { add("a", s, 1); nfin++; FR[nfin] = substr(p, 1, length(p) - 3) ".run" } else add("ckpt_other", s, 1)
    return }
  rel2 = substr(rel, length(a[1]) + 2); t = vt(rel2)
  rb = a[n - 1]; sub(/\.run$/, "", rb); k2 = a[n - 2] "/" rb
  if (b == "last.pt") { LP[d] = p; LS[d] = s; LT[d] = t; LK[d] = k2; return }
  if (b == "done.json") { DONE[d] = 1; add("runrec", s, 1); return }
  if (b == "best.pt" || b == "best.json") { add("b", s, 1); return }
  if (b ~ /^step_[0-9]+\.pt$/) { nm++; MP[nm] = p; MD[nm] = d; MS[nm] = s; MN[nm] = substr(b, 6, length(b) - 8) + 0
    MT[nm] = t; MK[nm] = k2; ML[d] = ML[d] " " nm; return }
  add("runrec", s, 1) }
function tmpent(  rel, a, n, b1, u) {
  rel = substr(p, length(TMP) + 2); n = split(rel, a, "/"); b1 = a[1]
  if (f) add("tot_tmp", s, 1)
  if (b1 ~ /^(smoke|probe)_./) {
    if (n == 1) { T1[b1] = y; if (y == "d") unit(b1, b1); else if (f) { add("tmp_other", s, 1); OT[b1] += s }; return }
    if (T1[b1] != "d") return
    if (n == 2 && y == "d" && a[2] ~ TS) { HASTS[b1] = 1; TSU[b1 "/" a[2]] = 1 }
    u = b1 "/" a[2]
    if (u in TSU) unit(u, b1); else unit(b1, b1)
    return }
  if (b1 == "nbrun" && n == 2 && f && (a[2] ~ /\.py$/ || a[2] ~ /\.py\.tmp\./)) {
    ng++; GP[ng] = p; GS[ng] = s; GM[ng] = m; GK[ng] = match(a[2], /_[0-9a-f]+\.py$/) ? substr(a[2], RSTART) : a[2]; return }
  if (!f) return
  if (b1 ~ /^(uv_cache|pip_cache|triton_cache|torchinductor_.*)$/) { add("h_" b1, s, 1); return }
  add("tmp_other", s, 1); OT[b1] += s }
BEGIN { CK = ROOT "/ckpt"; LG = ROOT "/logs"; RE = ROOT "/results"; PSOK = 0; INC = 0
  TS = "^[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]$" }
$1 == "S" { q = substr($0, 3); if (q != "") { PS = PS "\n" q; PSOK = 1 }; next }
$1 == "X" { if ($2 != "0") INC = 1; next }
$1 == "W" { print; next }
NF < 4 { next }
{ y = $1; s = $2 + 0; m = $3 + 0; p = $4; f = (y == "f") }
p == ROOT || p == TMP { next }
pre(p, TMP) { tmpent(); next }
pre(p, ROOT) { projent(); next }
END {
  if (!PSOK) print "W\tthe process list could not be read: nothing is marked removable"
  if (INC) print "W\tthe scan did not finish (timeout or read error): nothing is marked removable"
  for (d in LP) {
    if (d in DONE) { if (live(LT[d], LK[d])) add("c_held", LS[d], 1); else out("c", LS[d], 1, LP[d], "run finished (done.json); its final model and best.pt stay") }
    else { add("d", LS[d], 1); if (!live(LT[d], LK[d])) add("d_idle", LS[d], 1) } }
  for (i = 1; i <= nm; i++) {
    nk = split(ML[MD[i]], L, " "); r = 0
    for (j = 1; j <= nk; j++) if (MN[L[j]] > MN[i]) r++
    if (r < KEEPM) add("e_keep", MS[i], 1)
    else if (live(MT[i], MK[i])) add("e_held", MS[i], 1)
    else out("e", MS[i], 1, MP[i], "older than the newest " KEEPM " milestones of its run") }
  for (i = 1; i <= nfin; i++) if (!(FR[i] in DONE)) add("a_nodone", 0, 1)
  for (u in UB) {
    b1 = UB[u]
    if (u == b1 && (b1 in HASTS)) { add("f_keep", US[u], UF[u]); continue }
    t = vt(b1)
    if (t == "" || UBAD[u] || UM[u] >= NOW - SMOKE_S || live(t, b1)) add("f_keep", US[u], UF[u])
    else out("f", US[u], UF[u], TMP "/" u, "temporary folder of " t ", nothing newer than " SMOKE_S / 3600 " h, no live process") }
  for (i = 1; i <= ng; i++) {
    if (GM[i] >= NOW - NBRUN_S || live(GK[i], "")) add("g_keep", GS[i], 1)
    else out("g", GS[i], 1, GP[i], "converted notebook older than " NBRUN_S / 86400 " days, in no live command line") }
  for (k in KB) printf "K\t%s\t%.0f\t%d\n", k, KB[k], KN[k]
  for (k in PB) printf "P\t%s\t%.0f\t%d\n", k, PB[k], PN[k]
  for (k in OP) printf "O\tproj\t%s\t%.0f\n", k, OP[k]
  for (k in OT) printf "O\ttmp\t%s\t%.0f\n", k, OT[k] }
'

# why path $2 of category $1 may not be deleted now; prints nothing when it may
check() {
  c=$1; q=$2
  case "$q" in /*) ;; *) echo "not an absolute path"; return ;; esac
  case "$q" in *//*|*/./*|*/../*|*/.|*/..) echo "path is not clean"; return ;; esac
  case "$c" in
    c|e) case "$q" in "$ROOT"/ckpt/?*) ;; *) echo "not under $ROOT/ckpt"; return ;; esac ;;
    f|g) case "$q" in "$TMP"/?*) ;; *) echo "not under $TMP"; return ;; esac ;;
    *) echo "unknown category $c"; return ;;
  esac
  [ -L "$q" ] && { echo "is a symlink"; return; }
  [ -e "$q" ] || { echo "no longer exists"; return; }
  [ "$(readlink -f -- "$q")" = "$q" ] || { echo "the path goes through a symlink"; return; }
  P=$(pslist)
  [ -n "$P" ] || { echo "the process list could not be read"; return; }
  name=${q##*/}; dir=${q%/*}
  case "$c" in
    c|e)
      [ -f "$q" ] || { echo "not a regular file"; return; }
      case "$dir" in *.run) ;; *) echo "not inside a .run folder"; return ;; esac
      rel=${q#"$ROOT"/ckpt/}; rel2=${rel#*/}; t=$(vtag "$rel2")
      [ -n "$t" ] || { echo "candidate version unknown"; return; }
      islive "$t" && { echo "candidate $t has a live process"; return; }
      pd=${dir%/*}; pd=${pd##*/}; rn=${dir##*/}; rn=${rn%.run}
      islive "$pd/$rn" && { echo "run $pd/$rn has a live process"; return; } ;;
  esac
  case "$c" in
    c)
      [ "$name" = last.pt ] || { echo "not last.pt"; return; }
      [ -f "$dir/done.json" ] || { echo "run not finished (no done.json)"; return; } ;;
    e)
      n=$(printf '%s\n' "$name" | sed -n 's/^step_\([0-9][0-9]*\)\.pt$/\1/p')
      [ -n "$n" ] || { echo "not a milestone name"; return; }
      nums=$(find "$dir" -maxdepth 1 -type f -name "step_*.pt" -printf "%f\n" | sed -n 's/^step_\([0-9][0-9]*\)\.pt$/\1/p' | sort -n)
      total=$(printf '%s\n' "$nums" | grep -c .)
      [ "$total" -gt "$KEEPM" ] || { echo "only $total milestones in its run"; return; }
      lim=$(printf '%s\n' "$nums" | tail -n "$KEEPM" | head -n 1)
      [ "$n" -lt "$lim" ] || { echo "one of the newest $KEEPM milestones"; return; } ;;
    f)
      [ -d "$q" ] || { echo "not a folder"; return; }
      rel=${q#"$TMP"/}
      case "$rel" in */*/*) echo "too deep for a temporary folder"; return ;; esac
      b1=${rel%%/*}
      case "$b1" in smoke_?*|probe_?*) ;; *) echo "not a smoke_/probe_ folder"; return ;; esac
      case "$rel" in
        */*) b2=${rel#*/}
             case "$b2" in [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]) ;; *) echo "not a timestamped run folder"; return ;; esac ;;
        *) [ -z "$(find "$q" -mindepth 1 -maxdepth 1 -type d -name "[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]" -print -quit)" ] \
             || { echo "holds timestamped run folders: only those may go"; return; } ;;
      esac
      [ -z "$(find "$q" -xdev -mmin "-$((SMOKE_S / 60))" -print -quit)" ] || { echo "something inside is newer than the age limit"; return; }
      [ -z "$(find "$q" ! -type f ! -type d -print -quit)" ] || { echo "holds a symlink or special file"; return; }
      t=$(vtag "$b1")
      [ -n "$t" ] || { echo "notebook version unknown"; return; }
      islive "$t" && { echo "notebook $t has a live process"; return; }
      islive "$b1" && { echo "a live process uses $b1"; return; } ;;
    g)
      [ -f "$q" ] || { echo "not a regular file"; return; }
      [ "$dir" = "$TMP/nbrun" ] || { echo "not directly in $TMP/nbrun"; return; }
      case "$name" in *.py|*.py.tmp.*) ;; *) echo "not a converted notebook"; return ;; esac
      [ -n "$(find "$q" -maxdepth 0 -mmin "+$((NBRUN_S / 60))" -print)" ] || { echo "newer than the age limit"; return; }
      islive "$(nbkey "$name")" && { echo "in a live command line"; return; } ;;
  esac
}

PS=$(pslist)
OUT=$(scan | awk -F '\t' -v ROOT="$ROOT" -v TMP="$TMP" -v NOW="$NOW" -v SMOKE_S="$SMOKE_S" -v NBRUN_S="$NBRUN_S" -v KEEPM="$KEEPM" "$AWKPROG")
RL=$(printf '%s\n' "$OUT" | grep "^R$TAB" | sort)
H=$(printf '%s\n' "$RL" | cut -f1-5 | sha256sum | cut -c1-64)
case "$MODE" in
  scan)
    dfl project "$ROOT"
    dfl system "$SYSM"
    printf '%s\n' "$OUT" | grep -v "^R$TAB"
    [ -n "$RL" ] && printf '%s\n' "$RL"
    echo "H${TAB}$H"
    echo END ;;
  apply)
    [ "$WANT" = "$H" ] || { echo "W${TAB}the removable list is not the one that was shown (it changed since): nothing deleted"; echo END; exit 4; }
    [ -n "$RL" ] || { echo END; exit 0; }
    LOG="$ROOT/logs/disk_clean.log"
    [ -d "$ROOT/logs" ] || mkdir -p "$ROOT/logs"
    printf '%s\n' "$RL" | while IFS="$TAB" read -r k c bytes nf q why; do
      [ "$k" = R ] || continue
      r=$(check "$c" "$q")
      if [ -n "$r" ]; then printf 'REFUSED\t%s\t%s\t%s\t%s\t%s\n' "$c" "$bytes" "$nf" "$q" "$r"; continue; fi
      printf '%s\t%s\t%s\t%s\t%s\tdeleting (%s)\n' "$(TZ=Asia/Seoul date '+%F %T KST')" "$c" "$bytes" "$nf" "$q" "$why" >> "$LOG" \
        || { printf 'REFUSED\t%s\t%s\t%s\t%s\t%s\n' "$c" "$bytes" "$nf" "$q" "log not writable"; continue; }
      if [ "$c" = f ]; then rm -rf --one-file-system -- "$q"; else rm -f -- "$q"; fi
      if [ -e "$q" ] || [ -L "$q" ]; then
        printf '%s\t%s\t%s\t%s\t%s\tFAILED\n' "$(TZ=Asia/Seoul date '+%F %T KST')" "$c" "$bytes" "$nf" "$q" >> "$LOG"
        printf 'FAILED\t%s\t%s\t%s\t%s\n' "$c" "$bytes" "$nf" "$q"
      else
        printf 'DELETED\t%s\t%s\t%s\t%s\n' "$c" "$bytes" "$nf" "$q"
      fi
    done
    echo END ;;
  *) echo "W${TAB}unknown mode $MODE"; echo END ;;
esac
