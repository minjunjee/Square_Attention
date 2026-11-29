#!/bin/bash
# snapwatch.sh: early within-notebook reads of the 0.10 candidates at step 1001 (plan note 14,
# notes/0.9/연구 계획: 지금 문제를 정확히 가르기.md). Lives outside the repo: /data/daehan/tmp/l09/snapwatch.sh on cs103.
#
# Every SNAP_INTERVAL s (60):
#   1. For each listed run (both members of every pair below, every seed): read its progress (the last "step N/2288" line of
#      logs/0.10/<V>_tok6e8/<run>.log) and its best.json. A training run writes best.pt / best.json at an evaluation (every 143
#      steps) whose validation loss is the lowest so far, so while best.json says step 1001, best.pt is the step-1001 model
#      (last.pt is written every 30 minutes of wall time, not at 1001). Then, once, if /data has >= SNAP_MIN_FREE_GB free:
#      copy best.pt, best.json and the training args (vars(args), from last.pt) to temporary names in
#      ckpt/0.10/snap1001/<V>/ and rename them to <run>.pt, <run>.json, <run>.args.json (the .pt last) when best.pt kept its
#      inode and best.json still says 1001. A run whose best.json passes 1001 without a copy is MISSED; then both members of
#      each of its pairs (that seed) are also copied at SNAP_FALLBACK (1144), so the pair is still read at one shared step.
#   2. When both members of a pair have a snapshot at the same step: one notebook snapshot child per member (the notebook's
#      new analysis cell, NB_SNAP_RUN), at most SNAP_SLOTS at once, one GPU each (round robin over the watcher's
#      CUDA_VISIBLE_DEVICES). The child admits itself through the notebook's own admit_gpu: the GPU's lock, room for
#      NB_MEM_CAP_GB (SNAP_CAP_GB, 8) + 2 GiB under NB_GPU_LIMIT_GB (93), its process cap before any GPU tensor, the ledger
#      (8 + 2 = 10 GiB booked). Exit 75 = not admitted now (retried on the next GPU); 3 = the check failed (not retried);
#      4 = memory near or over the cap (all later children stop: $ST/memstop).
#   3. When the set of checked per-token files changes: 0.10_H part R pairs mode on the CPU (NB_R_PAIRS, NB_R_TOKDIR),
#      output results/h_0.10_H/r/pairs_valtok_snap<step>.json and logs/r_pairs_snap<step>.log.
# It never stops, signals or restarts a training run and never calls nvidia-smi; it only reads the runs' files.
# Start (launch agent, from the Mac):
#   CS103_DEVICES=<UUIDs of GPU 1..7, comma separated> scripts/cs103.sh bg snapwatch 'bash /data/daehan/tmp/l09/snapwatch.sh'
# Log: logs/snapwatch.out on cs103. Stop: kill <its pid> (children finish on their own).
set -u
umask 022
REPO=/data/daehan/Square_Attention
ST=/data/daehan/tmp/l09/snapwatch_state
STEP1=${SNAP_STEP:-1001}                  # the shared step (first evaluation at or after 40%: 143 x 7)
STEP2=${SNAP_FALLBACK:-1144}              # the next evaluation, for pairs with a missed member
INTERVAL=${SNAP_INTERVAL:-60}
MIN_FREE_GB=${SNAP_MIN_FREE_GB:-60}
CAP_GB=${SNAP_CAP_GB:-8}                  # the child's process cap; the ledger books CAP_GB + 2
GPU_LIMIT=${SNAP_GPU_LIMIT_GB:-93}
SLOTS=${SNAP_SLOTS:-2}
MAX_WAIT_TRIES=${SNAP_MAX_WAIT_TRIES:-240}   # exit-75 retries per snapshot before giving up
MAX_ERR=${SNAP_MAX_ERR:-2}                # other failures per snapshot before giving up
UNTIL=$(( $(date +%s) + ${SNAP_UNTIL_H:-16} * 3600 ))
PY="$REPO/.venv/bin/python"
IFS=',' read -r -a GPUS <<< "${SNAP_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
# version  treatment  control  seeds   (run names without _s<seed>; plan note 14)
PAIRS='
0.10_B square_pow_noaux square_final_noaux 0,1
0.10_B square_clean_noaux square_final_noaux 0,1
0.10_B square_clean_noaux square_pow_noaux 0,1
0.10_C stack_plain_hs2-4-8 stack 0,1,2
0.10_C stack stack_nowin 0,1,2
0.10_C stack_nowin_plain_hs2-4-8 stack_nowin 0,1
0.10_C stack_nowin sg_vres 0,1
0.10_D plain_k2_hs2-4-8 gdn_k2 0,1
0.10_E sel_hop sel 0,1
0.10_E sel rand_sel 0,1
0.10_F dtt_hop dtt 0,1
0.10_G slow2_hop_hs2-4-8 fast2_hop_hs2-4-8 0,1
0.10_G slow2_hop_clean_hs2-4-8 slow2_hop_hs2-4-8 0,1
'
mkdir -p "$ST"
cd "$REPO" || exit 1
now() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
say() { echo "[$(now) KST] $*"; }
[ -x "$PY" ] || { say "no $PY"; exit 1; }
[ "${#GPUS[@]}" -ge 1 ] && [ -n "${GPUS[0]}" ] || { say "no GPU list (CUDA_VISIBLE_DEVICES or SNAP_GPUS)"; exit 1; }
for g in "${GPUS[@]}"; do case "$g" in GPU-*) ;; *) say "not a UUID: $g"; exit 1;; esac; done

nb_of() { local f; for f in "$REPO/code/0.10/$1 "*.ipynb; do [ -f "$f" ] && { echo "${f#"$REPO"/}"; return; }; done; }
H_NB=$(nb_of 0.10_H)                       # by version prefix: the server may store the Korean name in another Unicode form
[ -n "$H_NB" ] || { say "no 0.10_H notebook"; exit 1; }

json_step() { python3 -I -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("step", -1)))' "$1" 2>/dev/null || echo -1; }
log_step() { tail -c 65536 "$1" 2>/dev/null | grep -o 'step [0-9]*/[0-9]*' | tail -1 | sed 's/^step \([0-9]*\)\/.*/\1/'; }
free_gb() { df -BG --output=avail /data/daehan 2>/dev/null | tail -1 | tr -dc '0-9'; }
members() { # every "V run" of the pairs, once
  echo "$PAIRS" | while read -r v t c seeds; do
    [ -n "$v" ] || continue
    for s in ${seeds//,/ }; do echo "$v ${t}_s$s"; echo "$v ${c}_s$s"; done
  done | sort -u
}
steps_of() { echo "$STEP1"; [ -f "$ST/need_${STEP2}_$1_$2" ] && echo "$STEP2"; }   # V RUN

missed() { # V RUN STEP: a missed member; at STEP1 its pairs (that seed) are also copied at STEP2
  local v=$1 run=$2 step=$3 pre=${2%_s*} s=${2##*_s}
  touch "$ST/missed_${step}_${v}_$run"
  say "MISSED $v $run at step $step (best.json passed it without a copy)"
  [ "$step" = "$STEP1" ] || return
  echo "$PAIRS" | while read -r pv t c seeds; do
    [ "$pv" = "$v" ] || continue
    case ",$seeds," in *",$s,"*) ;; *) continue;; esac
    if [ "$t" = "$pre" ] || [ "$c" = "$pre" ]; then
      touch "$ST/need_${STEP2}_${v}_${t}_s$s" "$ST/need_${STEP2}_${v}_${c}_s$s"
      say "   -> pair $v $t - $c seed $s will be read at step $STEP2"
    fi
  done
}

snap() { # V RUN STEP -> prints the state; copies once when best.json is at STEP
  local v=$1 run=$2 step=$3
  local rd="$REPO/ckpt/0.10/${v}_tok6e8/$run.run" dd="$REPO/ckpt/0.10/snap$step/$v"
  local dest="$dd/$run.pt" bs fg t ino1 ino2 ls_
  [ -f "$dest" ] && { echo snapped; return; }
  [ -f "$ST/missed_${step}_${v}_$run" ] && { echo missed; return; }
  [ -d "$rd" ] || { echo norun; return; }
  bs=$(json_step "$rd/best.json")
  if [ "$bs" -gt "$step" ]; then missed "$v" "$run" "$step" >&2; echo missed; return; fi
  ls_=$(log_step "$REPO/logs/0.10/${v}_tok6e8/$run.log")
  if [ "$bs" -lt "$step" ] && [ "${ls_:-0}" -ge $((step + 10)) ]; then   # the evaluation at STEP was not the lowest so far
    missed "$v" "$run" "$step" >&2; echo missed; return
  fi
  [ "$bs" = "$step" ] || { echo "wait"; return; }
  fg=$(free_gb)
  if [ -z "$fg" ] || [ "$fg" -lt "$MIN_FREE_GB" ]; then say "DISK /data has ${fg:-?} GB free < $MIN_FREE_GB: $v $run not copied this round" >&2; echo lowdisk; return; fi
  mkdir -p "$dd"
  t="$dd/.$run.tmp$$"
  ino1=$(stat -c %i "$rd/best.pt" 2>/dev/null) || { echo nobest; return; }
  if cp "$rd/best.json" "$t.json" && cp "$rd/best.pt" "$t.pt" && "$PY" -I - "$rd/last.pt" "$t.args.json" "$v" "$run" <<'PYEOF'
import json, sys
import torch
p, out, v, run = sys.argv[1:5]
try:
    st = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
except Exception:
    st = torch.load(p, map_location="cpu", weights_only=False)
a = st["args"]
assert a.get("tag") == v and str(a.get("save", "")).endswith("/" + run + ".pt"), (a.get("tag"), a.get("save"))
with open(out, "w") as f:
    json.dump(a, f)
PYEOF
  then
    ino2=$(stat -c %i "$rd/best.pt" 2>/dev/null)
    if [ "$ino1" = "$ino2" ] && [ "$(json_step "$t.json")" = "$step" ] && [ "$(json_step "$rd/best.json")" = "$step" ] \
       && ! [ "$rd/best.pt" -nt "$rd/best.json" ]; then           # a newer best.pt than best.json: the next evaluation is being written
      mv "$t.args.json" "$dd/$run.args.json" && mv "$t.json" "$dd/$run.json" && mv "$t.pt" "$dest" && {
        say "SNAP $v $run step $step -> $dest ($(du -h "$dest" | cut -f1); /data free $(free_gb) GB)" >&2; echo snapped; return; }
    fi
    say "SNAP $v $run: best.pt or best.json changed during the copy; again next round" >&2
  else
    say "SNAP $v $run: the copy or the args export failed; again next round" >&2
  fi
  rm -f "$t.pt" "$t.json" "$t.args.json"
  echo retry
}

tok_done() { [ -f "$REPO/results/valtok_snap$3/$1/$2_tok.npy" ] && [ -f "$REPO/results/valtok_snap$3/$1/$2.json" ]; }   # V RUN STEP
running() { local pf="$ST/pid_$1"; [ -f "$pf" ] && kill -0 "$(cat "$pf")" 2>/dev/null; }
n_running() { local n=0 pf; for pf in "$ST"/pid_snap_*; do [ -f "$pf" ] && kill -0 "$(cat "$pf")" 2>/dev/null && n=$((n + 1)); done; echo $n; }

reap() {
  local pf key rc n
  for pf in "$ST"/pid_snap_*; do
    [ -f "$pf" ] || continue
    kill -0 "$(cat "$pf")" 2>/dev/null && continue
    key=${pf##*/pid_}
    rc=$(cat "$ST/rc_$key" 2>/dev/null || echo 255)
    rm -f "$pf"
    case "$rc" in
      0) say "VALTOK done $key";;
      75) n=$(( $(cat "$ST/tries_$key" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$ST/tries_$key"
          [ "$n" -ge "$MAX_WAIT_TRIES" ] && { touch "$ST/failed_$key"; say "VALTOK $key: no room after $n tries; given up"; };;
      4) touch "$ST/memstop"; say "VALTOK $key: MEMORY near or over the ${CAP_GB} GiB cap (see its log): no more children until $ST/memstop is removed";;
      3) touch "$ST/failed_$key"; say "VALTOK $key: CHECK FAILED (results/valtok_snap*/*/*_mismatch.json); not retried";;
      *) n=$(( $(cat "$ST/err_$key" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$ST/err_$key"
         say "VALTOK $key: exit $rc (error $n of $MAX_ERR; see its log)"
         [ "$n" -ge "$MAX_ERR" ] && { touch "$ST/failed_$key"; say "VALTOK $key: given up"; };;
    esac
  done
}

GI=0
start_child() { # V RUN STEP
  local v=$1 run=$2 step=$3 nb key log g
  nb=$(nb_of "$v"); [ -n "$nb" ] || { say "no notebook for $v"; return; }
  key="snap_${step}_${v}_$run"
  g=${GPUS[$((GI % ${#GPUS[@]}))]}; GI=$((GI + 1))
  log="$REPO/logs/snapvaltok_${v}_${run}_at$step.log"
  rm -f "$ST/rc_$key"
  ( env -u NB_GPU_MARKER NB_MODE=analyze NB_SNAP_RUN="ckpt/0.10/snap$step/$v/$run.pt" NB_MEM_CAP_GB="$CAP_GB" NB_GPU_LIMIT_GB="$GPU_LIMIT" \
      CUDA_VISIBLE_DEVICES="$g" scripts/nbrun.sh "$nb" >> "$log" 2>&1 < /dev/null; echo $? > "$ST/rc_$key" ) &
  echo $! > "$ST/pid_$key"
  [ "$(cat "$ST/tries_$key" 2>/dev/null || echo 0)" -eq 0 ] && say "VALTOK start $v $run step $step on $g (cap $CAP_GB GiB, ledger $((CAP_GB + 2)) GiB), log $log"
}

children() { # one child per member of every pair with both snapshots at one step
  [ -f "$ST/memstop" ] && return
  local v t c seeds s step x run key
  while read -r v t c seeds; do
    [ -n "$v" ] || continue
    for s in ${seeds//,/ }; do
      for step in "$STEP1" "$STEP2"; do
        [ -f "$REPO/ckpt/0.10/snap$step/$v/${t}_s$s.pt" ] && [ -f "$REPO/ckpt/0.10/snap$step/$v/${c}_s$s.pt" ] || continue
        for x in "$t" "$c"; do
          run="${x}_s$s"; key="snap_${step}_${v}_$run"
          tok_done "$v" "$run" "$step" && continue
          [ -f "$ST/failed_$key" ] && continue
          running "$key" && continue
          [ "$(n_running)" -lt "$SLOTS" ] || return
          start_child "$v" "$run" "$step"
        done
      done
    done
  done <<< "$PAIRS"
}

SPEC=$(echo "$PAIRS" | awk 'NF == 4 {printf "%s%s:%s:%s", (n++ ? "," : ""), $1, $2, $3}')
rpairs() { # STEP: the 0.10_H pairs table when the checked per-token files changed
  local step=$1 dir="$REPO/results/valtok_snap$1" sig files="" key="rpairs_$1" n f
  for f in "$dir"/*/*_tok.npy; do                              # only files whose check record is written (the .json comes last)
    [ -f "$f" ] && [ -f "${f%_tok.npy}.json" ] && files="$files$f"$'\n'
  done
  [ -n "$files" ] || return
  sig=$(echo "$files" | md5sum | cut -c1-12)
  [ "$sig" = "$(cat "$ST/sig_$key" 2>/dev/null)" ] && return
  running "$key" && return
  if [ -f "$ST/rc_$key" ] && [ "$(cat "$ST/rc_$key")" != 0 ]; then
    n=$(( $(cat "$ST/err_${key}_$sig" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$ST/err_${key}_$sig"
    [ "$n" -gt 3 ] && return
    say "RPAIRS step $step: the last run exited $(cat "$ST/rc_$key") (logs/r_pairs_snap$step.log); again"
  fi
  rm -f "$ST/rc_$key"
  ( env -u NB_GPU_MARKER NB_PART=R NB_MODE=analyze NB_R_PAIRS="$SPEC" NB_R_TOKDIR="results/valtok_snap$step" CUDA_VISIBLE_DEVICES= \
      scripts/nbrun.sh "$H_NB" >> "$REPO/logs/r_pairs_snap$step.log" 2>&1 < /dev/null; rc=$?; echo "$rc" > "$ST/rc_$key"
    [ "$rc" = 0 ] && echo "$sig" > "$ST/sig_$key" ) &
  echo $! > "$ST/pid_$key"
  say "RPAIRS step $step: 0.10_H pairs table on the CPU ($(printf %s "$files" | grep -c .) files) -> results/h_0.10_H/r/pairs_valtok_snap$step.json"
}

say "snapwatch: steps $STEP1 (fallback $STEP2), every ${INTERVAL}s, cap ${CAP_GB} GiB (ledger $((CAP_GB + 2))), GPUs ${GPUS[*]}, until $(TZ=Asia/Seoul date -d @"$UNTIL" '+%m-%d %H:%M') KST"
say "pairs: $SPEC"
it=0
while [ "$(date +%s)" -lt "$UNTIL" ]; do
  reap
  status=""
  while read -r v run; do
    for step in $(steps_of "$v" "$run"); do
      st=$(snap "$v" "$run" "$step")
      ls_=$(log_step "$REPO/logs/0.10/${v}_tok6e8/$run.log")
      tk=""; tok_done "$v" "$run" "$step" && tk=" tok"
      status="$status$v/$run@$step:${ls_:--}:$st$tk  "
    done
  done < <(members)
  children
  rpairs "$STEP1"; rpairs "$STEP2"
  [ $((it % 10)) -eq 0 ] && say "status (run@step:log step:state) $status"
  it=$((it + 1))
  sleep "$INTERVAL"
done
say "snapwatch: deadline reached; running children finish on their own"
