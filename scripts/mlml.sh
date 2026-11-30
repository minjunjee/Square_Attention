#!/bin/sh
# MLML lab GPU servers (hinton, bengio, lecun) for Square_Attention, with the rules of CREDENTIAL/CANREAD/MLML.md and of the
# servers' own guide enforced (/etc/slurm/templates/gpu-agent-guide.md and /etc/slurm/skills/mlml-slurm/SKILL.md; the guide wins).
# The password is passed with sshpass -f only; never read or print the credential files.
# Adapted from toy-neo/scripts/mlml.sh: the same subcommands and hard-rule guards. Its GPU count covers every job of the user
# on every MLML cluster (both projects; each server is its own Slurm cluster, so it counts with sq-all), so toy-neo and
# Square_Attention stay together at 4 GPUs or fewer.
#
#   scripts/mlml.sh <server> first                    prints (does not run) the read-only commands for the first contact with <server>
#   scripts/mlml.sh <server> run '<command>'          shell command, CPU only (CUDA_VISIBLE_DEVICES='': the SSH shell sees no GPU
#                                                     anyway), in /work/daehan/Square_Attention
#   scripts/mlml.sh <server> cpu <name> '<command>'   long CPU-only command, detached (nohup, nice -n 10, threads <= 1/4 of the cores,
#                                                     at most 16); log logs/<name>.out
#   scripts/mlml.sh <server> setup                    builds /work/daehan/Square_Attention/.venv in the shell (CPU only, detached,
#                                                     nice -n 10, log logs/setup.out); refuses until the version block below is complete
#   scripts/mlml.sh <server> sync                     pushes scripts/, CLAUDE.md, README.md only (notebooks go one at a time with
#                                                     prep, nb and job; never results, logs, ckpt, data, .venv)
#   scripts/mlml.sh <server> putres <file> <path>    one small file (<= 2 MB) into results/<path> there; refuses a non-empty target
#   scripts/mlml.sh <server> push "<notebook>"       pushes that one notebook only (no job, no command) and prints its sha256 there
#   scripts/mlml.sh <server> prep "<notebook>" '<args>'
#                                                     a CPU-only notebook command ('--train --prep_only 1 ...': the data build),
#                                                     detached like cpu; log logs/prep_<version>.out. The data root is
#                                                     /work/daehan/lm_data: the cs103 line of the notebooks would pick /data/daehan
#                                                     (the shared NFS, which exists on these servers); prep swaps exactly that one
#                                                     line in the converted script (outside the repo) and refuses any other form
#   scripts/mlml.sh <server> nb "<notebook>" --mem <M> --time <T> [--gpus 1] [--cpus C] [--env "NB_X=v NB_Y=w"] [--probe-first]
#                                                     pushes the notebook and submits it as ONE Slurm batch job with ONE GPU on
#                                                     <server> (partition = the server's name, /work is local); the notebook's
#                                                     launcher puts its runs on that GPU. --probe-first runs NB_MODE=probe first (once
#                                                     per job, not again on a requeue). NB_GPU_LIMIT_GB (the 0.9 notebooks' per-GPU
#                                                     limit) defaults to just under 80% of what CUDA reports for the card and may not
#                                                     be set higher (3090: 0.8 x 23.56 = 18.85 GiB -> 18.8; A6000: 0.8 x 47.40 = 37.92
#                                                     GiB -> 37.9, measured by gpucheck). Log logs/nb_<version>.out; resumable (--requeue; TERM to the batch
#                                                     shell 600 s before the time limit, forwarded to the launcher and every run)
#                                                     --remote-sha <sha256> (nb and job): do not push; run the copy already on the
#                                                     server, only if its sha256 is exactly that (the local file may have moved on)
#   scripts/mlml.sh <server> job <name> "<notebook>" --mem <M> --time <T> --args '<notebook args>' [--gpus 1] [--cpus C] [--env "..."]
#                                                     one notebook command (a smoke run, one --train run) as a Slurm job; log logs/<name>.out
#   scripts/mlml.sh <server> gpucheck                 a 5-minute 1-GPU job (-t 00:10:00, -c 8, --mem 8G): CUDA_VISIBLE_DEVICES as Slurm
#                                                     set it, nvidia-smi inside the job, torch's device name and UUID, a 1 GiB allocation
#                                                     under set_per_process_memory_fraction (and the cap refusing more), the memory a
#                                                     process holds outside torch's allocator, fla's import and a tiny GDN kernel
#                                                     self-test; log /work/daehan/gpucheck_<jobid>.out
#   scripts/mlml.sh <server> status                   my jobs on every MLML cluster (sq-all), GPUs held/requested, the three servers'
#                                                     GPU use (sinfo-all), this node, /work, memory
#   scripts/mlml.sh <server> mem <jobid>              the job's own memory lines ([mem]: host RSS of its processes, cgroup peak, its
#                                                     GPU's memory and the largest GPU process, every 30 s and a final peak line).
#                                                     These servers keep no accounting database (no sacct): size --mem from these
#   scripts/mlml.sh <server> cancel <jobid>           cancels one of MY jobs (checked against squeue -u daehan on <server>)
#   scripts/mlml.sh <server> nbget "<notebook>"       the server's results/ and logs/ into backup/<server>/ (never into results/:
#                                                     every server writes results/res_server.jsonl under the same name)
#   scripts/mlml.sh <server> pull <remote> <local>    copies small files back (remote path under /work/daehan/Square_Attention)
#
# HARD RULES (blocked here; see CREDENTIAL/CANREAD/MLML.md and the server's /etc/slurm/templates/gpu-agent-guide.md):
#   - GPU only through Slurm batch jobs (nb, job, gpucheck), submitted on the server itself, never srun --pty / salloc. Inside a
#     job CUDA_VISIBLE_DEVICES is what Slurm set; this script never sets it in a job. run/cpu/prep/setup hide every GPU
#     (CUDA_VISIBLE_DEVICES='', which the notebooks' GPU guard reads as CPU) and refuse commands that name CUDA_VISIBLE_DEVICES,
#     SLURM_CONF, docker, srun, sbatch, salloc, nvidia-smi (the shell sees no GPU), the notebooks' --train (prep excepted:
#     --prep_only only), squeue/sq-all (status rate-limits them) or scancel (cancel checks the owner).
#   - at most 4 GPUs in all my jobs on every MLML cluster together (pending + running, toy-neo's included): counted with sq-all
#     (squeue on every cluster) before every submission (an unreadable or incomplete answer refuses) and again right after it
#     (over the limit or unreadable: the new job is cancelled).
#   - squeue at most once a minute: every squeue/sq-all of this script waits until 60 s after the previous one (stamp
#     ../.mlml_squeue_stamp), so a submission takes about a minute (count, submit, wait, count again).
#   - every job states --time (required; about 1.5 x the expected run time; never infinite), --mem (no default; at most 64G per
#     GPU), --cpus-per-task (8 per GPU by default, at most 12), --gres=gpu:1, --partition=<server>, --nodelist=<server>,
#     --requeue, --open-mode=append, --signal=B:TERM@600. Slurm here does not enforce --mem (cgroup.conf ConstrainRAMSpace=no)
#     and keeps no accounting, so every job logs its own memory ([mem] lines, mem <jobid>); size --mem from them with a margin.
#   - before every job, the servers' guide's checks (user decision 2026-11-29: the guide names no way to read Power pressure, so
#     its sinfo-all / sq-all checks replace MLML.md's Power pressure check): sinfo-all of hinton, bengio, lecun is shown, sq-all
#     counts my GPUs, a drained or down node refuses (tell the user, who reports it in #servers), and /work must have room
#     (under 95% used and at least 50 GiB free).
#   - one GPU per job (the lab notebooks refuse more). One GPU holds several runs only if (largest run's GPU memory x number of
#     runs) <= 80% of the memory CUDA reports for it: NB_GPU_LIMIT_GB is at most that 80%, and the notebooks' launcher checks
#     NB_PARALLEL x (NB_MEM_CAP_GB + its per-process overhead) against it.
#   - no sudo/apt/systemctl/scontrol (any form: 'scontrol show assoc_mgr' crashes the controller)/sacct/sacctmgr/sshare/sprio
#     (no accounting database)/mlml-cli/kill (stopping processes is main's decision; report instead)/pkill/killall; files only
#     under /work/daehan (never /data: the shared NFS is full). Only code goes to the servers (a notebook at a time, a few MB);
#     big files are made there.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CRED="$REPO/../CREDENTIAL/DONOTREAD"
SERVER=${1:-}; shift || true
case "$SERVER" in                              # LIMIT_DEFAULT: NB_GPU_LIMIT_GB, just under 0.8 x the memory CUDA reports for one card
  hinton) HOST=143.248.135.29; PW_FILE="$CRED/MLML_HINTON"; CARD_GIB=23.56; LIMIT_DEFAULT=18.8 ;;   # RTX 3090: 25,298,141,184 bytes (gpucheck 2625 on lecun)
  bengio) HOST=143.248.135.34; PW_FILE="$CRED/MLML_BENGIO"; CARD_GIB=47.40; LIMIT_DEFAULT=37.9 ;;   # gpucheck 3284: 50,899,386,368 bytes
  lecun)  HOST=${MLML_LECUN_HOST:-143.248.135.50}; PW_FILE="$CRED/MLML_LECUN"; CARD_GIB=23.56; LIMIT_DEFAULT=18.8   # gpucheck 2625
          [ -n "$HOST" ] || { echo "[mlml] lecun's IP is unknown; set MLML_LECUN_HOST after the user gives it" >&2; exit 64; } ;;
  *) echo "usage: $0 {hinton|bengio|lecun} {first|run|cpu|setup|sync|push|putres|prep|nb|job|gpucheck|status|mem|cancel|nbget|pull} ..." >&2; exit 64 ;;
esac
USER=daehan
WORK=/work/daehan
REMOTE_REPO=$WORK/Square_Attention
MAX_GPUS=4
PARTITION=$SERVER                              # the lab's skill: the partition of hinton, bengio and lecun is the server's name (the default one)
NODE=${MLML_NODE:-$SERVER}                     # the Slurm node name of <server> (sinfo -N: hinton, bengio, lecun)
MEM_MAX_PER_GPU=64                             # GiB of --mem per GPU at most (hinton 512 GB, bengio 1 TB for 8 GPUs)
CPUS_MAX_PER_GPU=12                            # --cpus-per-task per GPU at most (bengio and lecun have 112 threads for 8 GPUs)
JOB_THREADS=2                                  # OMP/MKL/Rayon threads of every process in a job (the runs are GPU-bound)
LOCK="$REPO/../.mlml_submit.lock"              # one submission at a time from this Mac (shared with toy-neo if it uses the same path)
SQ_STAMP="$REPO/../.mlml_squeue_stamp"         # time of the last squeue/sq-all of this script (at most once a minute)
SQ_GAP=60

# ---- environment of the runs (setup). Read on cs103 (the working environment, /data/daehan/Square_Attention/.venv) on
#   2026-11-29 16:2x KST with importlib.metadata: Python 3.12.14, torch 2.14.1+cu130 (CUDA 13.0), triton 3.8.0,
#   flash-linear-attention 0.6.0 + fla-core 0.6.0, numpy 2.5.5, tokenizers 0.23.3, huggingface-hub 2.5.0, pyarrow 26.0.1,
#   einops 0.8.2, nbconvert 7.17.2, ipython 9.19.1, transformers 5.24.1, datasets 5.2.0, jupyter-core 5.9.1, nbformat 5.11.1,
#   safetensors 0.8.0, fsspec 2026.9.0. setup writes the server's own freeze to logs/setup_freeze.txt for comparison.
#   TORCH_CUDA: the wheel index of torch for the server's driver. hinton, bengio and lecun run driver 595.71.05
#   (/sys/module/nvidia/version, read 2026-11-29), so cu130 (needs >= 580) is the build of cs103. The kernels were validated
#   on cs103's Blackwell cards only: on these Ampere cards (sm_86) nothing is trusted until gpucheck's kernel test and the
#   notebooks' start-up self-tests (fla_selftest and the others at the start of every run, and the probe) pass there.
PY_VERSION=3.12.14
TORCH_VERSION=2.14.1
TRITON_VERSION=3.8.0
FLA_VERSION=0.6.0
PINS="fla-core==0.6.0 numpy==2.5.5 tokenizers==0.23.3 huggingface-hub==2.5.0 pyarrow==26.0.1 einops==0.8.2 nbconvert==7.17.2 ipython==9.19.1 transformers==5.24.1 datasets==5.2.0 jupyter-core==5.9.1 nbformat==5.11.1 safetensors==0.8.0 fsspec==2026.9.0"
TORCH_CUDA=${MLML_TORCH_CUDA:-}

[ -f "$PW_FILE" ] || { echo "[mlml] credential file missing: $PW_FILE (the user adds it; never create or read it)" >&2; exit 66; }
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 22"
ssh_() { sshpass -f "$PW_FILE" ssh $SSH_OPTS "$USER@$HOST" "$@"; }
esc() { printf '%s' "$1" | sed 's/ /\\ /g'; }                                 # remote paths with spaces (as cs103.sh)
sq() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }            # one shell word in single quotes
die() { echo "[mlml] $*" >&2; exit 65; }
# shell commands (run, cpu, prep, setup): CPU only, every GPU hidden, caches under /work
ENV="if [ -d $REMOTE_REPO ]; then cd $REMOTE_REPO; elif [ -d $WORK ]; then cd $WORK; fi; [ -d $WORK ] && mkdir -p $WORK/tmp; export CUDA_VISIBLE_DEVICES= TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/tmp/pip_cache UV_CACHE_DIR=$WORK/tmp/uv_cache HF_HOME=$WORK/hf_home XDG_CACHE_HOME=$WORK/tmp/xdg_cache TRITON_CACHE_DIR=$WORK/tmp/triton_cache PATH=$REMOTE_REPO/.venv/bin:\$HOME/.local/bin:\$PATH"
THREADS='T=$(( $(nproc) / 4 )); [ "$T" -gt 16 ] && T=16; [ "$T" -lt 1 ] && T=1; export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T RAYON_NUM_THREADS=$T RAYON_RS_NUM_CPUS=$T'

guard_cmd() {
  case "$1" in
    *sudo*|*" su "*|*systemctl*|*reboot*|*shutdown*|*poweroff*|*"apt "*|*apt-get*|*dpkg*|*mount*|*mkfs*|*"kill -9 -1"*|*pkill*|*killall*|*"rm -rf /"[!w]*|*"rm -rf /"|*chown*|*usermod*|*passwd*)
      die "blocked by HARD RULE (MLML.md): run it by hand after the user approves" ;;
    *scontrol*|*sacct*|*sshare*|*sprio*|*mlml-cli*)
      die "blocked by the servers' guide: no scontrol ('scontrol show assoc_mgr' crashes the controller), no accounting tools (sacct, sacctmgr, sshare, sprio do not work), no mlml-cli" ;;
    *"kill "*|*scancel*)
      die "stopping processes or jobs is main's decision: report it; my own job is cancelled only with '$0 $SERVER cancel <jobid>'" ;;
    *squeue*|*sq-all*)
      die "the queue is read at most once a minute: use '$0 $SERVER status'" ;;
    *CUDA_VISIBLE_DEVICES*|*SLURM_CONF*|*docker*|*srun*|*sbatch*|*salloc*|*"--pty"*|*nvidia-smi*|*"--train "*|*"--train"|*"--train'"*|*'--train"'*)
      die "GPU work goes through Slurm batch jobs only (the SSH shell sees no GPU): use '$0 $SERVER nb <notebook>' (or job, gpucheck)" ;;
    *" /data"*|*"/data/"*)
      die "/data is the shared NFS (full); work under /work/daehan" ;;
  esac
}

check_nb() {   # check_nb <notebook>: a notebook of this repo under code/, with no character the remote shell would interpret
  case "$1" in code/*.ipynb) ;; *) die "notebook must be code/<period>/<name>.ipynb (relative to the repo): $1" ;; esac
  case "$1" in *..*|*\'*|*\"*|*\\*|*\$*|*\`*|*\(*|*\)*|*\&*|*\;*|*\|*|*\<*|*\>*|*\**|*\?*|*\[*|*\]*|*\{*|*\}*|*!*|*\#*|*~*)
    die "notebook path with a character the remote shell would interpret: $1" ;; esac
  [ -f "$REPO/$1" ] || die "no such notebook: $1"
}
version_of() { basename "$1" .ipynb | cut -d" " -f1; }                          # e.g. 0.6_L

sq_wait() {    # every squeue/sq-all of this script: at most once a minute (the servers' guide)
  while :; do
    now=$(date +%s); last=$(cat "$SQ_STAMP" 2>/dev/null || echo 0)
    case "$last" in ''|*[!0-9]*) last=0 ;; esac
    left=$((last + SQ_GAP - now))
    [ "$left" -gt 0 ] || break
    echo "[mlml] the queue was read $((now - last)) s ago; waiting $left s (at most once a minute)" >&2
    sleep "$left"
  done
  date +%s > "$SQ_STAMP"
}
my_jobs() {    # all my jobs on every MLML cluster, one 'id|name|gres|partition|state' line each (sq-all runs squeue on every
               # cluster); ERR when ssh fails or any cluster did not answer or gave an error (then the count is unknown)
  sq_wait
  out=$(ssh_ "{ sq-all -u $USER -h -o '%i|%j|%b|%P|%T' 2>&1 1>&3 | sed 's/^/SQERR /'; } 3>&1; echo SQUEUE_OK" 2>/dev/null) || { echo ERR; return 0; }
  case "$out" in *SQUEUE_OK*) ;; *) echo ERR; return 0 ;; esac
  if printf '%s\n' "$out" | grep -q '^SQERR'; then echo ERR; return 0; fi
  printf '%s\n' "$out" | grep -v '^SQUEUE_OK$' | grep . || true
}
count_gpus() { # stdin: my_jobs lines -> the GPUs they hold or request; ARRAY when a job array is pending (its tasks are not counted)
  awk -F'|' '{ n = 0; if (match($3, /gpu(:[A-Za-z0-9_.-]+)?[:=][0-9]+/)) { s = substr($3, RSTART, RLENGTH); sub(/.*[:=]/, "", s); n = s + 0 }
               if ($1 ~ /\[/) arr = 1; t += n } END { if (arr) print "ARRAY"; else print t + 0 }'
}
post_check() { # post_check <new job id>: recount a minute after the submission; over the limit (a race) or unreadable -> cancel the new job
  J=$(my_jobs)
  NOW=ERR; [ "$J" = ERR ] || NOW=$(printf '%s\n' "$J" | count_gpus)
  case "$NOW" in ''|*[!0-9]*) NOW=ERR ;; esac
  if [ "$NOW" = ERR ] || [ "$NOW" -gt $MAX_GPUS ]; then
    ssh_ "scancel $1" || true
    die "HARD RULE: after the submission my GPUs on the MLML clusters are $NOW (limit $MAX_GPUS, or unreadable); cancelled job $1"
  fi
  printf '%s\n' "$J" | awk -F'|' -v j="$1" '$1 == j { f = 1 } END { exit !f }' || echo "[mlml] note: job $1 is not in the queue a minute after the submission (ended already?): read its log" >&2
  echo "[mlml] my GPUs on the MLML clusters now: $NOW / $MAX_GPUS"
}
take_lock() {
  i=0
  while ! mkdir "$LOCK" 2>/dev/null; do
    i=$((i + 1)); [ "$i" -lt 60 ] || die "another submission holds $LOCK (remove that directory if no submission is running)"
    sleep 2
  done
  trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
  trap 'exit 130' INT TERM
}
pre_submit() { # pre_submit <job name> <gpus wanted> <need venv 0|1>: node up, .venv built, my GPUs on every cluster + these <= 4,
               # no job of mine with this name on any cluster
  st=$(ssh_ "echo NODE=\$(sinfo -h -N -n $NODE -o %t 2>/dev/null | head -1); echo WORKDF=\$(df -P /work | awk 'NR == 2 {print \$4, \$5}'); test -x $REMOTE_REPO/.venv/bin/python && test -x $REMOTE_REPO/.venv/bin/jupyter && echo VENV_OK; sinfo-all -N -O NodeList:12,StateLong:12,Gres:26,GresUsed:34 2>/dev/null | grep -E '^(NODELIST|hinton|bengio|lecun) '") || die "cannot reach $SERVER"
  node=$(printf '%s\n' "$st" | sed -n 's/^NODE=//p')
  case "$node" in
    '') die "Slurm does not know node '$NODE' (set MLML_NODE to the name sinfo -N shows for $SERVER)" ;;
    *drain*|*drng*|*down*|*fail*|*maint*|*unk*|*boot*|*'*'*) die "node $NODE is '$node': no new job; tell the user (they report it in #servers)" ;;
  esac
  printf '%s\n' "$st" | grep -v -e '^NODE=' -e '^VENV_OK$' -e '^WORKDF=' >&2 || true   # sinfo-all: the three servers' GPUs in use (the guide: look before you submit)
  wdf=$(printf '%s\n' "$st" | sed -n 's/^WORKDF=//p'); wkb=${wdf%% *}; wpc=${wdf##* }; wpc=${wpc%\%}
  case "$wkb$wpc" in ''|*[!0-9]*) die "the free space of /work on $SERVER could not be read ('$wdf'); nothing submitted" ;; esac
  [ "$wpc" -lt 95 ] && [ "$wkb" -ge $((50 * 1024 * 1024)) ] || die "/work on $SERVER is ${wpc}% used with $((wkb / 1024 / 1024)) GiB free (needs < 95% and >= 50 GiB): no new job; tell the user"
  [ "$3" = 0 ] || printf '%s\n' "$st" | grep -qx VENV_OK || die "no $REMOTE_REPO/.venv on $SERVER yet: '$0 $SERVER setup' first"
  J=$(my_jobs)
  [ "$J" != ERR ] || die "HARD RULE: the queues of the MLML clusters could not all be read (sq-all), so the GPUs in use are unknown; nothing submitted (if Slurm looks broken, tell the user)"
  HAVE=$(printf '%s\n' "$J" | count_gpus)
  [ "$HAVE" != ARRAY ] || die "HARD RULE: a job array of mine is pending, its GPUs cannot be counted from the queue; nothing submitted"
  [ $((HAVE + $2)) -le $MAX_GPUS ] || die "HARD RULE: my jobs already hold/request $HAVE GPU(s) on the MLML clusters; +$2 would exceed $MAX_GPUS"
  dup=$(printf '%s\n' "$J" | awk -F'|' -v n="$1" '$2 == n { printf "%s ", $1 }')
  [ -z "$dup" ] || die "a job named $1 is already queued or running (job $dup): the same runs on two servers or twice would be duplicated"
  echo "[mlml] my GPUs on the MLML clusters before the submission: $HAVE / $MAX_GPUS (+$2)"
}
check_mem() {  # check_mem <--mem> <gpus>
  case "$1" in [1-9]*G|[1-9]*M) ;; *) die "--mem is required, e.g. --mem 40G (from the job's own [mem] lines: '$0 $SERVER mem <jobid>')" ;; esac
  n=${1%[GM]}; case "$n" in *[!0-9]*) die "bad --mem $1" ;; esac
  case "$1" in *M) n=$(( (n + 1023) / 1024 )) ;; esac
  [ "$n" -ge 2 ] && [ "$n" -le $((MEM_MAX_PER_GPU * $2)) ] || die "--mem $1 must be 2G .. ${MEM_MAX_PER_GPU}G per GPU"
}
check_time() { # check_time <--time>: required (the servers reject a job without -t), [D-]HH:MM:SS, never infinite
  printf '%s\n' "$1" | grep -Eq '^([0-9]{1,2}-)?[0-9]{2}:[0-5][0-9]:[0-5][0-9]$' ||
    die "--time is required: about 1.5 x the expected run time, as HH:MM:SS or D-HH:MM:SS (never infinite): got '$1'"
}
check_env() { # check_env "<NB_X=v ...>": only NB_* and TRITON_* names, plain values, never /data, absolute paths under /work/daehan
  set -f
  for w in $1; do
    name=${w%%=*}; val=${w#*=}
    [ "$name" != "$w" ] || die "--env takes NAME=value words: $w"
    case "$name" in NB_LAB_*|NB_SLURM_*|NB_GPU_MARKER) die "--env $name is set by the notebook itself" ;; NB_[A-Z0-9]*|TRITON_[A-Z0-9]*) ;; *) die "--env passes only NB_* and TRITON_* names: $w" ;; esac
    case "$name" in *[!A-Z0-9_]*) die "bad --env name $name" ;; esac
    [ -z "$(printf '%s' "$val" | LC_ALL=C sed 's/[A-Za-z0-9_.,:/+-]//g')" ] || die "--env value with other characters than A-Za-z0-9_.,:/+-: $w"
    case "$val" in *"/data"*) die "--env value under /data: $w" ;; /*) case "$val" in "$WORK"/*) ;; *) die "--env path outside $WORK: $w" ;; esac ;; esac
    case "$name" in
      NB_GPU_LIMIT_GB) awk -v x="$val" -v m="$LIMIT_DEFAULT" 'BEGIN { exit !(x + 0 > 0 && x + 0 <= m) }' ||
        die "--env NB_GPU_LIMIT_GB=$val: at most $LIMIT_DEFAULT on $SERVER (80% of the $CARD_GIB GiB CUDA reports for one card)" ;;
      NB_GPU_BUDGET_GB) die "the 0.9 notebooks read NB_GPU_LIMIT_GB, not NB_GPU_BUDGET_GB" ;;
    esac
  done
  set +f
}
check_args() { # check_args "<notebook args>"
  [ -z "$(printf '%s' "$1" | LC_ALL=C sed 's/[A-Za-z0-9_.,:/=+ -]//g')" ] || die "notebook args with other characters than A-Za-z0-9_.,:/=+- and spaces: $1"
  case "$1" in *"/data"*) die "notebook args under /data: $1" ;; esac
}
env_lines() { # env_lines "<NB_X=v ...>": one export line per word (validated by check_env)
  set -f
  for w in $1; do printf 'export %s=%s\n' "${w%%=*}" "$(sq "${w#*=}")"; done
  set +f
}
push_nb() {    # push_nb <notebook>: only this notebook goes to the server (a few MB), and results/res_server.jsonl exists there
  d=$(dirname "$1")
  sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" --rsync-path="mkdir -p $(esc "$REMOTE_REPO/$d") && rsync" "$REPO/$1" "$USER@$HOST:$(esc "$REMOTE_REPO/$1")"
  ssh_ "cd $REMOTE_REPO && mkdir -p results logs && { [ -f results/res_server.jsonl ] || : > results/res_server.jsonl; }"
}

memlog_src() { # the [mem] sampler of every job (bash): these servers keep no accounting database (no sacct) and do not enforce
               # --mem (ConstrainRAMSpace=no), so each job writes its own memory every 30 s and a final peak line on TERM
  cat <<'EOF'
memlog() {
  local cg jcg D rss cgp g n gu gt pm
  PK_RSS=0; PK_CG=n/a; PK_GPU=0; PK_PROC=0; GT=?
  trap 'echo "[mem] job ${SLURM_JOB_ID:-?} final $(TZ=Asia/Seoul date "+%F %T KST"): peak host RSS ${PK_RSS} GiB (sum of its processes), cgroup peak ${PK_CG} GiB, peak GPU used ${PK_GPU} MiB of ${GT} MiB, largest GPU process ${PK_PROC} MiB"; exit 0' TERM
  cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
  jcg=$(printf '%s' "$cg" | sed -n 's#^\(.*/job_[0-9][0-9]*\).*$#\1#p'); [ -n "$jcg" ] || jcg=$cg
  D=/sys/fs/cgroup$jcg
  echo "[mem] job ${SLURM_JOB_ID:-?} sampler: cgroup $D (memory.peak $( [ -r "$D/memory.peak" ] && echo present || echo absent))"
  while :; do
    rss=$(find "$D" -name cgroup.procs -exec cat {} + 2>/dev/null | sort -u | while read -r p; do awk '/^VmRSS:/ {print $2}' "/proc/$p/status" 2>/dev/null; done | awk '{s += $1} END {printf "%.2f", s / 1048576}')
    cgp=$(cat "$D/memory.peak" 2>/dev/null || true); case "$cgp" in ''|*[!0-9]*) cgp=n/a ;; *) cgp=$(awk -v b="$cgp" 'BEGIN {printf "%.2f", b / 1073741824}'); PK_CG=$cgp ;; esac
    g=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || true)
    n=$(printf '%s\n' "$g" | grep -c . || true)
    if [ "$n" = 1 ]; then
      gu=$(printf '%s' "$g" | awk -F', *' '{print $1 + 0}'); gt=$(printf '%s' "$g" | awk -F', *' '{print $2 + 0}'); GT=$gt
      pm=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{ if ($1 + 0 > m) m = $1 + 0 } END {print m + 0}')
    else
      gu="n/a($n GPUs visible)"; gt=?; pm=n/a
    fi
    PK_RSS=$(awk -v a="$rss" -v b="$PK_RSS" 'BEGIN {print (a + 0 > b + 0) ? a : b}')
    case "$gu" in *[!0-9]*) ;; *) PK_GPU=$(awk -v a="$gu" -v b="$PK_GPU" 'BEGIN {print (a + 0 > b + 0) ? a : b}') ;; esac
    case "$pm" in *[!0-9]*) ;; *) PK_PROC=$(awk -v a="$pm" -v b="$PK_PROC" 'BEGIN {print (a + 0 > b + 0) ? a : b}') ;; esac
    echo "[mem] job ${SLURM_JOB_ID:-?} $(TZ=Asia/Seoul date '+%T'): host RSS ${rss} GiB (peak $PK_RSS), cgroup peak ${cgp} GiB, GPU used ${gu}/${gt} MiB (peak $PK_GPU), largest GPU process ${pm} MiB (peak $PK_PROC)"
    sleep 30 & wait $!
  done
}
EOF
}

gen_batch() { # gen_batch <job name> <log name> <notebook> <gpus> <cpus> <mem> <time> <probe first 0|1> <env words> <notebook args>
  cat <<EOF
#!/bin/bash
#SBATCH --job-name=$1
#SBATCH --partition=$PARTITION
#SBATCH --nodelist=$NODE
#SBATCH --gres=gpu:$4
#SBATCH --cpus-per-task=$5
#SBATCH --mem=$6
#SBATCH --time=$7
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@600
#SBATCH --chdir=$REMOTE_REPO
#SBATCH --output=$REMOTE_REPO/logs/$2.out
# written by scripts/mlml.sh $SERVER on $(TZ=Asia/Seoul date '+%F %T KST'); a requeue runs this same script again
EOF
  printf 'JOB_NAME=%s\nNB=%s\nPROBE_FIRST=%s\nNB_ARGS=%s\nJOB_THREADS=%s\n' "$(sq "$1")" "$(sq "$3")" "$8" "$(sq "${10}")" "$JOB_THREADS"
  cat <<'EOF'
set -u
WORK=/work/daehan
cd "$WORK/Square_Attention" || exit 1
export TMPDIR=$WORK/tmp HF_HOME=$WORK/hf_home TRITON_CACHE_DIR=$WORK/tmp/triton_cache XDG_CACHE_HOME=$WORK/tmp/xdg_cache \
  CUDA_CACHE_PATH=$WORK/tmp/nv_cache TORCHINDUCTOR_CACHE_DIR=$WORK/tmp/inductor_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  TRITON_DISABLE_LINE_INFO=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$JOB_THREADS MKL_NUM_THREADS=$JOB_THREADS \
  OPENBLAS_NUM_THREADS=$JOB_THREADS RAYON_NUM_THREADS=$JOB_THREADS RAYON_RS_NUM_CPUS=$JOB_THREADS PATH=$WORK/Square_Attention/.venv/bin:$PATH
# the caller's --env (NB_* and TRITON_* only, checked by scripts/mlml.sh)
EOF
  env_lines "$9"
  memlog_src
  cat <<'EOF'
mkdir -p "$TMPDIR/nbrun" results logs/slurm
[ -f results/res_server.jsonl ] || : > results/res_server.jsonl       # the notebooks find their ROOT by this file (cell 3)
say() { echo "[mlml $(TZ=Asia/Seoul date '+%F %T KST')] $*"; }
say "job ${SLURM_JOB_ID:-?} (restart ${SLURM_RESTART_COUNT:-0}) $JOB_NAME on $(hostname): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} as Slurm set it"
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { say "not a Slurm job with a GPU; stopping"; exit 1; }
[ -x .venv/bin/python ] || { say "no .venv: scripts/mlml.sh <server> setup"; exit 1; }
[ -f "$NB" ] || { say "notebook missing: $NB"; exit 1; }
memlog & MEMPID=$!                                                # the job's own memory record ([mem] lines; no sacct here)
endmem() { kill -TERM "$MEMPID" 2>/dev/null; wait "$MEMPID" 2>/dev/null; }
# the notebook as a plain script, exactly as scripts/nbrun.sh converts it, but under /work: nbrun.sh writes to /data/daehan/tmp
# whenever /data/daehan exists, and on the MLML servers it does (the shared NFS)
B=$(basename "$NB" .ipynb); B=${B%% *}
PY="$TMPDIR/nbrun/nb_${B}_$(sha1sum "$NB" | cut -c1-10).py"
if [ ! -f "$PY" ]; then
  jupyter nbconvert --to script --stdout "$NB" 2>/dev/null > "$PY.tmp.$$" && mv "$PY.tmp.$$" "$PY" || { say "nbconvert failed"; endmem; exit 1; }
fi
set -m                                                            # each pass in its own process group: the launcher and all its runs
pass() {                                                          # pass [VAR=value ...]: one run of the notebook; TERM goes to the whole group
  env ${1+"$@"} python "$PY" $NB_ARGS &
  pid=$!
  trap 'say "signal: TERM to the notebook (process group $pid); runs save last.pt and stop"; kill -TERM -- "-$pid" 2>/dev/null' TERM INT HUP
  wait "$pid"; rc=$?
  while kill -0 "$pid" 2>/dev/null; do wait "$pid"; rc=$?; done
  while kill -0 -- "-$pid" 2>/dev/null; do sleep 2; done        # runs still saving after their launcher ended
  trap - TERM INT HUP
  return $rc
}
if [ "$PROBE_FIRST" = 1 ] && [ ! -f "logs/slurm/probed_${SLURM_JOB_ID}" ]; then
  say "measurement pass (NB_MODE=probe)"
  pass NB_MODE=probe || { say "measurement pass failed"; endmem; exit 1; }
  : > "logs/slurm/probed_${SLURM_JOB_ID}"                          # a requeue of this job does not measure again
fi
say "notebook pass"
pass; rc=$?
say "notebook exited with code $rc"
endmem
[ "$rc" -eq 0 ] && echo "NOTEBOOK DONE"
exit $rc
EOF
}

gen_gpucheck() {   # the gpucheck job: how Slurm names and isolates the job's GPU, the cap, the overhead and fla (5 minutes, 1 GPU)
  cat <<EOF
#!/bin/bash
#SBATCH --job-name=sa_gpucheck
#SBATCH --partition=$PARTITION
#SBATCH --nodelist=$NODE
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --open-mode=append
#SBATCH --chdir=$WORK
#SBATCH --output=$WORK/gpucheck_%j.out
EOF
  memlog_src
  cat <<'EOF'
export TMPDIR=/work/daehan/tmp TRITON_CACHE_DIR=/work/daehan/tmp/triton_cache XDG_CACHE_HOME=/work/daehan/tmp/xdg_cache \
  CUDA_CACHE_PATH=/work/daehan/tmp/nv_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
echo "== $(TZ=Asia/Seoul date '+%F %T KST') job $SLURM_JOB_ID on $(hostname)"
env | grep -E '^(CUDA_VISIBLE_DEVICES|CUDA_DEVICE_ORDER|SLURM_JOB_GPUS|SLURM_STEP_GPUS|GPU_DEVICE_ORDINAL|SLURM_GPUS_ON_NODE|SLURM_CPUS_PER_TASK|SLURM_MEM_PER_NODE|SLURM_JOB_NODELIST|SLURM_JOB_PARTITION)=' | sort
memlog & MEMPID=$!
echo "-- nvidia-smi inside the job (only the job's GPU when Slurm constrains devices)"; nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,driver_version --format=csv
echo "-- CPUs and memory limit of the job"; grep Cpus_allowed_list /proc/self/status
cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup); echo "cgroup $cg"
jcg=$(printf '%s' "$cg" | sed -n 's#^\(.*/job_[0-9][0-9]*\).*$#\1#p')
for f in memory.max memory.peak cgroup.controllers; do echo "job $f: $(cat "/sys/fs/cgroup$jcg/$f" 2>/dev/null || echo absent)"; done
P=/work/daehan/Square_Attention/.venv/bin/python
if [ -x "$P" ]; then
  echo "-- torch, the cap, the overhead outside the allocator, fla"
  "$P" - <<'PY'
import os, subprocess, time
import torch
import torch.nn.functional as F

def smi_proc_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout
    for ln in out.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) == 2 and f[0] == str(os.getpid()):
            return float(f[1])
    return float("nan")

print("torch", torch.__version__, "CUDA", torch.version.cuda, "available", torch.cuda.is_available(), "devices", torch.cuda.device_count(), flush=True)
assert torch.cuda.device_count() == 1, "the job should see exactly one GPU"
p = torch.cuda.get_device_properties(0)
smi_uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout.split()
print(f"device 0: {p.name}, torch uuid GPU-{p.uuid}, nvidia-smi uuid {smi_uuid}, compute {p.major}.{p.minor}, total {p.total_memory / 2**30:.3f} GiB "
      f"({p.total_memory} bytes); 80% = {0.8 * p.total_memory / 2**30:.3f} GiB", flush=True)
print("uuid match:", smi_uuid == [f"GPU-{p.uuid}"], flush=True)
free, total = torch.cuda.mem_get_info()
cap = 2 * 2**30
torch.cuda.set_per_process_memory_fraction(cap / total)
x = torch.empty(2**30, dtype=torch.uint8, device="cuda")          # 1 GiB under a 2 GiB cap: must succeed
x.fill_(1); torch.cuda.synchronize()
try:
    y = torch.empty(cap + 2**28, dtype=torch.uint8, device="cuda")
    held = False
    del y
except torch.cuda.OutOfMemoryError:
    held = True
print(f"1 GiB allocation under a 2 GiB cap: ok; a request past the cap refused: {held}", flush=True)
assert held, "set_per_process_memory_fraction did not hold"
time.sleep(2)
res = torch.cuda.memory_reserved() / 2**20
used = smi_proc_mib()
print(f"after the 1 GiB tensor: torch reserved {res:.0f} MiB, nvidia-smi for this process {used:.0f} MiB -> outside the allocator {used - res:.0f} MiB", flush=True)
del x; torch.cuda.empty_cache()
torch.cuda.set_per_process_memory_fraction(1.0)

import fla, triton
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
print("fla", getattr(fla, "__version__", "?"), "triton", triton.__version__, flush=True)

def naive_gdn(q, k, v, a, b, A_log, dt_bias, scale):            # as in the 0.9 notebooks (cell 6)
    dt = v.dtype
    q, k, v, a, b = (t.float() for t in (q, k, v, a, b))
    q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
    g = -A_log.float().exp() * F.softplus(a + dt_bias.float())
    beta = torch.sigmoid(b)
    B, T, H, K = k.shape
    h = q.new_zeros(B, H, K, v.shape[-1])
    out = []
    for t in range(T):
        h = h * g[:, t].exp()[..., None, None]
        u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], h))
        h = h + k[:, t, :, :, None] * u[:, :, None, :]
        out.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], h))
    return torch.stack(out, dim=1).to(dt)

def gdn_op(q, k, v, a, b, A_log, dt_bias, scale):               # the notebooks' fla call
    o, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=a, beta=b, scale=scale, initial_state=None, output_final_state=False,
                                  use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, state_v_first=True,
                                  use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
    return o

torch.manual_seed(0)
B, T, H, D = 2, 150, 2, 128
q, k, v = (torch.randn(B, T, H, D, device="cuda") for _ in range(3))
a, b = torch.randn(B, T, H, device="cuda"), torch.randn(B, T, H, device="cuda")
A_log, dt_bias = torch.log(torch.rand(H, device="cuda") * 15 + 1), torch.randn(H, device="cuda") * 0.1 - 3
for scale in (1.0, D ** -0.5):
    t0 = time.time()
    o_k = gdn_op(q, k, v, a, b, A_log, dt_bias, scale).float()
    torch.cuda.synchronize()
    o_n = naive_gdn(q, k, v, a, b, A_log, dt_bias, scale).float()
    err = (o_k - o_n).abs().max().item() / (o_n.abs().max().item() + 1e-9)
    print(f"GDN chunk kernel vs naive recurrence, scale {scale:.4f}: rel. max err {err:.3g} (first call incl. compile {time.time() - t0:.1f} s)", flush=True)
    assert err < 2e-2, "chunk kernel != naive recurrence"
qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))
with torch.autocast("cuda", dtype=torch.bfloat16):
    o = gdn_op(qq, kk, vv, a, b, A_log, dt_bias, D ** -0.5)
o.float().pow(2).mean().backward()
fin = all(t.grad is not None and torch.isfinite(t.grad).all().item() for t in (qq, kk, vv))
print("bf16 forward + backward: finite gradients", fin, flush=True)
assert fin
torch.cuda.synchronize(); time.sleep(2)
res = torch.cuda.memory_reserved() / 2**20
used = smi_proc_mib()
print(f"after the kernels: torch reserved {res:.0f} MiB, max allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
      f"nvidia-smi for this process {used:.0f} MiB -> outside the allocator {used - res:.0f} MiB", flush=True)
print("GPUCHECK OK", flush=True)
PY
  echo "python exit $?"
else
  echo "no .venv yet: torch part skipped"
fi
kill -TERM "$MEMPID" 2>/dev/null; wait "$MEMPID" 2>/dev/null
echo "== done $(TZ=Asia/Seoul date '+%F %T KST')"
EOF
}

submit() {     # submit <job name> <log name> <notebook> <gpus> <cpus> <mem> <time> <probe first> <env words> <notebook args> [remote sha]
  take_lock
  pre_submit "$1" "$4" 1
  if [ -n "${11:-}" ]; then                                        # --remote-sha: run the copy already on the server, only if it is exactly that file
    rs=$(ssh_ "sha256sum $(esc "$REMOTE_REPO/$3") 2>/dev/null | cut -c1-64; cd $REMOTE_REPO && mkdir -p results logs && { [ -f results/res_server.jsonl ] || : > results/res_server.jsonl; }") || die "cannot read the server's copy of $3"
    [ "$rs" = "${11}" ] || die "the server's copy of $3 is sha256 '$rs', not --remote-sha ${11}: nothing submitted"
    echo "[mlml] the server's copy of $3 is sha256 ${11} (not pushed)"
  else
    push_nb "$3"                                                   # this notebook only, and it always wins
  fi
  JID=$(gen_batch "$@" | ssh_ "mkdir -p $REMOTE_REPO/logs/slurm && cat > $REMOTE_REPO/logs/slurm/$1.sbatch && cd $REMOTE_REPO && sbatch --parsable logs/slurm/$1.sbatch") || die "sbatch refused the job"
  JID=${JID%%;*}
  case "$JID" in ''|*[!0-9]*) die "sbatch gave no job id: $JID" ;; esac
  echo "submitted job $JID ($1) on $SERVER: $4 GPU(s), $5 CPUs, --mem $6, --time $7; log $REMOTE_REPO/logs/$2.out; script logs/slurm/$1.sbatch"
  post_check "$JID"
}

CMD=${1:-}; shift || true
case "$CMD" in
  first)
    S="$0 $SERVER"
    cat <<EOF
First contact with $SERVER ($HOST): read-only commands, to be run one by one after the user has given the password (nothing ran now).
Read every output before going on; where the server's guide differs from CREDENTIAL/CANREAD/MLML.md, the guide wins and MLML.md is fixed.
No scontrol in any form, no sacct/sacctmgr/sshare/sprio (the guide), no nvidia-smi in the shell (it sees no GPU).

 1. the server's rules and the forbidden commands
    $S run 'cat /etc/slurm/templates/gpu-agent-guide.md'
 2. the lab's Slurm skill (servers, partitions, rules, workflow, sharing one GPU) and the job templates (read with a glob: the
    word of the submit command is refused by run)
    $S run 'cat /etc/slurm/skills/mlml-slurm/SKILL.md /etc/slurm/skills/mlml-slurm/references/*; cat /etc/slurm/templates/job-template*'
 3. partitions, this node's name, state, GPUs, CPUs and memory (the node name must be '$NODE', else set MLML_NODE; the
    partition must be '$PARTITION')
    $S run "sinfo -o '%P %a %l %D %t %N'; sinfo -N -o '%N %P %t %G %C %m %e'"
 4. my jobs on every MLML cluster (toy-neo's count against the same 4 GPUs) and the three servers' GPU use
    $S status
 5. disk: /work (local SSD, everything goes there) and home
    $S run 'df -h /work /home/$USER; ls -ld $WORK; du -sh $WORK 2>/dev/null'
 6. Power pressure: the servers' guide names no way to read it; user decision 2026-11-29: the guide's sinfo-all/sq-all checks
    (made by nb, job and gpucheck before every submission) replace it.
 7. the NVIDIA driver, which decides the torch wheel (kernel module metadata; the GPUs themselves only inside a job: gpucheck)
    $S run 'cat /sys/module/nvidia/version'
    driver >= 580: MLML_TORCH_CUDA=cu130 (the build the kernels were validated with, as on cs103: 580.126.16)
 8. Slurm settings that decide the notebook edit and the job sizes, read from the files (no scontrol): device and memory
    enforcement, GPUs, the GPU access prolog/epilog
    $S run "cat /etc/slurm/cgroup.conf /etc/slurm/gres.conf; grep -E '^(NodeName|PartitionName|JobSubmitPlugins|Prolog|Epilog|ProctrackType|TaskPlugin|SelectType)' /etc/slurm/slurm.conf"
 9. machine, tools and network (setup downloads Python, torch and fla; the data build downloads FineWeb-Edu from Hugging Face)
    $S run 'nproc; free -g; uname -r; head -2 /etc/os-release; python3 --version; command -v uv git; curl -sI https://pypi.org/simple/ | head -1; curl -sI https://download.pytorch.org/whl/ | head -1; curl -sI https://huggingface.co | head -1'
10. what my other project already keeps on this server
    $S run 'ls -la $WORK'

Then (each needs its own decision; none is read-only):
  - MLML_TORCH_CUDA=cu130 $S setup                            (log: $S run 'tail -30 logs/setup.out')
  - $S gpucheck                                              (how Slurm names the GPU, the overhead, fla on Ampere)
  - edit the notebooks (the lab edit), verify them independently, then submit with --probe-first
EOF
    ;;
  run)
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER run '<command>'" >&2; exit 64; }
    guard_cmd "$1"
    ssh_ "$ENV; $1"
    ;;
  cpu)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER cpu <name> '<command>'" >&2; exit 64; }
    case "$1" in *[!A-Za-z0-9_.-]*|'') echo "bad name: $1" >&2; exit 64 ;; esac
    guard_cmd "$2"
    Q=$(printf '%s' "$2" | sed "s/'/'\\\\''/g")
    ssh_ "$ENV; $THREADS; mkdir -p $REMOTE_REPO/logs; cd $REMOTE_REPO && setsid nohup nice -n 10 bash -c '$Q' > logs/$1.out 2>&1 < /dev/null & echo started $1 on $SERVER, pid \$!, \$T threads"
    ;;
  setup)
    [ "$#" -eq 0 ] || { echo "usage: $0 $SERVER setup" >&2; exit 64; }
    case "$PINS" in *'?'*) die "setup: the versions of '$PINS' are not known yet; read them on cs103 (see the version block at the top) and write them into PINS" ;; esac
    case "$TORCH_CUDA" in cu[0-9]*) ;; *) die "setup: pass MLML_TORCH_CUDA=<cu130|cu12x>, chosen from $SERVER's driver (first, step 7): cu130 needs driver >= 580; another build needs the notebooks' start-up self-tests to pass before anything is trusted" ;; esac
    {
      printf 'PY_VERSION=%s\nTORCH_VERSION=%s\nTRITON_VERSION=%s\nFLA_VERSION=%s\nTORCH_CUDA=%s\nPINS=%s\n' \
        "$(sq "$PY_VERSION")" "$(sq "$TORCH_VERSION")" "$(sq "$TRITON_VERSION")" "$(sq "$FLA_VERSION")" "$(sq "$TORCH_CUDA")" "$(sq "$PINS")"
      cat <<'EOF'
set -eu
WORK=/work/daehan; R=$WORK/Square_Attention
cd "$R"
export CUDA_VISIBLE_DEVICES= TMPDIR=$WORK/tmp UV_CACHE_DIR=$WORK/tmp/uv_cache UV_PYTHON_INSTALL_DIR=$WORK/tools/python \
  PIP_CACHE_DIR=$WORK/tmp/pip_cache XDG_CACHE_HOME=$WORK/tmp/xdg_cache UV_CONCURRENT_INSTALLS=4 UV_CONCURRENT_BUILDS=2 \
  UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2   # hinton's downloads from download.pytorch.org reset or stall at uv's 30 s default
mkdir -p "$TMPDIR" "$WORK/tools"
echo "setup on $(hostname) $(TZ=Asia/Seoul date '+%F %T KST'): Python $PY_VERSION, torch $TORCH_VERSION ($TORCH_CUDA), triton $TRITON_VERSION, fla $FLA_VERSION, $PINS"
UV=$(command -v uv || true)
if [ -z "$UV" ]; then                                             # no uv on the server: the official installer, into /work only
  [ -x "$WORK/tools/uv/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/tools/uv" UV_NO_MODIFY_PATH=1 sh
  UV=$WORK/tools/uv/uv
fi
"$UV" --version
"$UV" python install "$PY_VERSION"
[ -x .venv/bin/python ] || "$UV" venv --python "$PY_VERSION" .venv
n=0; until "$UV" pip install --python .venv/bin/python --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" "torch==$TORCH_VERSION"; do
  n=$((n + 1)); [ "$n" -lt 6 ] || { echo "SETUP FAILED: torch install, $n tries"; exit 1; }; echo "retry $n of the torch install (finished downloads stay in the uv cache)"; sleep 20
done
n=0; until "$UV" pip install --python .venv/bin/python "triton==$TRITON_VERSION" "flash-linear-attention==$FLA_VERSION" $PINS; do
  n=$((n + 1)); [ "$n" -lt 6 ] || { echo "SETUP FAILED: package install, $n tries"; exit 1; }; echo "retry $n of the package install"; sleep 20
done
TORCH_VERSION=$TORCH_VERSION TRITON_VERSION=$TRITON_VERSION FLA_VERSION=$FLA_VERSION .venv/bin/python - <<'PY'
import os, torch, triton, numpy, tokenizers, huggingface_hub, pyarrow, einops, transformers, datasets   # no CUDA here (no GPU in the shell)
import importlib.metadata as m
got = dict(torch=torch.__version__.split("+")[0], triton=triton.__version__, fla=m.version("flash-linear-attention"))
want = dict(torch=os.environ["TORCH_VERSION"], triton=os.environ["TRITON_VERSION"], fla=os.environ["FLA_VERSION"])
print("installed:", torch.__version__, "CUDA", torch.version.cuda, got, "numpy", numpy.__version__, flush=True)
assert got == want, f"versions differ from the runs' environment: {got} != {want}"
PY
.venv/bin/jupyter nbconvert --version
"$UV" pip freeze --python .venv/bin/python > logs/setup_freeze.txt
echo "SETUP DONE $(TZ=Asia/Seoul date '+%F %T KST')"
EOF
    } | ssh_ "mkdir -p $REMOTE_REPO/logs/slurm && cat > $REMOTE_REPO/logs/slurm/setup.sh && cd $REMOTE_REPO && (setsid nohup nice -n 10 bash logs/slurm/setup.sh > logs/setup.out 2>&1 < /dev/null &) && echo started setup on $SERVER: log $REMOTE_REPO/logs/setup.out"
    ;;
  putres)      # putres <local file> <path under results/>: one small file (<= 2 MB) into the server's results/; never overwrites a non-empty file
    [ "$#" -eq 2 ] && [ -f "$1" ] || { echo "usage: $0 $SERVER putres <local file> <path under results/>" >&2; exit 64; }
    case "$2" in *..*|/*|*[!A-Za-z0-9_./-]*) die "bad results path: $2" ;; esac
    sz=$(wc -c < "$1" | tr -d " "); [ "$sz" -le 2097152 ] || die "$1 is $sz bytes; putres takes small files only (<= 2 MB)"
    ssh_ "f=$REMOTE_REPO/results/$2; [ ! -s \"\$f\" ] || { echo \"exists and not empty: \$f\" >&2; exit 1; }; mkdir -p \"\$(dirname \"\$f\")\"" || die "not copied: $2"
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$1" "$USER@$HOST:$REMOTE_REPO/results/$2"
    ssh_ "ls -la $REMOTE_REPO/results/$2"
    ;;
  push)        # push "<notebook>": only this notebook goes to the server (no job, no command); prints the server copy's sha256
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER push \"<notebook>\"" >&2; exit 64; }
    check_nb "$1"; push_nb "$1"
    ssh_ "sha256sum $(esc "$REMOTE_REPO/$1")"
    ;;
  sync)
    [ "$#" -eq 0 ] || { echo "usage: $0 $SERVER sync" >&2; exit 64; }
    sshpass -f "$PW_FILE" rsync -az --update -e "ssh $SSH_OPTS" --exclude '__pycache__' \
      --rsync-path="mkdir -p $REMOTE_REPO && rsync" "$REPO/scripts" "$REPO/CLAUDE.md" "$REPO/README.md" "$USER@$HOST:$REMOTE_REPO/"
    ssh_ "cd $REMOTE_REPO && mkdir -p results logs && { [ -f results/res_server.jsonl ] || : > results/res_server.jsonl; }"
    ;;
  prep)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER prep \"<notebook>\" '--train --prep_only 1 ...'" >&2; exit 64; }
    check_nb "$1"; check_args "$2"
    case " $2 " in *" --prep_only 1 "*) ;; *) die "prep runs CPU-only notebook commands with --prep_only 1; GPU work goes through nb/job" ;; esac
    V=$(version_of "$1")
    push_nb "$1"
    {
      printf 'NB=%s\nNB_ARGS=%s\n' "$(sq "$1")" "$(sq "$2")"
      cat <<'EOF'
set -eu
B=$(basename "$NB" .ipynb); B=${B%% *}
mkdir -p "$TMPDIR/nbrun"
PY="$TMPDIR/nbrun/nb_${B}_$(sha1sum "$NB" | cut -c1-10).py"
[ -f "$PY" ] || { jupyter nbconvert --to script --stdout "$NB" 2>/dev/null > "$PY.tmp.$$" && mv "$PY.tmp.$$" "$PY"; }
# The data root on the MLML servers is /work/daehan/lm_data. The notebooks' cs103 line picks /data/daehan/lm_data whenever
# /data/daehan exists, and here it does (the shared NFS, never used). Exactly that one line is swapped in a copy of the
# converted script (outside the repo); a notebook that carries the MLML edit itself runs as it is; any other form refuses.
W="${PY%.py}_work.py"
python - "$PY" "$W" <<'PYX'
import sys
src = open(sys.argv[1]).read()
old = 'DATA_ROOT = Path("/data/daehan/lm_data") if Path("/data/daehan").exists() else Path(os.environ.get("TMPDIR", "/tmp")) / "lm_data"'
new = 'DATA_ROOT = Path("/work/daehan/lm_data")   # scripts/mlml.sh prep on an MLML server: never /data'
n = src.count(old)
if n == 1:
    src = src.replace(old, new)
    print("prep: DATA_ROOT -> /work/daehan/lm_data (the one cs103 line swapped in the converted copy)", flush=True)
elif n == 0 and "/work/daehan/lm_data" in src:
    print("prep: the notebook carries the MLML data root itself; run as converted", flush=True)
else:
    sys.exit(f"prep: the DATA_ROOT line of the notebook is not the known one ({n} copies); not running")
open(sys.argv[2], "w").write(src)
PYX
echo "prep on $(hostname) $(TZ=Asia/Seoul date '+%F %T KST'), CPU only (CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'), $OMP_NUM_THREADS threads, nice $(nice): $NB $NB_ARGS"
rc=0; TRITON_DISABLE_LINE_INFO=1 python "$W" $NB_ARGS || rc=$?
echo "EXIT $rc $(TZ=Asia/Seoul date '+%F %T KST')"
EOF
    } | ssh_ "$ENV; $THREADS; mkdir -p logs/slurm && cat > logs/slurm/prep_$V.sh && (setsid nohup nice -n 10 bash logs/slurm/prep_$V.sh > logs/prep_$V.out 2>&1 < /dev/null &) && echo started prep_$V on $SERVER, \$T threads: log $REMOTE_REPO/logs/prep_$V.out"
    ;;
  nb|job)
    if [ "$CMD" = job ]; then
      [ "$#" -ge 2 ] || { echo "usage: $0 $SERVER job <name> \"<notebook>\" --mem <M> --time <T> --args '<notebook args>' [--gpus 1] [--cpus C] [--env \"...\"]" >&2; exit 64; }
      case "$1" in *[!A-Za-z0-9_.-]*|'') echo "bad name: $1" >&2; exit 64 ;; esac
      JNAME=$1; shift
    fi
    [ "$#" -ge 1 ] || { echo "usage: $0 $SERVER nb \"<notebook>\" --mem <M> --time <T> [--gpus 1] [--cpus C] [--env \"NB_X=v ...\"] [--probe-first]" >&2; exit 64; }
    NB=$1; shift
    check_nb "$NB"
    G=1; MEM=; TIME=; CPUS=; ENVW=; PF=0; ARGS=; RSHA=
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --gpus) G=${2:-}; shift 2 ;;
        --mem) MEM=${2:-}; shift 2 ;;
        --time) TIME=${2:-}; shift 2 ;;
        --cpus) CPUS=${2:-}; shift 2 ;;
        --env) ENVW=${2:-}; shift 2 ;;
        --power) die "--power is not used: the servers' guide names no Power pressure reading, and its sinfo-all/sq-all checks replace it (user decision 2026-11-29)" ;;
        --args) [ "$CMD" = job ] || die "--args is for job"; ARGS=${2:-}; shift 2 ;;
        --probe-first) [ "$CMD" = nb ] || die "--probe-first is for nb"; PF=1; shift ;;
        --remote-sha) RSHA=${2:-}; shift 2
          printf '%s\n' "$RSHA" | grep -Eq '^[0-9a-f]{64}$' || die "--remote-sha takes the full 64-digit sha256 of the server's copy" ;;
        *) die "unknown option $1" ;;
      esac
    done
    case "$G" in 1) ;; *) die "one GPU per job on the lab servers (--gpus 1; the lab notebooks refuse more)" ;; esac
    check_mem "$MEM" "$G"
    check_time "$TIME"
    CPUS=${CPUS:-$((8 * G))}
    case "$CPUS" in ''|*[!0-9]*) die "bad --cpus $CPUS" ;; esac
    [ "$CPUS" -ge 1 ] && [ "$CPUS" -le $((CPUS_MAX_PER_GPU * G)) ] || die "--cpus must be 1..$((CPUS_MAX_PER_GPU * G))"
    check_env "$ENVW"
    case " $ENVW" in *" NB_GPU_LIMIT_GB="*) ;; *) ENVW="NB_GPU_LIMIT_GB=$LIMIT_DEFAULT${ENVW:+ $ENVW}"; echo "[mlml] NB_GPU_LIMIT_GB=$LIMIT_DEFAULT added (under 80% of the $CARD_GIB GiB CUDA reports for this card)" ;; esac
    V=$(version_of "$NB")
    if [ "$CMD" = nb ]; then
      SUF=""                                                       # the job name carries the part of the grid it runs (a probe-only job: _probe)
      set -f
      for w in $ENVW; do
        case "$w" in NB_MODE=probe) SUF="${SUF}_probe" ;; NB_GROUP=*) SUF="${SUF}_g${w#*=}" ;; NB_SEEDS=*) SUF="${SUF}_s$(printf '%s' "${w#*=}" | tr ',' '-')" ;; NB_ROWS=*) SUF="${SUF}_r$(printf '%s' "${w#*=}" | tr ',' '-')" ;; esac
      done
      set +f
      JNAME="sa_${V}${SUF}"; LOGN="nb_${V}${SUF}"                  # one launcher log per job (several jobs of one notebook run at once)
    else
      check_args "$ARGS"
      [ -n "$ARGS" ] || die "job needs --args '<notebook args>' (e.g. --train --smoke 1 ...)"
      LOGN=$JNAME
    fi
    submit "$JNAME" "$LOGN" "$NB" "$G" "$CPUS" "$MEM" "$TIME" "$PF" "$ENVW" "$ARGS" "$RSHA"
    ;;
  gpucheck)
    [ "$#" -eq 0 ] || { echo "usage: $0 $SERVER gpucheck" >&2; exit 64; }
    take_lock
    pre_submit sa_gpucheck 1 0
    JID=$(gen_gpucheck | ssh_ "mkdir -p $WORK && cd $WORK && sbatch --parsable") || die "sbatch refused the check"
    JID=${JID%%;*}
    case "$JID" in ''|*[!0-9]*) die "sbatch gave no job id: $JID" ;; esac
    echo "submitted gpucheck job $JID on $SERVER (1 GPU, 8 CPUs, --mem 8G, -t 00:10:00); log $WORK/gpucheck_$JID.out"
    post_check "$JID"
    ;;
  status)
    J=$(my_jobs)
    echo "my jobs on every MLML cluster (id|name|gres|partition|state):"; [ "$J" = ERR ] && echo "  (unreadable: a cluster did not answer)" || printf '%s\n' "$J" | sed 's/^/  /'
    echo "my GPUs on the MLML clusters (both projects): $( [ "$J" = ERR ] && echo ERR || printf '%s\n' "$J" | count_gpus) / $MAX_GPUS"
    ssh_ "sinfo-all -N -O NodeList:12,StateLong:12,Gres:26,GresUsed:34 2>/dev/null | grep -E '^(NODELIST|hinton|bengio|lecun) '; sinfo -h -N -n $NODE -o '%N %t %G %C %m %e' 2>/dev/null; df -h $WORK 2>/dev/null | tail -1; free -g | head -2; [ -d /data/$USER ] && echo 'note: /data/$USER exists here (the shared NFS; never used: data under $WORK)' || true"
    ;;
  mem)
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER mem <jobid>" >&2; exit 64; }
    case "$1" in *[!0-9]*|'') echo "bad job id" >&2; exit 64 ;; esac
    ssh_ "grep -h -E '^\[mem\] job $1 ' $REMOTE_REPO/logs/*.out $WORK/gpucheck_$1.out 2>/dev/null | tail -6; true"
    ;;
  cancel)
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER cancel <jobid>" >&2; exit 64; }
    case "$1" in *[!0-9]*|'') echo "bad job id" >&2; exit 64 ;; esac
    sq_wait
    ssh_ "squeue -u $USER -h -o %i | grep -qx '$1' && scancel '$1' && echo cancelled $1 || { echo 'not my job on $SERVER: $1' >&2; exit 65; }"
    ;;
  nbget)
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER nbget \"<notebook>\"" >&2; exit 64; }
    check_nb "$1"
    mkdir -p "$REPO/backup/$SERVER/results" "$REPO/backup/$SERVER/run_logs"
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$REMOTE_REPO/results/" "$REPO/backup/$SERVER/results/"
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" --exclude 'slurm/' "$USER@$HOST:$REMOTE_REPO/logs/" "$REPO/backup/$SERVER/run_logs/"
    ssh_ "tail -3 $REMOTE_REPO/logs/nb_$(version_of "$1").out 2>/dev/null || true"
    ;;
  pull)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER pull <remote> <local>" >&2; exit 64; }
    case "$1" in "$REMOTE_REPO"/*) ;; *) die "remote path must be under $REMOTE_REPO" ;; esac
    case "$1" in *..*) die "bad remote path" ;; esac
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$(esc "$1")" "$2"
    ;;
  *) echo "usage: $0 $SERVER {first|run|cpu|setup|sync|push|putres|prep|nb|job|gpucheck|status|mem|cancel|nbget|pull} ..." >&2; exit 64 ;;
esac
