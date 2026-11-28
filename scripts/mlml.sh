#!/bin/sh
# MLML lab GPU servers (hinton, bengio, lecun) for Square_Attention, with the rules of CREDENTIAL/CANREAD/MLML.md enforced.
# The password is passed with sshpass -f only; never read or print the credential files.
# Adapted from toy-neo/scripts/mlml.sh: the same subcommands and hard-rule guards. Its GPU count covers every job of the user
# on the whole cluster (both projects), so toy-neo and Square_Attention stay together under 4 GPUs.
#
#   scripts/mlml.sh <server> first                    prints (does not run) the read-only commands for the first contact with <server>
#   scripts/mlml.sh <server> run '<command>'          shell command, CPU only (CUDA_VISIBLE_DEVICES=''), in /work/daehan/Square_Attention
#   scripts/mlml.sh <server> cpu <name> '<command>'   long CPU-only command, detached (nohup, nice -n 10, threads <= 1/4 of the cores,
#                                                     at most 16); log logs/<name>.out
#   scripts/mlml.sh <server> setup                    builds /work/daehan/Square_Attention/.venv in the shell (CPU only, detached, log
#                                                     logs/setup.out); refuses until the version block below is complete
#   scripts/mlml.sh <server> sync                     pushes code/, scripts/, CLAUDE.md, README.md (never results, logs, ckpt, data, .venv)
#   scripts/mlml.sh <server> prep "<notebook>" '<args>'
#                                                     a CPU-only notebook command (0.6_F's data: '--train --prep_only 1 ...'),
#                                                     detached like cpu; log logs/prep_<version>.out
#   scripts/mlml.sh <server> nb "<notebook>" --mem <M> --power <pct> [--gpus 1] [--time T] [--cpus C] [--env "NB_X=v NB_Y=w"] [--probe-first]
#                                                     pushes the code and the notebook and submits it as ONE Slurm batch job with ONE GPU,
#                                                     pinned to <server> (/work is local); the notebook's launcher puts its runs on that
#                                                     GPU. --probe-first runs NB_MODE=probe first (once per job, not again on a requeue).
#                                                     NB_GPU_BUDGET_GB defaults to just under 80% of what CUDA reports for the card
#                                                     (3090: 0.8 x 23.7 = 18.96 GiB -> 18.5; A6000: 0.8 x ~47.5 = ~38.0 GiB -> 37.5).
#                                                     Log logs/nb_<version>.out (the dashboard reads it); resumable (--requeue; TERM to
#                                                     the batch shell 120 s before the end, forwarded to the launcher and every run)
#   scripts/mlml.sh <server> job <name> "<notebook>" --mem <M> --power <pct> --args '<notebook args>' [--gpus 1] [--time T] [--cpus C] [--env "..."]
#                                                     one notebook command (a smoke run, one --train run) as a Slurm job; log logs/<name>.out
#   scripts/mlml.sh <server> gpucheck --power <pct>   a 5-minute 1-GPU job that shows how Slurm names the GPU (CUDA_VISIBLE_DEVICES,
#                                                     nvidia-smi inside the job, torch's UUIDs, cgroup limits); log /work/daehan/gpucheck_<jobid>.out
#   scripts/mlml.sh <server> status                   my jobs on the whole cluster, GPUs held/requested, the node, /work, memory
#   scripts/mlml.sh <server> mem <jobid>              MaxRSS of one of my jobs (sstat while it runs, sacct after): size --mem from it
#   scripts/mlml.sh <server> cancel <jobid>           cancels one of MY jobs (checked against squeue -u daehan)
#   scripts/mlml.sh <server> nbget "<notebook>"       the server's results/ and logs/ into backup/<server>/ (never into results/:
#                                                     every server writes results/res_server.jsonl under the same name)
#   scripts/mlml.sh <server> pull <remote> <local>    copies small files back (remote path under /work/daehan/Square_Attention)
#
# HARD RULES (blocked here; see CREDENTIAL/CANREAD/MLML.md and the server's /etc/slurm/templates/gpu-agent-guide.md):
#   - GPU only through Slurm batch jobs (nb, job, gpucheck). Inside a job CUDA_VISIBLE_DEVICES is what Slurm set; this script never
#     sets it. run/cpu/prep/setup hide every GPU (CUDA_VISIBLE_DEVICES='') and refuse commands that name CUDA_VISIBLE_DEVICES,
#     srun, sbatch, salloc, the notebooks' --train (prep excepted: --prep_only only), or nvidia-smi options that change state.
#   - at most 4 GPUs in all my jobs on the whole cluster (pending + running, toy-neo's included): counted with squeue before
#     every submission (an unreadable squeue refuses) and again right after it (over the limit: the new job is cancelled).
#   - every job states --mem (no default; at most 64G per GPU), --cpus-per-task (at most 12 per GPU), --requeue,
#     --open-mode=append, --signal=B:TERM@120, --nodelist=<server>. Size --mem from a measurement (mem <jobid>) and keep a margin.
#   - no new job when Power pressure is 100% or more: nb/job/gpucheck need --power <pct>, read just before with the command the
#     server's guide gives, and refuse 100 or more. A drained or down node refuses (tell the user, who reports it in #servers).
#   - one GPU per job (the lab notebooks refuse more). One GPU holds several runs only if (largest counted run x number of
#     runs) <= 80% of the memory CUDA reports for it: the notebooks with the lab edit enforce it (0.6_N and 0.6_I so far;
#     the others refuse to start on these hosts); NB_GPU_BUDGET_GB defaults to just under that 80%.
#   - inside a job CUDA_VISIBLE_DEVICES stays as Slurm set it, in this script and in the notebooks (they key nvidia-smi's
#     figures by the GPU's UUID internally and give their child processes the same CUDA_VISIBLE_DEVICES value).
#   - no sudo/apt/systemctl/scontrol (except 'scontrol show')/sacctmgr/kill of others/pkill/killall; files only under
#     /work/daehan (never /data: the shared NFS is full). Only code goes to the servers; big files are made there.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CRED="$REPO/../CREDENTIAL/DONOTREAD"
SERVER=${1:-}; shift || true
case "$SERVER" in
  hinton) HOST=143.248.135.29; PW_FILE="$CRED/MLML_HINTON"; CARD_GIB=23.7; BUDGET_DEFAULT=18.5 ;;
  bengio) HOST=143.248.135.34; PW_FILE="$CRED/MLML_BENGIO"; CARD_GIB=47.5; BUDGET_DEFAULT=37.5 ;;
  lecun)  HOST=${MLML_LECUN_HOST:-}; PW_FILE="$CRED/MLML_LECUN"; CARD_GIB=23.7; BUDGET_DEFAULT=18.5
          [ -n "$HOST" ] || { echo "[mlml] lecun's IP is unknown; set MLML_LECUN_HOST after the user gives it" >&2; exit 64; } ;;
  *) echo "usage: $0 {hinton|bengio|lecun} {first|run|cpu|setup|sync|prep|nb|job|gpucheck|status|mem|cancel|nbget|pull} ..." >&2; exit 64 ;;
esac
USER=daehan
WORK=/work/daehan
REMOTE_REPO=$WORK/Square_Attention
MAX_GPUS=4
PARTITION=gpu_jobs
NODE=${MLML_NODE:-$SERVER}                     # the Slurm node name of <server>; first contact checks it (sinfo -N)
MEM_MAX_PER_GPU=64                             # GiB of --mem per GPU at most (hinton 512 GB, bengio 1 TB for 8 GPUs)
CPUS_MAX_PER_GPU=12                            # --cpus-per-task per GPU at most (bengio has 112 threads for 8 GPUs)
JOB_THREADS=2                                  # OMP/MKL/Rayon threads of every process in a job (the runs are GPU-bound)
LOCK="$REPO/../.mlml_submit.lock"              # one submission at a time from this Mac (shared with toy-neo if it uses the same path)

# ---- environment of the runs (setup). What could be found locally on 2026-11-28:
#   the working cs103 environment (/data/daehan/Square_Attention/.venv, its pip freeze read on 2026-11-28 ~21:20 KST; cs103's
#   driver 580.126.16, RTX PRO 6000 Blackwell): Python 3.12.14, torch 2.14.1+cu130, triton 3.8.0, flash-linear-attention
#   0.6.0 + fla-core 0.6.0, numpy 2.5.5, tokenizers 0.23.3, huggingface-hub 2.5.0, pyarrow 26.0.1, einops 0.8.2, nbconvert
#   7.17.2, ipython 9.19.1, transformers 5.24.1, datasets 5.2.0 (penguin: Python 3.12.16, torch 2.14.1+cu130, triton 3.8.0,
#   fla 0.6.0). setup writes the server's own freeze to logs/setup_freeze.txt for comparison.
#   TORCH_CUDA: the wheel index of torch for the server's driver, unknown until the first contact ('first' prints the
#   command). cu130 (as on cs103) needs driver >= 580; with an older driver use the newest cu12x build of torch 2.14.1.
#   The kernels were validated with cu130 only: with another build nothing is trusted until the notebooks' start-up
#   self-tests (fla_selftest and the others at the start of every run, and the probe) pass on that server.
PY_VERSION=3.12.14
TORCH_VERSION=2.14.1
TRITON_VERSION=3.8.0
FLA_VERSION=0.6.0
PINS="fla-core==0.6.0 numpy==2.5.5 tokenizers==0.23.3 huggingface-hub==2.5.0 pyarrow==26.0.1 einops==0.8.2 nbconvert==7.17.2 ipython==9.19.1 transformers==5.24.1 datasets==5.2.0"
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
    *sudo*|*" su "*|*systemctl*|*reboot*|*shutdown*|*poweroff*|*"apt "*|*apt-get*|*dpkg*|*mount*|*mkfs*|*"kill -9 -1"*|*pkill*|*killall*|*"rm -rf /"[!w]*|*"rm -rf /"|*chown*|*usermod*|*passwd*|*sacctmgr*|*"nvidia-smi -"[!qL-]*|*"nvidia-smi --"[!qf]*|*"nvidia-smi mig"*)
      die "blocked by HARD RULE (MLML.md): run it by hand after the user approves" ;;
    *CUDA_VISIBLE_DEVICES*|*srun*|*sbatch*|*salloc*|*"--train "*|*"--train"|*"--train'"*|*'--train"'*)
      die "GPU work goes through Slurm only: use '$0 $SERVER nb <notebook>' (or job)" ;;
    *" /data"*|*"/data/"*)
      die "/data is the shared NFS (full); work under /work/daehan" ;;
  esac
  case "$1" in                                                   # nvidia-smi: read-only queries only (-L, -q, --query-*, --format)
    *nvidia-smi*)
      case "$1" in *" -pl"*|*" -pm "*|*" -lgc"*|*" -rgc"*|*" -lmc"*|*" -rmc"*|*" -ac "*|*" -rac"*|*" -mig"*|*" -r "*|*" -e "*|*" -c "*|*--power-limit*|*--persistence-mode*|*--gpu-reset*|*--compute-mode*|*--lock-*-clocks*|*--reset-*-clocks*|*--applications-clocks*|*--ecc-config*)
        die "blocked by HARD RULE (MLML.md): nvidia-smi options that change the GPU" ;; esac ;;
  esac
  if printf '%s' "$1" | sed 's/scontrol show //g' | grep -q scontrol; then die "scontrol: only 'scontrol show ...' (read-only)"; fi
}

check_nb() {   # check_nb <notebook>: a notebook of this repo under code/, with no character the remote shell would interpret
  case "$1" in code/*.ipynb) ;; *) die "notebook must be code/<period>/<name>.ipynb (relative to the repo): $1" ;; esac
  case "$1" in *..*|*\'*|*\"*|*\\*|*\$*|*\`*|*\(*|*\)*|*\&*|*\;*|*\|*|*\<*|*\>*|*\**|*\?*|*\[*|*\]*|*\{*|*\}*|*!*|*\#*|*~*)
    die "notebook path with a character the remote shell would interpret: $1" ;; esac
  [ -f "$REPO/$1" ] || die "no such notebook: $1"
}
version_of() { basename "$1" .ipynb | cut -d" " -f1; }                          # e.g. 0.6_L

my_gpus() {    # GPUs held or requested by ALL my jobs on the whole cluster (pending + running, both projects); ERR when squeue fails
  out=$(ssh_ "squeue -u $USER -h -o '%b' && echo SQUEUE_OK" 2>/dev/null) || { echo ERR; return 0; }
  case "$out" in *SQUEUE_OK*) ;; *) echo ERR; return 0 ;; esac
  printf '%s\n' "$out" | grep -v '^SQUEUE_OK$' | awk '{ n = 0; if (match($0, /gpu(:[A-Za-z0-9_.-]+)?[:=][0-9]+/)) { s = substr($0, RSTART, RLENGTH); sub(/.*[:=]/, "", s); n = s + 0 } t += n } END { print t + 0 }'
}
check_gpus() { # check_gpus <gpus wanted>
  HAVE=$(my_gpus)
  [ "$HAVE" != ERR ] || die "HARD RULE: squeue could not be read, so the GPUs in use are unknown; nothing submitted (if Slurm looks broken, tell the user)"
  [ $((HAVE + $1)) -le $MAX_GPUS ] || die "HARD RULE: my jobs already hold/request $HAVE GPU(s) on the cluster; +$1 would exceed $MAX_GPUS"
}
post_check() { # post_check <new job id>: recount right after the submission; over the limit (a race) -> cancel the new job
  NOW=$(my_gpus)
  if [ "$NOW" = ERR ] || [ "$NOW" -gt $MAX_GPUS ]; then
    ssh_ "scancel $1" || true
    die "HARD RULE: after the submission my GPUs on the cluster are $NOW (limit $MAX_GPUS, or unreadable); cancelled job $1"
  fi
}
power_ok() {   # power_ok <pct>
  case "$1" in ''|*[!0-9.]*) die "HARD RULE: give --power <pct>, the Power pressure read just before with the command of the server's guide" ;; esac
  awk -v p="$1" 'BEGIN { exit !(p < 100) }' || die "HARD RULE: Power pressure $1% >= 100%: no new job (MLML.md rule 6)"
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
pre_submit() { # pre_submit <job name>: node up, .venv built, no job of mine with this name anywhere on the cluster
  st=$(ssh_ "echo NODE=\$(sinfo -h -N -n $NODE -o %t 2>/dev/null | head -1); test -x $REMOTE_REPO/.venv/bin/python && test -x $REMOTE_REPO/.venv/bin/jupyter && echo VENV_OK; echo DUP=\$(squeue -u $USER -h -n $1 -o %i 2>/dev/null | tr '\n' ' ')") || die "cannot reach $SERVER"
  node=$(printf '%s\n' "$st" | sed -n 's/^NODE=//p')
  case "$node" in
    '') die "Slurm does not know node '$NODE' (set MLML_NODE to the name sinfo -N shows for $SERVER)" ;;
    *drain*|*drng*|*down*|*fail*|*maint*|*unk*|*boot*|*'*'*) die "node $NODE is '$node': no new job; tell the user (they report it in #servers)" ;;
  esac
  printf '%s\n' "$st" | grep -qx VENV_OK || die "no $REMOTE_REPO/.venv on $SERVER yet: '$0 $SERVER setup' first"
  dup=$(printf '%s\n' "$st" | sed -n 's/^DUP=//p' | tr -d ' ')
  [ -z "$dup" ] || die "a job named $1 is already queued or running (job $dup): the same runs on two servers or twice would be duplicated"
}
check_mem() {  # check_mem <--mem> <gpus>
  case "$1" in [1-9]*G|[1-9]*M) ;; *) die "--mem is required, e.g. --mem 40G (measure with '$0 $SERVER mem <jobid>')" ;; esac
  n=${1%[GM]}; case "$n" in *[!0-9]*) die "bad --mem $1" ;; esac
  case "$1" in *M) n=$(( (n + 1023) / 1024 )) ;; esac
  [ "$n" -ge 2 ] && [ "$n" -le $((MEM_MAX_PER_GPU * $2)) ] || die "--mem $1 must be 2G .. ${MEM_MAX_PER_GPU}G per GPU"
}
check_env() { # check_env "<NB_X=v ...>": only NB_* and TRITON_* names, plain values, never /data, absolute paths under /work/daehan
  set -f
  for w in $1; do
    name=${w%%=*}; val=${w#*=}
    [ "$name" != "$w" ] || die "--env takes NAME=value words: $w"
    case "$name" in NB_LAB_*|NB_SLURM_*|NB_GPU_MARKER) die "--env $name is set by the notebook itself" ;; NB_[A-Z0-9]*|TRITON_[A-Z0-9]*) ;; *) die "--env passes only NB_* and TRITON_* names: $name" ;; esac
    case "$name" in *[!A-Z0-9_]*) die "bad --env name $name" ;; esac
    [ -z "$(printf '%s' "$val" | LC_ALL=C sed 's/[A-Za-z0-9_.,:/+-]//g')" ] || die "--env value with other characters than A-Za-z0-9_.,:/+-: $w"
    case "$val" in *"/data"*) die "--env value under /data: $w" ;; /*) case "$val" in "$WORK"/*) ;; *) die "--env path outside $WORK: $w" ;; esac ;; esac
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
#SBATCH --signal=B:TERM@120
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
  cat <<'EOF'
mkdir -p "$TMPDIR/nbrun" results logs/slurm
[ -f results/res_server.jsonl ] || : > results/res_server.jsonl       # the notebooks find their ROOT by this file (cell 3)
say() { echo "[mlml $(TZ=Asia/Seoul date '+%F %T KST')] $*"; }
say "job ${SLURM_JOB_ID:-?} (restart ${SLURM_RESTART_COUNT:-0}) $JOB_NAME on $(hostname): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} as Slurm set it"
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { say "not a Slurm job with a GPU; stopping"; exit 1; }
[ -x .venv/bin/python ] || { say "no .venv: scripts/mlml.sh <server> setup"; exit 1; }
[ -f "$NB" ] || { say "notebook missing: $NB"; exit 1; }
# the notebook as a plain script, exactly as scripts/nbrun.sh converts it, but under /work: nbrun.sh writes to /data/daehan/tmp
# whenever /data/daehan exists, and on the MLML servers it does (the shared NFS)
B=$(basename "$NB" .ipynb); B=${B%% *}
PY="$TMPDIR/nbrun/nb_${B}_$(sha1sum "$NB" | cut -c1-10).py"
if [ ! -f "$PY" ]; then
  jupyter nbconvert --to script --stdout "$NB" 2>/dev/null > "$PY.tmp.$$" && mv "$PY.tmp.$$" "$PY" || { say "nbconvert failed"; exit 1; }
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
  pass NB_MODE=probe || { say "measurement pass failed"; exit 1; }
  : > "logs/slurm/probed_${SLURM_JOB_ID}"                          # a requeue of this job does not measure again
fi
say "notebook pass"
pass; rc=$?
say "notebook exited with code $rc"
[ "$rc" -eq 0 ] && echo "NOTEBOOK DONE"
exit $rc
EOF
}

gen_gpucheck() {   # the gpucheck job: how Slurm names and isolates the job's GPU, CPUs and memory (5 minutes, 1 GPU)
  cat <<EOF
#!/bin/bash
#SBATCH --job-name=sa_gpucheck
#SBATCH --partition=$PARTITION
#SBATCH --nodelist=$NODE
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --open-mode=append
#SBATCH --chdir=$WORK
#SBATCH --output=$WORK/gpucheck_%j.out
EOF
  cat <<'EOF'
echo "== $(TZ=Asia/Seoul date '+%F %T KST') job $SLURM_JOB_ID on $(hostname)"
env | grep -E '^(CUDA_VISIBLE_DEVICES|CUDA_DEVICE_ORDER|SLURM_JOB_GPUS|SLURM_STEP_GPUS|GPU_DEVICE_ORDINAL|SLURM_GPUS_ON_NODE|SLURM_CPUS_PER_TASK|SLURM_MEM_PER_NODE|SLURM_JOB_NODELIST)=' | sort
echo "-- nvidia-smi inside the job (only the job's GPU when Slurm constrains devices)"; nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv
echo "-- CPUs and memory limit of the job"; grep Cpus_allowed_list /proc/self/status
cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup); cat "/sys/fs/cgroup$cg/memory.max" 2>/dev/null || echo "memory.max not found (cgroup v1?): $(cat /proc/self/cgroup | tr '\n' ' ')"
P=/work/daehan/Square_Attention/.venv/bin/python
if [ -x "$P" ]; then echo "-- CUDA's view (torch: index, uuid, total memory)"; "$P" -c "import torch; [print(i, torch.cuda.get_device_properties(i).uuid, torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]"; fi
echo "== done"
EOF
}

submit() {     # submit <job name> <log name> <notebook> <gpus> <cpus> <mem> <time> <probe first> <env words> <notebook args>
  take_lock
  check_gpus "$4"
  pre_submit "$1"
  "$0" "$SERVER" sync
  sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$REPO/$3" "$USER@$HOST:$(esc "$REMOTE_REPO/$3")"     # this notebook always wins
  JID=$(gen_batch "$@" | ssh_ "mkdir -p $REMOTE_REPO/logs/slurm && cat > $REMOTE_REPO/logs/slurm/$1.sbatch && cd $REMOTE_REPO && sbatch --parsable logs/slurm/$1.sbatch") || die "sbatch refused the job"
  JID=${JID%%;*}
  case "$JID" in ''|*[!0-9]*) die "sbatch gave no job id: $JID" ;; esac
  post_check "$JID"
  echo "submitted job $JID ($1) on $SERVER: $4 GPU(s), $5 CPUs, --mem $6, --time $7; log $REMOTE_REPO/logs/$2.out; script logs/slurm/$1.sbatch"
}

CMD=${1:-}; shift || true
case "$CMD" in
  first)
    S="$0 $SERVER"
    cat <<EOF
First contact with $SERVER ($HOST): read-only commands, to be run one by one after the user has given the password (nothing ran now).
Read every output before going on; where the server's guide differs from CREDENTIAL/CANREAD/MLML.md, the guide wins and MLML.md is fixed.

 1. the server's rules and the forbidden commands
    $S run 'cat /etc/slurm/templates/gpu-agent-guide.md'
 2. the lab's Slurm instructions (free GPUs on all servers, submitting, sharing one GPU); if it waits for input, stop and read its help
    $S run 'command -v mlml-slurm-skill; mlml-slurm-skill < /dev/null 2>&1 | head -300'
 3. partitions, this node's name, state, GPUs, CPUs and memory (the node name must be '$NODE', else set MLML_NODE)
    $S run "sinfo -o '%P %a %l %D %t %N'; sinfo -N -o '%N %P %t %G %C %m %e'"
 4. my jobs on the whole cluster (toy-neo's count against the same 4 GPUs) and everyone's jobs on this node
    $S run "squeue -u $USER -o '%.10i %.9P %.24j %.8T %.10M %.6D %b %R'; squeue -w $NODE -o '%.10i %.9u %.8T %b %C %m'"
 5. disk: /work (local SSD, everything goes there) and home
    $S run 'df -h /work /home/$USER; ls -ld $WORK; du -sh $WORK 2>/dev/null'
 6. Power pressure: exactly the read-only check the guide gives; no job at 100% or more (pass the value as --power <pct>)
    $S run '<the command from the guide>'
 7. GPUs as the host sees them, and the NVIDIA driver, which decides the torch wheel (read-only queries)
    $S run 'nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv'
    $S run 'nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u'
    driver >= 580: MLML_TORCH_CUDA=cu130 (the build the kernels were validated with, as on cs103: 580.126.16);
    older: the newest cu12x index that has torch 2.14.1, and then nothing is trusted until the notebooks' start-up
    self-tests pass on this server
 8. Slurm settings that decide the notebook edit and the job sizes (read-only): GPU naming and isolation, memory enforcement,
    the grace time after TERM, preemption
    $S run "scontrol show config | grep -i -E 'KillWait|PreemptMode|PreemptType|ProctrackType|TaskPlugin|JobAcctGather|SelectTypeParameters|GresTypes|OverTimeLimit'; cat /etc/slurm/cgroup.conf /etc/slurm/gres.conf 2>/dev/null"
 9. machine, tools and network (setup downloads Python, torch and fla; 0.6_F downloads FineWeb-Edu from Hugging Face)
    $S run 'nproc; free -g; uname -r; head -2 /etc/os-release; python3 --version; command -v uv git; curl -sI https://pypi.org/simple/ | head -1; curl -sI https://download.pytorch.org/whl/ | head -1; curl -sI https://huggingface.co | head -1'
10. what my other project already keeps on this server, and my recent jobs
    $S run 'ls -la $WORK; sacct -u $USER -S now-7days -X -n -o JobID,JobName%24,State,Elapsed,MaxRSS,ReqMem,AllocTRES%50 | tail -20'

Then (each needs its own decision; none is read-only):
  - fill PINS and pass MLML_TORCH_CUDA, then: $S setup        (log: $S run 'tail -30 logs/setup.out')
  - $S gpucheck --power <pct>                                 (how Slurm names the GPU: decides the notebook edit)
  - edit the notebooks (prep notes), verify them independently, then submit with --probe-first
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
    "$0" "$SERVER" sync
    {
      printf 'PY_VERSION=%s\nTORCH_VERSION=%s\nTRITON_VERSION=%s\nFLA_VERSION=%s\nTORCH_CUDA=%s\nPINS=%s\n' \
        "$(sq "$PY_VERSION")" "$(sq "$TORCH_VERSION")" "$(sq "$TRITON_VERSION")" "$(sq "$FLA_VERSION")" "$(sq "$TORCH_CUDA")" "$(sq "$PINS")"
      cat <<'EOF'
set -eu
WORK=/work/daehan; R=$WORK/Square_Attention
cd "$R"
export CUDA_VISIBLE_DEVICES= TMPDIR=$WORK/tmp UV_CACHE_DIR=$WORK/tmp/uv_cache UV_PYTHON_INSTALL_DIR=$WORK/tools/python \
  PIP_CACHE_DIR=$WORK/tmp/pip_cache XDG_CACHE_HOME=$WORK/tmp/xdg_cache UV_CONCURRENT_INSTALLS=4 UV_CONCURRENT_BUILDS=2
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
"$UV" pip install --python .venv/bin/python --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" "torch==$TORCH_VERSION"
"$UV" pip install --python .venv/bin/python "triton==$TRITON_VERSION" "flash-linear-attention==$FLA_VERSION" $PINS
TORCH_VERSION=$TORCH_VERSION TRITON_VERSION=$TRITON_VERSION FLA_VERSION=$FLA_VERSION .venv/bin/python - <<'PY'
import os, torch, triton, fla, numpy, tokenizers, huggingface_hub, pyarrow, einops, transformers, datasets   # no CUDA here (no GPU in the shell)
got = dict(torch=torch.__version__.split("+")[0], triton=triton.__version__, fla=getattr(fla, "__version__", "?"))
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
  sync)
    [ "$#" -eq 0 ] || { echo "usage: $0 $SERVER sync" >&2; exit 64; }
    sshpass -f "$PW_FILE" rsync -az --update -e "ssh $SSH_OPTS" --exclude '__pycache__' --exclude '.ipynb_checkpoints' \
      --rsync-path="mkdir -p $REMOTE_REPO && rsync" "$REPO/code" "$REPO/scripts" "$REPO/CLAUDE.md" "$REPO/README.md" "$USER@$HOST:$REMOTE_REPO/"
    ssh_ "cd $REMOTE_REPO && mkdir -p results logs && { [ -f results/res_server.jsonl ] || : > results/res_server.jsonl; }"
    ;;
  prep)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER prep \"<notebook>\" '--train --prep_only 1 ...'" >&2; exit 64; }
    check_nb "$1"; check_args "$2"
    case " $2 " in *" --prep_only 1 "*) ;; *) die "prep runs CPU-only notebook commands with --prep_only 1; GPU work goes through nb/job" ;; esac
    V=$(version_of "$1")
    "$0" "$SERVER" sync
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$REPO/$1" "$USER@$HOST:$(esc "$REMOTE_REPO/$1")"
    {
      printf 'NB=%s\nNB_ARGS=%s\n' "$(sq "$1")" "$(sq "$2")"
      cat <<'EOF'
set -eu
B=$(basename "$NB" .ipynb); B=${B%% *}
mkdir -p "$TMPDIR/nbrun"
PY="$TMPDIR/nbrun/nb_${B}_$(sha1sum "$NB" | cut -c1-10).py"
[ -f "$PY" ] || { jupyter nbconvert --to script --stdout "$NB" 2>/dev/null > "$PY.tmp.$$" && mv "$PY.tmp.$$" "$PY"; }
echo "prep on $(hostname) $(TZ=Asia/Seoul date '+%F %T KST'), CPU only (CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'), $OMP_NUM_THREADS threads: $NB $NB_ARGS"
rc=0; TRITON_DISABLE_LINE_INFO=1 python "$PY" $NB_ARGS || rc=$?
echo "EXIT $rc $(TZ=Asia/Seoul date '+%F %T KST')"
EOF
    } | ssh_ "$ENV; $THREADS; mkdir -p logs/slurm && cat > logs/slurm/prep_$V.sh && (setsid nohup nice -n 10 bash logs/slurm/prep_$V.sh > logs/prep_$V.out 2>&1 < /dev/null &) && echo started prep_$V on $SERVER, \$T threads: log $REMOTE_REPO/logs/prep_$V.out"
    ;;
  nb|job)
    if [ "$CMD" = job ]; then
      [ "$#" -ge 2 ] || { echo "usage: $0 $SERVER job <name> \"<notebook>\" --mem <M> --power <pct> --args '<notebook args>' [--gpus 1] [--time T] [--cpus C] [--env \"...\"]" >&2; exit 64; }
      case "$1" in *[!A-Za-z0-9_.-]*|'') echo "bad name: $1" >&2; exit 64 ;; esac
      JNAME=$1; shift
    fi
    [ "$#" -ge 1 ] || { echo "usage: $0 $SERVER nb \"<notebook>\" --mem <M> --power <pct> [--gpus 1] [--time T] [--cpus C] [--env \"NB_X=v ...\"] [--probe-first]" >&2; exit 64; }
    NB=$1; shift
    check_nb "$NB"
    G=1; MEM=; TIME=2-00:00:00; CPUS=; ENVW=; PF=0; ARGS=; POWER=
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --gpus) G=${2:-}; shift 2 ;;
        --mem) MEM=${2:-}; shift 2 ;;
        --time) TIME=${2:-}; shift 2 ;;
        --cpus) CPUS=${2:-}; shift 2 ;;
        --env) ENVW=${2:-}; shift 2 ;;
        --power) POWER=${2:-}; shift 2 ;;
        --args) [ "$CMD" = job ] || die "--args is for job"; ARGS=${2:-}; shift 2 ;;
        --probe-first) [ "$CMD" = nb ] || die "--probe-first is for nb"; PF=1; shift ;;
        *) die "unknown option $1" ;;
      esac
    done
    case "$G" in 1) ;; *) die "one GPU per job on the lab servers (--gpus 1; the lab notebooks refuse more)" ;; esac
    power_ok "$POWER"
    check_mem "$MEM" "$G"
    CPUS=${CPUS:-$((8 * G))}
    case "$CPUS" in ''|*[!0-9]*) die "bad --cpus $CPUS" ;; esac
    [ "$CPUS" -ge 1 ] && [ "$CPUS" -le $((CPUS_MAX_PER_GPU * G)) ] || die "--cpus must be 1..$((CPUS_MAX_PER_GPU * G))"
    case "$TIME" in ''|*[!0-9:-]*) die "bad --time $TIME" ;; esac
    check_env "$ENVW"
    case " $ENVW" in *" NB_GPU_BUDGET_GB="*) ;; *) ENVW="NB_GPU_BUDGET_GB=$BUDGET_DEFAULT${ENVW:+ $ENVW}"; echo "[mlml] NB_GPU_BUDGET_GB=$BUDGET_DEFAULT added (under 80% of the ${CARD_GIB} GiB CUDA reports for this card)" ;; esac
    V=$(version_of "$NB")
    if [ "$CMD" = nb ]; then
      SUF=""                                                       # the job name carries the part of the grid it runs (a probe-only job: _probe)
      set -f
      for w in $ENVW; do
        case "$w" in NB_MODE=probe) SUF="${SUF}_probe" ;; NB_GROUP=*) SUF="${SUF}_g${w#*=}" ;; NB_SEEDS=*) SUF="${SUF}_s$(printf '%s' "${w#*=}" | tr ',' '-')" ;; esac
      done
      set +f
      JNAME="sa_${V}${SUF}"; LOGN="nb_$V"
    else
      check_args "$ARGS"
      [ -n "$ARGS" ] || die "job needs --args '<notebook args>' (e.g. --train --smoke 1 ...)"
      LOGN=$JNAME
    fi
    submit "$JNAME" "$LOGN" "$NB" "$G" "$CPUS" "$MEM" "$TIME" "$PF" "$ENVW" "$ARGS"
    ;;
  gpucheck)
    POWER=; [ "${1:-}" = --power ] && POWER=${2:-}
    power_ok "$POWER"
    take_lock
    check_gpus 1
    st=$(ssh_ "sinfo -h -N -n $NODE -o %t 2>/dev/null | head -1") || die "cannot reach $SERVER"
    case "$st" in ''|*drain*|*drng*|*down*|*fail*|*maint*|*unk*|*'*'*) die "node '$NODE' is '$st': no job" ;; esac
    JID=$(gen_gpucheck | ssh_ "cd $WORK && sbatch --parsable") || die "sbatch refused the check"
    JID=${JID%%;*}
    case "$JID" in ''|*[!0-9]*) die "sbatch gave no job id: $JID" ;; esac
    post_check "$JID"
    echo "submitted gpucheck job $JID on $SERVER; read it in a few minutes: $0 $SERVER run 'cat $WORK/gpucheck_$JID.out'"
    ;;
  status)
    ssh_ "squeue -u $USER -o '%.10i %.9P %.24j %.8T %.10M %.6D %b %R' 2>/dev/null; sinfo -h -N -n $NODE -o '%N %t %G %C %m %e' 2>/dev/null; df -h $WORK 2>/dev/null | tail -1; free -g | head -2"
    echo "my GPUs on the cluster (both projects): $(my_gpus) / $MAX_GPUS"
    ;;
  mem)
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER mem <jobid>" >&2; exit 64; }
    case "$1" in *[!0-9]*|'') echo "bad job id" >&2; exit 64 ;; esac
    ssh_ "sstat -a -j $1 -n -P --format=JobID,MaxRSS,MaxRSSNode,AveCPU 2>/dev/null; sacct -j $1 -n -P --format=JobID,State,Elapsed,MaxRSS,ReqMem,AllocTRES%60 2>/dev/null"
    ;;
  cancel)
    [ "$#" -eq 1 ] || { echo "usage: $0 $SERVER cancel <jobid>" >&2; exit 64; }
    case "$1" in *[!0-9]*|'') echo "bad job id" >&2; exit 64 ;; esac
    ssh_ "squeue -u $USER -h -o %i | grep -qx '$1' && scancel '$1' && echo cancelled $1 || { echo 'not my job: $1' >&2; exit 65; }"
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
  *) echo "usage: $0 $SERVER {first|run|cpu|setup|sync|prep|nb|job|gpucheck|status|mem|cancel|nbget|pull} ..." >&2; exit 64 ;;
esac
