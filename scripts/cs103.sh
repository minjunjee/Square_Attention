#!/bin/sh
# Runs commands on the course server cs103 (user ubuntu) with the rules of CREDENTIAL/CANREAD/CS103.md enforced.
# The password is passed with sshpass -f only; never read or print the credential file.
#
#   scripts/cs103.sh run '<command>'        runs in /data/daehan/Square_Attention with GPUs 6,7 (by UUID), in the foreground
#   scripts/cs103.sh bg <name> '<command>'  same, detached (survives the ssh session); output in logs/<name>.out
#   scripts/cs103.sh nb code/0.0/notebooks/NN_x.ipynb   pushes the code and that notebook, converts it mechanically to a .py (outside the repo)
#                                           and runs it in the background: all its runs on GPUs 6,7, then its analysis
#   scripts/cs103.sh nbexec code/0.0/notebooks/NN_x.ipynb  same, but executes the notebook itself so the outputs are saved in it
#   scripts/cs103.sh nbget code/0.0/notebooks/NN_x.ipynb  copies the executed notebook (and results/) back
#   scripts/cs103.sh sync                   pushes this repo (code, notebooks, jobs; not ckpt/.venv) to the server
#   scripts/cs103.sh pull <remote> <local>  copies results back (remote path under /data/daehan)
#   scripts/cs103.sh gpus                   nvidia-smi of GPUs 6,7 and this user's GPU processes
#
# HARD RULES (blocked here):
#   - GPU 6 and GPU 7 only, always by UUID. Any other GPU or MIG instance needs the user's explicit, time-limited
#     approval, written as a line "<UUID> <YYYY-MM-DD HH:MM KST expiry> <note>" in gpu_grant.txt (repo root, not in
#     git). Expired grants are refused, and a run on a granted device is killed by `timeout` at the expiry.
#     MIG settings are never touched.
#   - work only under /data/daehan. No sudo/systemctl/apt/kill -9 -1/pkill -f.
#   - no OOM: check free memory with `gpus` before launching (caller's duty).
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PW_FILE="$REPO/../CREDENTIAL/DONOTREAD/CS103"
HOST=192.249.19.233
USER=ubuntu
WORK=/data/daehan
REMOTE_REPO=$WORK/Square_Attention
GPU6=GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419
GPU7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9
[ -f "$PW_FILE" ] || { echo "credential file missing: $PW_FILE" >&2; exit 66; }
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 22"
esc() { printf '%s' "$1" | sed 's/ /\\ /g'; }             # remote paths with spaces
ssh_() { sshpass -f "$PW_FILE" ssh $SSH_OPTS "$USER@$HOST" "$@"; }

guard_cmd() {
  case "$1" in
    *sudo*|*" su "*|*systemctl*|*reboot*|*shutdown*|*poweroff*|*"apt "*|*apt-get*|*dpkg*|*mount*|*mkfs*|*"kill -9 -1"*|*"pkill -f"*|*"rm -rf /"[!d]*|*"rm -rf /"|*chown*|*usermod*|*passwd*|*nvidia-smi\ -mig*|*"nvidia-smi mig"*|*"nvidia-smi -i"*)
      echo "[cs103] blocked by HARD RULE: run it by hand after the user approves" >&2; exit 65 ;;
  esac
}

case "${1:-}" in
  run|bg)
    MODE=$1
    if [ "$MODE" = bg ]; then
      [ "$#" -eq 3 ] || { echo "usage: $0 bg <name> '<command>'" >&2; exit 64; }
      case "$2" in *[!A-Za-z0-9_.-]*|'') echo "bad name: $2" >&2; exit 64 ;; esac
      NAME=$2; shift
    fi
    [ "$#" -eq 2 ] || { echo "usage: $0 run '<command>'" >&2; exit 64; }
    guard_cmd "$2"
    DEVS="${CS103_DEVICES:-$GPU6,$GPU7}"
    NOW=$(date +%s); LIFE=0
    OLDIFS="$IFS"; IFS=','
    for d in $DEVS; do
      case "$d" in "$GPU6"|"$GPU7") continue ;; esac
      line=$(grep -E "^$d " "$REPO/gpu_grant.txt" 2>/dev/null | tail -1 || true)
      [ -n "$line" ] || { echo "[cs103] HARD RULE: $d is not GPU 6/7 and has no grant in gpu_grant.txt" >&2; exit 65; }
      exp=$(echo "$line" | awk '{print $2" "$3}')
      end=$(TZ=Asia/Seoul date -j -f "%Y-%m-%d %H:%M" "$exp" +%s 2>/dev/null) || { echo "[cs103] bad grant expiry: $line" >&2; exit 65; }
      left=$((end - NOW))
      [ "$left" -gt 60 ] || { echo "[cs103] HARD RULE: grant for $d expired at $exp KST" >&2; exit 65; }
      if [ "$LIFE" -eq 0 ] || [ "$left" -lt "$LIFE" ]; then LIFE=$left; fi
    done
    IFS="$OLDIFS"
    CMD="$2"
    if [ "$LIFE" -gt 0 ]; then                                   # granted devices: the whole command gets TERM at the expiry
      case "$CMD" in *"tmux new"*|*nohup*|*setsid*|*disown*|*" &"|*" & "*)
        echo "[cs103] granted devices: no tmux/nohup/& inside the command (it would escape the timeout); use '$0 bg <name> ...'" >&2; exit 65 ;; esac
      Q=$(printf '%s' "$CMD" | sed "s/'/'\\\\''/g")
      CMD="timeout --signal=TERM --kill-after=30s ${LIFE}s bash -c '$Q'"
    fi
    if [ "$MODE" = bg ]; then
      Q=$(printf '%s' "$CMD" | sed "s/'/'\\\\''/g")
      CMD="mkdir -p logs; setsid nohup bash -c '$Q' > logs/$NAME.out 2>&1 < /dev/null & echo started $NAME, pid \$!"
    fi
    ssh_ "mkdir -p $REMOTE_REPO $WORK/tmp && cd $REMOTE_REPO && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$DEVS TMPDIR=$WORK/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$WORK/hf_home TRITON_CACHE_DIR=$WORK/tmp/triton_cache OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} PATH=$REMOTE_REPO/.venv/bin:\$HOME/.local/bin:\$PATH; $CMD"
    ;;
  sync)
    sshpass -f "$PW_FILE" rsync -az --update -e "ssh $SSH_OPTS" --exclude .git --exclude ckpt --exclude .venv --exclude '__pycache__' \
      --exclude '.ipynb_checkpoints' --exclude 'logs/' "$REPO/" "$USER@$HOST:$REMOTE_REPO/"
    ;;
  nb)
    [ "$#" -eq 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 nb code/0.0/notebooks/<name>.ipynb (path relative to the repo)" >&2; exit 64; }
    "$0" sync
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$REPO/$2" "$USER@$HOST:$(esc "$REMOTE_REPO/$2")"     # this notebook always wins
    N=$(basename "$2" .ipynb | cut -d" " -f1)                      # the version, e.g. 0.1_A
    exec "$0" bg "nb_$N" "scripts/nbrun.sh '$2' && echo NOTEBOOK DONE"
    ;;
  nbexec)
    [ "$#" -eq 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 nbexec code/0.0/notebooks/<name>.ipynb" >&2; exit 64; }
    "$0" sync
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$REPO/$2" "$USER@$HOST:$(esc "$REMOTE_REPO/$2")"
    N=$(basename "$2" .ipynb | cut -d" " -f1)                      # the version, e.g. 0.1_A
    exec "$0" bg "nb_$N" ".venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 '$2' && echo NOTEBOOK DONE"
    ;;
  nbget)
    [ "$#" -eq 2 ] || { echo "usage: $0 nbget code/0.0/notebooks/<name>.ipynb" >&2; exit 64; }
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$(esc "$REMOTE_REPO/$2")" "$REPO/$2"
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$REMOTE_REPO/results/" "$REPO/results/"
    ssh_ "tail -2 $REMOTE_REPO/logs/nb_$(basename "$2" .ipynb | cut -d" " -f1).out"
    ;;
  pull)
    [ "$#" -eq 3 ] || { echo "usage: $0 pull <remote> <local>" >&2; exit 64; }
    case "$2" in $WORK/*) ;; *) echo "[cs103] remote path must be under $WORK" >&2; exit 65 ;; esac
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$(esc "$2")" "$3"
    ;;
  gpus)
    ssh_ "nvidia-smi --id=$GPU6,$GPU7 --query-gpu=uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader | grep -E '$GPU6|$GPU7' | sed 's/$GPU6/GPU6/;s/$GPU7/GPU7/'; echo 'compute apps on 6/7:'; nvidia-smi --id=$GPU6,$GPU7 --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | grep -E '$GPU6|$GPU7' || echo none; df -h $WORK | tail -1"
    ;;
  *) echo "usage: $0 {run|bg|nb|nbexec|nbget|sync|pull|gpus}" >&2; exit 64 ;;
esac
