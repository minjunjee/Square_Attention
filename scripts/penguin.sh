#!/bin/sh
# Runs commands on penguin (NVIDIA DGX Spark, GB10, 121 GiB memory shared by CPU and GPU) with its rules enforced.
# Rules (CREDENTIAL/CANREAD/PENGUIN.md): the total memory of everything on the machine stays under 115 GiB; no OOM.
# The password is passed with sshpass -f only; never read or print the credential file.
#   scripts/penguin.sh run '<command>'            in ~/Square_Attention, foreground
#   scripts/penguin.sh bg <name> <GiB> '<cmd>'    detached, inside a cgroup with a hard memory limit of <GiB>; log logs/<name>.out
#   scripts/penguin.sh sync                       pushes this repo (not ckpt, logs)
#   scripts/penguin.sh pull <remote> <local>
#   scripts/penguin.sh mem                        memory in use on the machine and by this project
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# Pause switch: while the file penguin.paused exists in the repo root, nothing here opens a connection (the owner's order;
# every caller goes through this script: the dashboard collector, backup, dashcheck, disk report, agents). Remove the file
# only when the owner says penguin may be used again.
[ ! -f "$REPO/penguin.paused" ] || { echo "[penguin] paused: $(head -1 "$REPO/penguin.paused")" >&2; exit 75; }
PW_FILE="$REPO/../CREDENTIAL/DONOTREAD/PENGUIN"
HOST=penguin; USER=penguin
RR=/home/penguin/Square_Attention
CAP=115                                                          # GiB, whole machine
[ -f "$PW_FILE" ] || { echo "credential file missing" >&2; exit 66; }
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30"
esc() { printf '%s' "$1" | sed 's/ /\\ /g'; }             # remote paths with spaces
ssh_() { sshpass -f "$PW_FILE" ssh $SSH_OPTS "$USER@$HOST" "$@"; }
ENV="cd $RR && export TMPDIR=$RR/tmp TRITON_CACHE_DIR=$RR/tmp/triton_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$RR/.venv/bin:\$PATH && mkdir -p tmp logs"
case "${1:-}" in
  run) [ "$#" -eq 2 ] || exit 64; ssh_ "$ENV; $2" ;;
  bg)
    [ "$#" -eq 4 ] || { echo "usage: $0 bg <name> <GiB> '<cmd>'" >&2; exit 64; }
    NAME=$2; GB=$3
    case "$GB" in ''|*[!0-9]*) echo "GiB must be an integer" >&2; exit 64 ;; esac
    # refuse if the machine would go above the cap: used now + this limit
    USED=$(ssh_ "free -g | awk '/Mem:/ {print \$3}'")
    [ $((USED + GB)) -le $CAP ] || { echo "[penguin] refused: ${USED} GiB in use + ${GB} GiB > ${CAP} GiB" >&2; exit 65; }
    Q=$(printf '%s' "$4" | sed "s/'/'\\\\''/g")
    ssh_ "$ENV; setsid nohup systemd-run --user --scope --quiet -p MemoryMax=${GB}G -p MemorySwapMax=0 -- bash -c '$Q' > logs/$NAME.out 2>&1 < /dev/null & echo started $NAME limit ${GB}G, pid \$!" ;;
  sync) sshpass -f "$PW_FILE" rsync -az --update -e "ssh $SSH_OPTS" --exclude .git --exclude ckpt --exclude .venv --exclude __pycache__ --exclude .ipynb_checkpoints --exclude logs/ --exclude tmp/ "$REPO/" "$USER@$HOST:$RR/" ;;
  pull) [ "$#" -eq 3 ] || exit 64; sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$(esc "$2")" "$3" ;;
  mem) ssh_ "free -g | sed -n 1,2p; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; systemctl --user list-units --type=scope --no-legend | head" ;;
  *) echo "usage: $0 {run|bg|sync|pull|mem}" >&2; exit 64 ;;
esac
