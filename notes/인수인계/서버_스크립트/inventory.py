# inventory.py: running GPU processes per card from the ledger, with their launcher (process group), state id, sha, step and ETA
import json, glob, os, re, subprocess, time
R = "/data/daehan/Square_Attention"; D = "/data/daehan/tmp/l09"
CARDS = {"4f04": "GPU1", "9ac9": "GPU2", "7d31": "GPU3", "be69": "GPU4", "410e": "GPU5", "e419": "GPU6", "8cf9": "GPU7"}
state = {}
for l in open(f"{D}/sched_state.txt"):
    p = l.split()
    m = re.search(r"launcher (\d+)", l)
    if m and len(p) > 1 and p[1] == "started": state[int(m.group(1))] = p[0]
def pgid(pid):
    try: return os.getpgid(pid)
    except Exception: return None
def args(pid):
    try: return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: return ""
for f in sorted(glob.glob(f"{R}/ckpt/0.6/gpu_ledger/*.json")):
    u = os.path.basename(f)[:-5]; c = CARDS.get(u[-4:])
    if not c: continue
    for e in json.load(open(f))["runs"]:
        pid = e["pid"]
        if not os.path.exists(f"/proc/{pid}"): continue
        g = pgid(pid); sid = state.get(g, "?")
        la = args(g) if g else ""
        sha = (re.search(r"= ([0-9a-f]{64})", la) or [None, "?"])[1][:8]
        env = " ".join(x for x in re.findall(r"NB_[A-Z_]+=\S+", la) if not x.startswith("NB_GPU_LIMIT"))
        step = eta = "-"
        m = re.match(r"(0\.\d+_[A-Z])_(.+)_s(\d)$", sid)
        if m:
            V, row, sd = m.groups()
            logs = glob.glob(f"{R}/logs/{V.split('_')[0]}/{V}_tok*/{row}*_s{sd}.log")
            for lg in logs:
                lines = [x for x in open(lg, errors="replace") if x.startswith("step ")]
                if lines:
                    mm = re.match(r"step (\d+)/(\d+) .* t (\d+)s", lines[-1])
                    if mm:
                        s, n, t = map(int, mm.groups()); step = f"{s}/{n}"
                        if s > 0: eta = time.strftime("%H:%M", time.localtime(time.time() + (n - s) * t / s + 9*3600 - time.timezone - 0)) if False else f"+{(n - s) * t / s / 3600:.1f}h"
        print(f"{c}\t{sid}\t{e['what']}\tcap {e['cap_gb']}\tbook {e['cap_gb']+2:.1f}\tsha {sha}\tstep {step}\tleft {eta}\t{env[:120]}")
