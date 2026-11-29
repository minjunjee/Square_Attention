# informational room estimate per card (the launchers decide): 90 - (used + sum over live ledger entries of max(0, cap + 2 - held))
import json, os, subprocess, sys
try:
    LIMIT = float(open("/data/daehan/tmp/l09/limit").read().strip())
except Exception:
    LIMIT = 90.0
if LIMIT not in (90.0, 93.0):
    LIMIT = 90.0
OUT = {}
U = dict(zip("1 2 3 4 5 6 7".split(), "GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31 GPU-6c3df329-6760-6320-4613-e6a25973be69 GPU-446f0d79-347a-62cb-f394-be4a9f8b410e GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419 GPU-cff86157-308b-5bfb-7f38-3a9801628cf9".split()))   # GPUs 4, 5 granted 2026-11-29 20:2x
q = subprocess.run(["/usr/bin/nvidia-smi", "--id=" + ",".join(U.values()), "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
used = {l.split(",")[0].strip(): float(l.split(",")[1]) / 1024 for l in q.strip().splitlines()}
a = subprocess.run(["/usr/bin/nvidia-smi", "--id=" + ",".join(U.values()), "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
held = {}
for l in a.strip().splitlines():
    p, u, m = [x.strip() for x in l.split(",")]
    held[(u, int(p))] = float(m) / 1024
for k, u in U.items():
    f = f"/data/daehan/Square_Attention/ckpt/0.6/gpu_ledger/{u}.json"
    led = json.load(open(f)) if os.path.exists(f) else {}
    ents = led.get("runs", led) if isinstance(led, dict) else led
    rem, n, names = 0.0, 0, []
    items = [(e["pid"], e) for e in ents]
    for pid, e in items:
        pid = int(pid); cap = float(e["cap_gb"])
        if not os.path.exists(f"/proc/{pid}"):
            continue
        n += 1; rem += max(0.0, cap + 2 - held.get((u, pid), 0.0)); names.append(f"{e.get('what')}:{cap:g}")
    # reservations (launch agent): {uuid: GiB} held for a process the ledger does not show (a busy-card probe's cap)
    resv = {}
    try:
        resv = json.load(open("/data/daehan/tmp/l09/reserve.json"))
    except Exception:
        pass
    rem += float(resv.get(u, 0))
    OUT[u] = round(LIMIT - used[u] - rem, 2)
    if "--json" in sys.argv: continue
    print(f"GPU{k}: used {used[u]:.1f} + remaining bookings {rem:.1f} ({n} live) -> room {LIMIT - used[u] - rem:.1f} GiB | " + " ".join(names))

if "--json" in sys.argv:
    print(json.dumps(OUT))
