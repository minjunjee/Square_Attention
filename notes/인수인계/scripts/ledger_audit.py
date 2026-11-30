import json, os, subprocess
U = "GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31 GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419 GPU-cff86157-308b-5bfb-7f38-3a9801628cf9".split()
a = subprocess.run(["/usr/bin/nvidia-smi", "--id=" + ",".join(U), "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
held = {}
for l in a.strip().splitlines():
    p, u, m = [x.strip() for x in l.split(",")]
    held[(u, int(p))] = float(m) / 1024
mine = set(int(x) for x in subprocess.run(["pgrep", "-u", "ubuntu"], capture_output=True, text=True).stdout.split())
for u in U:
    f = f"/data/daehan/Square_Attention/ckpt/0.6/gpu_ledger/{u}.json"
    led = json.load(open(f)) if os.path.exists(f) else {}
    ents = led.get("runs", led) if isinstance(led, dict) else led
    print("==", u[-4:])
    pids_l = set()
    for e in ents:
        pid = int(e["pid"]); alive = os.path.exists(f"/proc/{pid}")
        if not alive: continue
        pids_l.add(pid)
        h = held.get((u, pid), 0.0)
        try: cmd = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")[:60]
        except Exception: cmd = "?"
        print(f"  pid {pid} cap {float(e['cap_gb']):5.1f} held {h:5.1f} cap+2-held {float(e['cap_gb'])+2-h:5.1f} | {str(e.get('what'))[:40]} | {cmd}")
    for (uu, p), h in held.items():
        if uu == u and p not in pids_l and p in mine:
            print(f"  GPU proc not in ledger: pid {p} held {h:.1f}")
