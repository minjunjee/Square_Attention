# addlines.py <V> <sha> <prio> <micro> <rows,comma> <seeds,comma>: queue lines "<prio> <V> <sha> <group> <row> <seed> <micro> <cap>"
# from the last non-OOM record of (row, micro) in results/probe_<V>.jsonl (cap = ceil(1.1 x reserved, 0.1)); each new line goes right
# after the existing lines of the same run (so micro 8 is tried before micro 4); a line already there is not added again.
import json, math, re, glob, sys
V, S, P, M, ROWS, SEEDS = sys.argv[1:7]; M = int(M)
R = "/data/daehan/Square_Attention"; D = "/data/daehan/tmp/l09"
last = {}
for l in open(f"{R}/results/probe_{V}.jsonl"):
    r = json.loads(l)
    if r.get("oom") or r.get("reserved_gb") is None: continue
    last[(r["row"], int(r["micro_bs"]))] = r
nb = glob.glob(f"{R}/code/{V.split('_')[0]}/{V} *.ipynb")[0]
src = "".join("".join(c["source"]) for c in json.load(open(nb))["cells"] if c["cell_type"] == "code")
group = {m.group(1): m.group(2) for m in re.finditer(r'"(\w+)":\s*dict\(group=(\d)', src)}
q = open(f"{D}/queue.txt").read().splitlines()
added = []
for s in SEEDS.split(","):
    for row in ROWS.split(","):
        r = last.get((row, M))
        if r is None: print(f"{V} {row} micro {M}: no record; not queued"); continue
        cap = math.ceil(round(1.1 * float(r["reserved_gb"]), 6) * 10) / 10
        line = f"{P} {V} {S} {group[row]} {row} {s} {M} {cap}"
        key = f" {V} {S} {group[row]} {row} {s} {M} "
        if any(key in (x + " ") and not x.startswith("#") for x in q): print("already:", line); continue
        idx = [i for i, x in enumerate(q) if f" {V} {S} {group[row]} {row} {s} " in x and not x.startswith("#")]
        if idx: q.insert(idx[-1] + 1, line)
        else: q.append(line)
        added.append(line); print("queued:", line, f"(reserved {r['reserved_gb']}, step {r.get('step_s')} s)")
open(f"{D}/queue.txt.new", "w").write("".join(x + "\n" for x in q))
import os; os.replace(f"{D}/queue.txt.new", f"{D}/queue.txt")
print(len(added), "lines added")
