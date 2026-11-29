"""Report the fixed two-seed copy selector on the predeclared held-out questions."""
import hashlib
import json
from pathlib import Path
import numpy as np

book = next(Path("code/0.15").glob("0.15_Lgate *.ipynb"))
sha = hashlib.sha256(book.read_bytes()).hexdigest()
folder = Path("results/copy_gate_0.15_Lgate")
data = [json.loads((folder / f"all_lora_s{i}_e00f3ace_{sha[:8]}.json").read_bytes()) for i in (0, 1)]
assert all(r["identity"][0] == sha and r["mode"] == "eval" and r["n"] == 128 and r["train_n"] == 256 for r in data)
ids = [[x["id"] for x in r["items"]] for r in data]
assert ids[0] == ids[1] and len(set(ids[0])) == 128
draws = np.random.default_rng(15123).integers(0, 128, size=(10000, 128))
arms = ["standard"] + [f"{a}_{k}" for a in ("vocabulary", "one", "two", "scrambled") for k in ("linear", "threshold")]
scores = {}
summary = {}
for name in arms:
    values = {metric: [] for metric in ("f1", "em")}
    counts = []
    for r in data:
        row_counts = dict(seed=r["seed"], switches=0, changed=0, recovered=0, lost=0, candidate_recoverable=0)
        points = {metric: [] for metric in values}
        for q in r["items"]:
            base = q["arms"]["standard"]
            arm, kind = name.split("_") if name != "standard" else ("standard", None)
            switch = kind is not None and q["switch"][arm][kind]
            cand = q["arms"][arm]
            result = cand if switch else base
            row_counts["switches"] += int(switch)
            row_counts["changed"] += result["pred"] != base["pred"]
            row_counts["recovered"] += result["em"] > base["em"]
            row_counts["lost"] += result["em"] < base["em"]
            row_counts["candidate_recoverable"] += cand["em"] > base["em"]
            for metric in points:
                points[metric].append(result[metric])
        for metric in points:
            values[metric].append(points[metric])
        counts.append(row_counts)
    scores[name] = {metric: np.array(x) for metric, x in values.items()}
    summary[name] = dict(counts=counts, scores={m: 100*float(v.mean()) for m, v in scores[name].items()})
pairs = {}
passed = True
for other in ("standard", "one_linear", "vocabulary_linear", "scrambled_linear", "two_threshold"):
    pairs[other] = {}
    for metric in ("f1", "em"):
        diff = 100*(scores["two_linear"][metric]-scores[other][metric])
        lo, hi = np.percentile(diff.mean(0)[draws].mean(1), [2.5, 97.5])
        pairs[other][metric] = dict(seed_pp=diff.mean(1).tolist(), mean_pp=float(diff.mean()), ci95_pp=[lo, hi])
        passed = passed and bool(min(diff.mean(1)) > 0 and lo > 0)
report = dict(sha=sha, accepted=passed, arms=summary, two_linear_minus=pairs,
              costs=[{k: r[k] for k in ("seed", "train_n", "train_responses", "train_s", "elapsed_s", "reserved_gib")} for r in data],
              policies=[r["policies"] for r in data])
path = folder/f"paired_{sha[:8]}.json"
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
temp.replace(path)
print(json.dumps({k: report[k] for k in ("accepted","arms","two_linear_minus","costs")},ensure_ascii=False))
