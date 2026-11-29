"""Summarize both trained seeds jointly on matching held-out question IDs."""
import hashlib
import json
from pathlib import Path
import numpy as np

folder = Path("results/copy_held_0.15_Lheld")
book = next(Path("code/0.15").glob("0.15_Lheld *.ipynb"))
sha = hashlib.sha256(book.read_bytes()).hexdigest()
data = [json.loads((folder / f"all_lora_s{i}_e00f3ace_{sha[:8]}.json").read_bytes()) for i in (0, 1)]
assert all(r["identity"][0] == sha and r["mode"] == "eval" and r["seed"] == i and r["n"] == 512 for i, r in enumerate(data))
ids = [[x["id"] for x in r["items"]] for r in data]
assert ids[0] == ids[1] and len(set(ids[0])) == 512
rng = np.random.default_rng(15012)
resampled = rng.integers(0, 512, size=(10000, 512))
arms = ("standard", "frequency", "one", "two", "scrambled", "all_two", "matched_all_two")
scores = {}
for arm in arms:
    scores[arm] = {}
    for metric in ("f1", "em"):
        vals = np.array([[x["arms"][arm][metric] for x in r["items"]] for r in data])
        scores[arm][metric] = vals
paired = {}
passed = True
start_passed = True
for arm in arms:
    if arm == "two":
        continue
    paired[arm] = {}
    for metric in ("f1", "em"):
        delta = 100 * (scores["two"][metric] - scores[arm][metric])
        lo, hi = np.percentile(delta.mean(0)[resampled].mean(1), [2.5, 97.5])
        paired[arm][metric] = dict(seed_pp=delta.mean(1).tolist(), mean_pp=float(delta.mean()), ci95_pp=[float(lo), float(hi)])
        win = bool((delta.mean(1) > 0).all() and lo > 0)
        if arm in ("all_two", "matched_all_two"):
            start_passed = start_passed and win
        else:
            passed = passed and win
summaries = {}
for arm in arms:
    counts = []
    for i, r in enumerate(data):
        pairs = [(x["arms"][arm], x["arms"]["standard"]) for x in r["items"]]
        counts.append(dict(seed=i, changed=sum(a["pred"] != b["pred"] for a, b in pairs),
                           first_changed=sum(a["first"] != b["first"] for a, b in pairs),
                           recovered=sum(a["em"] > b["em"] for a, b in pairs),
                           lost=sum(a["em"] < b["em"] for a, b in pairs)))
    summaries[arm] = dict(scores={m: 100 * float(scores[arm][m].mean()) for m in ("f1", "em")}, counts=counts)
# Exploratory reach of the frozen memory, evaluated after registering primary tests.
reach = []
for i, r in enumerate(data):
    rows = r["items"]
    pairs = [(x["arms"]["one"], x["arms"]["two"]) for x in rows]
    mechanisms = ("one", "two", "scrambled")
    reach.append(dict(seed=i, one_vs_two_first=sum(a["first"] != b["first"] for a, b in pairs),
                      one_vs_two_pred=sum(a["pred"] != b["pred"] for a, b in pairs),
                      one_vs_two_f1=sum(a["f1"] != b["f1"] for a, b in pairs),
                      any_memory_change=sum(any(x["arms"][a]["pred"] != x["arms"]["standard"]["pred"] for a in mechanisms) for x in rows),
                      standard_errors=sum(x["arms"]["standard"]["em"] == 0 for x in rows),
                      oracle_recovered=sum(x["arms"]["standard"]["em"] == 0 and any(x["arms"][a]["em"] for a in mechanisms) for x in rows)))
cost = []
for r in data:
    median = lambda key: float(np.median([x[key] for x in r["items"]]))
    cost.append(dict(seed=r["seed"], process_s=r["elapsed_s"], reserved_gib=r["reserved_gib"],
                     median_read_ms=1000*median("all_reads_s"), median_memory_bytes=median("memory_bytes"), native_protected_yes_no=sum(x["protected_yes_no"] for x in r["items"]),
                     native_source_starts=sum(x["native_has_start"] for x in r["items"]), train_gold_starts=r["train_copy_word"],
                     median_standard_decode_ms=1000*float(np.median([x["arms"]["standard"]["decode_s"] for x in r["items"]])),
                     training_copy_coverage=[r["train_copy_first"], r["train_n"]]))
report = dict(sha=sha, accepted=passed, start_supported=start_passed, questions=512, seeds=2, bootstrap_draws=10000,
              arms=summaries, two_minus=paired, costs=cost, exploratory_reach=reach)
target = folder / f"paired_{sha[:8]}.json"
temp = target.with_suffix(".tmp")
temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
temp.replace(target)
print(json.dumps(report, ensure_ascii=False))
