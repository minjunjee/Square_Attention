"""Verify the six completed Kheld generation files against their frozen question and weight IDs."""

import ast
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def summarize(folder, notebook):
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    cells = json.loads(notebook.read_bytes())["cells"]
    fingerprints = next(
        ast.literal_eval(line.split("=", 1)[1])
        for cell in cells for line in cell["source"] if line.startswith("FINGERPRINTS=")
    )
    frozen = json.loads((folder / "frozen.json").read_bytes())
    paired = json.loads((folder / "paired.json").read_bytes())
    assert frozen["sha"] == paired["sha"] == digest and frozen["manifest"] == paired["manifest"]
    ids = frozen["ids"]
    assert len(ids) == len(set(ids)) == 512 and len(set(frozen["excluded"])) == 640
    assert set(ids).isdisjoint(frozen["excluded"])
    sources = {}
    arms = {}
    raw = {}
    item_keys = None
    for arm in ("content", "constant", "standard"):
        scores = []
        for seed in (0, 1):
            path = folder / f"{arm}_s{seed}_{digest[:8]}.json"
            contents = path.read_bytes()
            data = json.loads(contents)
            assert (data["sha"], data["manifest"], data["row"], data["seed"]) == (digest, frozen["manifest"], arm, seed)
            items = data["items"]
            assert [i["id"] for i in items] == ids
            keys = [(i["answer"], i["answer_tokens"], i["answer_bytes"]) for i in items]
            if item_keys is None:
                item_keys = keys
            assert keys == item_keys and all(n > 0 and b > 0 for _, n, b in keys)
            kind = "all_lora" if arm == "standard" else "square"
            parent = "0.11_C" if arm == "standard" else "0.11_D"
            prefix = f"ckpt/0.11/{parent}_sft/{kind}_s{seed}_"
            adapter, = [value for key, value in fingerprints.items() if key.startswith(prefix)]
            gate = None if arm == "standard" else fingerprints[f"ckpt/0.12/0.12_K_sft/{arm}_s{seed}_e00f3ace_c5e789dc.pt"]
            assert data["adapter_sha"] == adapter and data["gate_sha"] == gate
            assert len(data["replay"]) == 128 and 0 <= data["replay_exact"] <= 128
            sources[path.name] = hashlib.sha256(contents).hexdigest()
            raw[arm, seed] = items
            scores.append({
                **{k: mean(i[k] for i in items) for k in ("f1", "em", "bpb")},
                "replay_exact_of_128": data["replay_exact"],
                "seconds_for_512": data["seconds"], "reserved_gib": data["reserved_gib"],
            })
        arms[arm] = {"by_seed": scores, "mean": {k: mean(s[k] for s in scores) for k in ("f1", "em", "bpb")}}
    contrasts = {}
    for reference in ("constant", "standard"):
        changes = []
        f1_deltas = []
        for seed in (0, 1):
            pairs = list(zip(raw["content", seed], raw[reference, seed]))
            f1_deltas.append(mean(a["f1"] - b["f1"] for a, b in pairs))
            changes.append({
                "fixed": sum(a["em"] > b["em"] for a, b in pairs),
                "lost": sum(a["em"] < b["em"] for a, b in pairs),
                "identical_answer_text": sum(a["prediction"] == b["prediction"] for a, b in pairs),
            })
        primary = paired["comparisons"][reference]
        assert len(primary["by_seed"]) == 2 and all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(f1_deltas, primary["by_seed"]))
        lo, hi = primary["interval"]
        assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
        assert primary["passed"] == (min(f1_deltas) > 0 and lo > 0)
        contrasts[reference] = {
            "f1_difference_by_seed": f1_deltas, "f1_paired_ci95": [lo, hi], "passed": primary["passed"],
            "relative_percent": {k: 100 * (arms["content"]["mean"][k] / v - 1) for k, v in arms[reference]["mean"].items()},
            "answer_changes_by_seed": changes,
        }
    for name in ("frozen.json", "paired.json"):
        sources[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    return {"notebook_sha256": digest, "manifest": frozen["manifest"], "sources_sha256": sources, "arms": arms, "contrasts": contrasts}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    report = summarize(root / "backup/penguin/results/held_0.12_Kheld", next((root / "code/0.12").glob("0.12_Kheld *.ipynb")))
    print(json.dumps(report, ensure_ascii=False, indent=2))
