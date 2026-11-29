"""Paired descriptive intervals on fixed training seeds for the two held-out evaluations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rank_generalization import checked_scores

MODELS = {"square": "0.11_D", "plain": "0.11_D", "all_lora": "0.11_C"}
METRICS = {"twowiki": ("f1", "em", "bpb"), "wikitext": ("ppl", "token_accuracy")}
DRAWS = 4000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def member(mirror, evaluator, task, row, seed):
    stem = f"{row}_s{seed}_e00f3ace"
    path = mirror / "results/general_0.12_E" / f"{task}_{stem}_{evaluator[:8]}.json"
    if not path.exists():
        return None
    r = json.loads(path.read_bytes())
    assert (r["phase"], r["task"], r["row"], r["seed"], r["evaluator_sha"]) == ("eval", task, row, seed, evaluator)
    tag = MODELS[row]
    nb = next(Path("code/0.11").glob(f"{tag} *.ipynb"))
    assert sha(nb) == r["source_sha"]
    origin = mirror / f"results/sft_{tag}" / f"{stem}_{r['source_sha'][:8]}.json"
    assert sha(origin) == r["source_file_sha"]
    s = json.loads(origin.read_bytes())
    assert s["mode"] == "train" and s["steps"] == 64
    for key in ("row", "seed", "host", "gpu", "revision", "weight_sha"):
        assert s[key] == r[key]
    assert s["revision"] == r["tokenizer_revision"]
    frame, values = checked_scores(r)
    identity = tuple(r[k] for k in ("host", "gpu", "manifest", "dataset_sha", "weight_sha", "revision"))
    return r, (identity, frame), (s["order_sha"], s["total_train_tokens"]), str(path), values


def summarize(mirror, evaluator, task, reference, *, reader=member, seeds=(0, 1), reference_trained=True):
    pairs = []
    for seed in seeds:
        square = reader(mirror, evaluator, task, "square", seed)
        baseline = reader(mirror, evaluator, task, reference, seed)
        if square is None or baseline is None:
            continue
        assert square[1] == baseline[1]
        if reference_trained:
            assert square[2] == baseline[2]
        if pairs:
            assert square[1] == pairs[0][0][1]
        pairs.append((square, baseline))
    if not pairs:
        return None
    # Keep trained seeds fixed, pairing the same question or contiguous text segment in each.
    gen = np.random.default_rng(121201)
    if task == "twowiki":
        groups = 128
    else:
        spans = pairs[0][0][0]["blocks"]
        assert sum(b["count"] for b in spans) == 261409
        groups = math.ceil(len(spans) / 16)
    samples = gen.integers(0, groups, size=(DRAWS, groups))
    def estimates(r, metric):
        if task == "twowiki":
            values = np.asarray([v[metric] for v in r["items"]])
            return np.concatenate(([values.mean()], values[samples].mean(axis=1)))
        key = "nll" if metric == "ppl" else "correct"
        block = r["blocks"]
        indices = np.arange(0, len(block), 16)
        numer = np.add.reduceat([v[key] for v in block], indices)
        denom = np.add.reduceat([v["count"] for v in block], indices)
        return np.concatenate(([numer.sum()/denom.sum()], numer[samples].sum(axis=1)/denom[samples].sum(axis=1)))
    metrics = {}
    for metric in METRICS[task]:
        by_arm = [np.stack([estimates(pair[i][0], metric) for pair in pairs]) for i in (0, 1)]
        center = [a.mean(axis=0) for a in by_arm]
        if metric == "ppl":
            center = [np.exp(a) for a in center]
        relative = 100 * (center[0] / center[1] - 1)
        metrics[metric] = dict(reference=float(center[1][0]), square=float(center[0][0]),
                 relative_pct=float(relative[0]), relative_pct_ci95=np.percentile(relative[1:], [2.5, 97.5]).tolist())
    return dict(seeds=[p[0][0]["seed"] for p in pairs], units=128 if task=="twowiki" else 261409,
                sources=[[a[3], b[3]] for a,b in pairs], manifest=pairs[0][0][0]["manifest"], metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, default=Path("backup/cs103"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluator = sha(next(Path("code/0.12").glob("0.12_E *.ipynb")))
    tasks = {task:{ref:summarize(args.mirror, evaluator, task, ref) for ref in ("all_lora", "plain")} for task in METRICS}
    report = dict(evaluator_sha=evaluator, paired_resamples=DRAWS, fixed_training_seeds=True,
                  sampling="QA questions or consecutive groups of 16 WikiText windows (up to 4096 tokens); descriptive intervals",
                  tasks=tasks)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        assert all(row and row["seeds"] == [0,1] for rows in tasks.values() for row in rows.values())
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(payload)
        tmp.replace(args.output)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
