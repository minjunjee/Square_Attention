"""Graph-paired validation of direct reads from frozen shared lexical memories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SHA = "aad0f8358b008f1ed0b8ebfdb28a9f59bacea9e5a6f943a39ffcfaeb22accfa0"
MODEL = "73caef29aea72f888479f50ea207e8d35ef82907fac4d841818985aeed98fbca"
ITEMS = "9fe24aa0930db13906c8cfa1dd6fe7dd3dd4166a43c9059b9910063e6bccbedc"
CHECKPOINTS = ("e2eb49d548442c26c4654a204caa6a8a2db032bdaf312ba1f42a4875791248d3",
               "1cbb76ec820ba31e0c533e5d44492de94845e3c4d36ee4e5af8a46a295f2cb8a")
SEEDS = (0, 1)


def sources(folder):
    docs = []
    hashes = {}
    for seed in SEEDS:
        path = folder / f"memory_two_s{seed}_1ded13fd_{SHA[:8]}.json"
        raw = path.read_bytes()
        r = json.loads(raw)
        assert (r["phase"], r["host"], r["gpu"], r["evaluator_sha"], r["notebook_sha"], r["manifest"],
                r["row"], r["seed"], r["checkpoint"], r["count"]) == (
                "eval", "penguin", "NVIDIA GB10", SHA, MODEL, ITEMS, "two", seed, CHECKPOINTS[seed], 256)
        assert len(r["bank"]) == len(set(r["bank"])) == 128
        rows = {(x["size"],x["graph"],x["variant"]): x for x in r["rows"]}
        assert len(rows) == 256
        if seed:
            assert set(rows) == set(docs[0])
            for key, row in rows.items():
                assert all(row[f]==docs[0][key][f] for f in ("id", "bridge", "alternative", "target", "bpe"))
        docs.append(rows)
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
    return docs, hashes


def statistics(values):
    # Resample the same graph indices across the fixed two seeds and both graph variants.
    x = np.asarray(values, dtype=float)
    assert x.ndim == 2 and x.shape[0] == 2
    draws = np.random.default_rng(876).integers(0, x.shape[1], (3000, x.shape[1]))
    sampled = x[:, draws].mean(axis=(0, 2))
    return {"mean": x.mean().item(), "seed_means": x.mean(1).tolist(),
            "ci95": np.quantile(sampled, [.025, .975]).tolist(), "graphs": x.shape[1]}


def graph_vector(rows, size, name):
    values = []
    for g in range(64):
        a, b = [rows[size,g,v] for v in (0,1)]
        assert a["bridge"] == b["bridge"] and a["target"] == b["alternative"] and a["target"] != b["target"]
        counts = {}
        for r in (a, b):
            x = r["measures"][name]
            one, two, rotated = x["top"]
            record = dict(one_is_bridge=one==r["bridge"], two_is_end=two==r["target"],
                          one_is_end=one==r["target"], rotated_is_end=rotated==r["target"],
                          true_above_swapped=x["margin_true_minus_swapped"]>0,
                          endpoint_margin=x["endpoint_margin"], swap_margin=x["margin_true_minus_swapped"])
            for k, v in record.items():
                counts.setdefault(k, []).append(v)
        metrics = {k: sum(v)/2 for k,v in counts.items()}
        metrics["both_endpoints"] = int(all(counts["two_is_end"]))
        metrics["all_four"] = int(all(counts["two_is_end"]) and all(counts["one_is_bridge"]))
        metrics["swap_pair"] = int(all(counts["true_above_swapped"]))
        values.append(metrics)
    return {key: [r[key] for r in values] for key in values[0]}


def compute(docs, hashes):
    by_size = {}
    for size in (16, 64):
        names = sorted(docs[0][size,0,0]["measures"])
        vectors = {}
        for name in names:
            x = [graph_vector(rows, size, name) for rows in docs]
            vectors[name] = {key: np.asarray([t[key] for t in x]) for key in x[0]}
        measured = {name: {k: statistics(v) for k,v in metrics.items()} for name,metrics in vectors.items()}
        contrasts = {}
        for layer in (8, 20):
            name = f"learned_{layer}"
            for ref in ("empty", f"unrelated_{layer}", f"swapped_{layer}", "oracle"):
                contrasts[f"{name}_minus_{ref}"] = {
                    m: statistics(measured_values - vectors[ref][m])
                    for m, measured_values in vectors[name].items()}
            contrasts[f"two_minus_one_in_{name}"] = statistics(vectors[name]["two_is_end"] - vectors[name]["one_is_end"])
        split = {}
        for role, pos in (("start",0), ("middle",1), ("end",2)):
            for pieces in (1,2,3):
                keys=[(size,g,v) for g in range(64) for v in (0,1)
                      if min(docs[0][size,g,v]["bpe"][pos],3)==pieces]
                if not keys:continue
                result={}
                for name in ("learned_8","learned_20","oracle","empty"):
                    scores = [[doc[key]["measures"][name]["top"][1]==doc[key]["target"] for key in keys] for doc in docs]
                    result[name]=np.mean(scores,1).tolist()
                split[f"{role}_{pieces}{'_plus' if pieces==3 else ''}"] = {
                    "questions_per_seed":len(keys), "distinct_graphs":len({g for _,g,v in keys}),
                    "two_is_endpoint_by_seed": result}
        by_size[str(size)] = {"measured":measured, "paired_differences":contrasts, "fragment_groups":split}
    return {"evaluator_sha":SHA, "model_sha":MODEL, "J":ITEMS, "inputs":hashes,
            "op":"same frozen cs103 two-read checkpoints evaluated on GB10; joint bank of 64 intermediate and 64 endpoint tokens; prefixes contain facts only. All conditions receive the same clean start token. Source oracle is an upper comparator on the learned lexical axes, not native Qwen model performance.",
            "bootstrap":"3000, fixed training seeds, shared graph indices across original/endpoint substitution; fragmentation is a descriptive stratification, numbers of questions differ.",
            "by_size":by_size}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=compute(*sources(args.input))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.output)
