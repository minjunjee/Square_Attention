"""Attribute changes to each of the two Qwen sites with a paired four-arm contrast."""
import fcntl
import os
import time
from pathlib import Path

import numpy as np
from qwen_frozen_reports import E, H, HOST, RESULTS, TOKEN, read, save, score_arrays, sha, training

WEIGHTS = {
    "layer8": {"both": .5, "only8": .5, "only20": -.5, "neither": -.5},
    "layer20": {"both": .5, "only8": -.5, "only20": .5, "neither": -.5},
    "interaction": {"both": 1, "only8": -1, "only20": -1, "neither": 1},
}


def report(task):
    folder = RESULTS / "frozen_sites_0.12_H"
    dest = folder / f"factorial_{task}.json"
    if dest.exists():
        return True
    masks = ("neither", "only8", "only20")
    if not all((folder / f"paired_{task}_both_vs_{mask}.json").exists() for mask in masks):
        return False
    data = {}
    sources = {}
    frame = None
    for seed in (0, 1):
        orig, orig_sha, ckpt_sha = training("square", seed)
        if task == "hotpot":
            on = orig
            on_sha = orig_sha
        else:
            path = RESULTS / "general_0.12_E" / f"{task}_square_s{seed}_{TOKEN}_{E[:8]}.json"
            on = read(path)
            on_sha = sha(path)
        sources[f"both_{seed}"] = on_sha
        rows = {"both": on}
        for mask in masks:
            path = folder / f"{task}_{mask}_s{seed}_{TOKEN}_{H[:8]}.json"
            r = read(path)
            proof = read(folder / f"paired_{task}_both_vs_{mask}.json")["sources"][seed]
            assert (proof["mask_sha"], proof["adapter_sha"], proof["source_file_sha"]) == (sha(path), ckpt_sha, orig_sha)
            assert r["manifest"] == on.get("manifest", on.get("dev_manifest"))
            sources[f"{mask}_{seed}"] = proof["mask_sha"]
            rows[mask] = r
        for mask, r in rows.items():
            ids, arr = score_arrays(r, task)
            assert frame is None or ids == frame
            frame = ids
            data[seed, mask] = arr
    out = {}
    for metric in data[0, "both"]:
        n = len(data[0, "both"][metric][0])
        idx = np.random.default_rng(4108).integers(0, n, size=(4000, n))
        raw = {}
        for arm, vals in data.items():
            num, den = vals[metric]
            raw[arm] = np.r_[num.sum()/den.sum(), num[idx].sum(axis=1)/den[idx].sum(axis=1)]
        out[metric] = {}
        for label, weights in WEIGHTS.items():
            dif = np.stack([sum(c*raw[seed,mask] for mask,c in weights.items()) for seed in (0,1)])
            pooled = dif.mean(axis=0)
            if metric == "ppl":
                # A log-PPL contrast naturally reads as a percent change in perplexity.
                seed_effect = 100*np.expm1(dif[:,0])
                pooled = 100*np.expm1(pooled)
                unit = "percent_ratio"
            elif metric in ("f1","em","token_accuracy"):
                seed_effect = 100*dif[:,0]
                pooled = 100*pooled
                unit = "percentage_points"
            else:
                seed_effect = dif[:,0]
                unit = "bits_per_byte"
            out[metric][label] = dict(estimate=float(pooled[0]), each_seed=seed_effect.tolist(),
                                       ci95=np.quantile(pooled[1:],[.025,.975]).tolist(), unit=unit)
    save(dest, dict(task=task, evaluator_sha=H, seeds=[0,1], weights=WEIGHTS, sources=sources, metrics=out))
    return True


if __name__ == "__main__":
    assert os.uname().nodename == HOST and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    with (Path("/data/daehan/tmp/l09")/"frozen_h_factorial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all([report(t) for t in ("hotpot","twowiki","wikitext")]):
            time.sleep(30)
