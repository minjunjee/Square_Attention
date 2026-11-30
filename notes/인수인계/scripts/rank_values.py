"""Read matched Qwen value-residual comparisons without transferring another row's scores."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from rank_generalization import checked_scores


def value_metrics(mirror, c_sha, d_sha):
    notebooks = list(Path("code/0.12").glob("0.12_I*.ipynb"))
    general = list(Path("code/0.12").glob("0.12_E*.ipynb"))
    if len(notebooks) != 1 or len(general) != 1:
        return {}
    i_sha = hashlib.sha256(notebooks[0].read_bytes()).hexdigest()
    e_sha = hashlib.sha256(general[0].read_bytes()).hexdigest()
    rows = {"early_two": ("0.12_I", i_sha), "self_two": ("0.12_I", i_sha), "early_one": ("0.12_I", i_sha),
            "square": ("0.11_D", d_sha), "all_lora": ("0.11_C", c_sha)}
    saved = {row: {} for row in rows}
    home = mirror / "results"
    for row, (tag, sha) in rows.items():
        for seed in (0, 1):
            source = home / f"sft_{tag}" / f"{row}_s{seed}_e00f3ace_{sha[:8]}.json"
            if not source.is_file():
                continue
            original = source.read_bytes()
            rec = json.loads(original)
            if (rec.get("tag"), rec.get("row"), rec.get("seed"), rec.get("mode"), rec.get("notebook_sha"),
                rec.get("host"), rec.get("gpu"), rec.get("steps")) != (
                tag, row, seed, "train", sha, "aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition", 64):
                continue
            if tag == "0.12_I" and rec.get("source_D") != d_sha:
                continue
            frame = tuple(rec[k] for k in ("revision", "weight_sha", "train_manifest", "dev_manifest", "order_sha", "total_train_tokens"))
            checked = checked_scores(dict(rec, task="twowiki", count=len(rec["items"])))
            if checked:
                ids, scores = checked
                saved[row]["HotpotQA", seed] = (frame, ids, scores)
            family, ev = ("0.12_I", i_sha) if tag == "0.12_I" else ("0.12_E", e_sha)
            for task, title in (("twowiki", "2Wiki"), ("wikitext", "WikiText-2")):
                path = home / f"general_{family}" / f"{task}_{row}_s{seed}_e00f3ace_{ev[:8]}.json"
                if not path.is_file():
                    continue
                r = json.loads(path.read_bytes())
                if r.get("phase") != "eval" or r.get("evaluator_sha") != ev or r.get("source_sha") != sha or r.get("task") != task:
                    continue
                if (r.get("source_file_sha") != hashlib.sha256(original).hexdigest() or any(
                    r.get(k) != rec[k] for k in ("row", "seed", "host", "gpu", "revision", "weight_sha"))):
                    continue
                checked = checked_scores(r)
                if checked:
                    ids, scores = checked
                    saved[row][title, seed] = ((*frame, r["manifest"], r["dataset_sha"], r["tokenizer_revision"]), ids, scores)
    comparisons = [("all_lora", "표준 LoRA", ""), ("self_two", "현재 층 값·2회", "같은 2회 현재 층 대비 "),
                   ("early_one", "첫 층 값·1회", "같은 첫 층 값 1회 대비 "), ("square", "0.11_D 두 번 읽기", "기존 두 번 읽기 대비 ")]
    out = {}
    for ref, desc, prefix in comparisons:
        for task in ("HotpotQA", "2Wiki", "WikiText-2"):
            pairs = []
            sample = None
            for seed in (0, 1):
                a = saved["early_two"].get((task, seed))
                b = saved[ref].get((task, seed))
                if a and b and a[:2] == b[:2] and (sample is None or sample == a[1]):
                    sample = a[1]
                    pairs.append((a[2], b[2]))
            if not pairs:
                continue
            choices = (("ppl", "PPL"), ("token_accuracy", "다음 토큰 정답률")) if task == "WikiText-2" else (
                ("f1", "F1"), ("em", "EM"), ("bpb", "정답 bpb"))
            for m, short in choices:
                if ref != "all_lora" and (m not in ("f1", "ppl", "bpb") or task != "HotpotQA" and ref != "self_two"):
                    continue
                a, b = (math.exp(mean(v["mean_nll"] for v in arm)) if m == "ppl" else mean(v[m] for v in arm)
                        for arm in zip(*pairs))
                column = (3 if m in ("f1", "em") else 5) if ref == "all_lora" else 4
                count, unit = (sample[0], "토큰") if task == "WikiText-2" else (len(sample), "문항")
                out[column, f"{prefix}{task} {short}"] = (len(pairs), m, a, b, count, unit, desc)
    return out
