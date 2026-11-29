"""Join completed language and QA evaluations to their own SFT checkpoints."""

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


def checked_scores(record):
    if record["task"] == "twowiki":
        items = record.get("items", [])
        if record.get("count") != 128 or len(items) != 128 or len({i["id"] for i in items}) != 128:
            return None
        values = {k: mean(i[k] for i in items) for k in ("em", "f1", "bpb")}
        frame = tuple((i["id"], i["answer"], i["answer_bytes"]) for i in items)
    else:
        blocks = record.get("blocks", [])
        if record.get("context") != 512 or record.get("stride") != 256 or not record.get("tokens"):
            return None
        first = 1
        for b in blocks:
            if b["first"] != first or b["end"] - b["first"] != b["count"] or not 0 < b["count"] <= 256:
                return None
            first = b["end"]
        total = record["tokens"]
        if first - 1 != total:
            return None
        nll = sum(b["nll"] for b in blocks) / total
        values = {"mean_nll": nll, "ppl": math.exp(nll), "token_accuracy": sum(b["correct"] for b in blocks) / total}
        frame = (total, record.get("wikitext_revision"), record.get("context"), record.get("stride"))
    if any(not math.isclose(v, record[k], rel_tol=1e-7, abs_tol=1e-9) for k, v in values.items()):
        return None
    return frame, values


def pinned_results(mirror, source_versions):
    evaluators = list(Path("code/0.12").glob("0.12_E*.ipynb"))
    if len(evaluators) != 1:
        return {}
    evaluator = hashlib.sha256(evaluators[0].read_bytes()).hexdigest()
    groups = defaultdict(dict)
    folder = mirror / "results/general_0.12_E"
    for path in folder.glob("*.json"):
        if not re.fullmatch(r"(?:twowiki|wikitext)_\w+_s[01]_[0-9a-f]{8}_[0-9a-f]{8}\.json", path.name):
            continue
        r = json.loads(path.read_text())
        if (r.get("phase") != "eval" or r.get("evaluator_sha") != evaluator or
                r.get("host") != "aiclass" or r.get("gpu") != "NVIDIA RTX PRO 6000 Blackwell Server Edition"):
            continue
        tag = source_versions.get(r.get("source_sha"))
        if not tag:
            continue
        gpu_token = hashlib.sha256(f'{r["host"]}/{r["gpu"]}'.encode()).hexdigest()[:8]
        name = f'{r["row"]}_s{r["seed"]}_{gpu_token}_{r["source_sha"][:8]}.json'
        training = mirror / "results" / f"sft_{tag}" / name
        if not training.is_file():
            continue
        raw = training.read_bytes()
        if hashlib.sha256(raw).hexdigest() != r.get("source_file_sha"):
            continue
        src = json.loads(raw)
        if (src.get("mode") != "train" or src.get("notebook_sha") != r["source_sha"]
                or src.get("revision") != r.get("tokenizer_revision") or
                any(src.get(k) != r.get(k) for k in ("host", "gpu", "revision", "weight_sha", "row", "seed"))):
            continue
        checked = checked_scores(r)
        if checked is None:
            continue
        data_frame, values = checked
        group = tuple(r[k] for k in ("task", "evaluator_sha", "host", "gpu", "manifest", "dataset_sha", "weight_sha", "tokenizer_revision"))
        run = (tag, r["row"], r["seed"])
        entry = (data_frame, values, src.get("order_sha"), src.get("total_train_tokens"))
        if run in groups[group] and groups[group][run] != entry:
            raise ValueError(f"Conflicting {r['task']} records for {run}")
        groups[group][run] = entry
    return groups


def general_metrics(mirror, source_versions):
    complete = {}
    for frame, rows in pinned_results(mirror, source_versions).items():
        for tag in ("0.11_C", "0.11_D"):
            pairs = []
            for seed in (0, 1):
                a, b = rows.get((tag, "square", seed)), rows.get(("0.11_C", "all_lora", seed))
                if a and b and a[0] == b[0] and a[2:] == b[2:]:
                    pairs.append((a[1], b[1]))
            if not pairs:
                continue
            task = frame[0]
            definitions = ([(3, "2Wiki F1", "f1"), (3, "2Wiki EM", "em"), (5, "2Wiki 정답 bpb", "bpb")] if task == "twowiki"
                           else [(5, "WikiText-2 PPL", "ppl"), (5, "WikiText-2 다음 토큰 정답률", "token_accuracy")])
            target = complete.setdefault(tag + " square", {})
            for col, label, metric in definitions:
                vals = ([math.exp(mean(a["mean_nll"] for a, _ in pairs)), math.exp(mean(b["mean_nll"] for _, b in pairs))]
                        if metric == "ppl" else [mean(a[metric] for a, _ in pairs), mean(b[metric] for _, b in pairs)])
                key = (col, label)
                if key in target:
                    raise ValueError(f"Multiple manifests for {tag}, {task}, {metric}")
                target[key] = (len(pairs), metric, *vals)
    return complete


def update_general_cells(cells, metrics):
    for (col, label), (n, metric, value, baseline) in metrics.items():
        parts = cells[col].split(" / ")
        index = next((i for i, x in enumerate(parts) if " · " + label in x), len(parts))
        old = re.search(r"\((\d+)시드\)", parts[index]) if index < len(parts) else None
        if old and int(old[1]) > n:
            continue
        display = (lambda x: f"{100*x:.2f}%") if metric in ("f1", "em", "token_accuracy", "acc_norm") else (lambda x: f"{x:.2f}" if metric == "ppl" else f"{x:.5f}")
        delta = f" ({100*(value/baseline-1):+.2f}%)".replace("-", "−") if baseline else ""
        parts[index:index + 1] = [f"{display(value)} · {label}({n}시드){delta} · 표준 LoRA {display(baseline)}"]
        cells[col] = " / ".join(parts)
