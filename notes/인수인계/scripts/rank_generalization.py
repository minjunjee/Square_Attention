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


def pinned_results(mirror, source_versions, family="0.12_E", notebook_prefix="0.12_E", host="aiclass",
                   gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"):
    evaluators = list((Path("code") / family.split("_")[0]).glob(notebook_prefix + "*.ipynb"))
    if len(evaluators) != 1:
        return {}
    evaluator = hashlib.sha256(evaluators[0].read_bytes()).hexdigest()
    groups = defaultdict(dict)
    folder = mirror / "results" / ("general_" + family)
    for path in folder.glob("*.json"):
        if not re.fullmatch(r"(?:twowiki|wikitext)_\w+_s[01]_[0-9a-f]{8}_[0-9a-f]{8}\.json", path.name):
            continue
        r = json.loads(path.read_text())
        if (r.get("phase") != "eval" or r.get("evaluator_sha") != evaluator or
                r.get("host") != host or r.get("gpu") != gpu):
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
        if r["row"] != "zero_shot" and not src.get("order_sha"):
            continue
        entry = (data_frame, values, src["train_manifest"], src["dev_manifest"], src.get("order_sha"), src["total_train_tokens"])
        if run in groups[group] and groups[group][run] != entry:
            raise ValueError(f"Conflicting {r['task']} records for {run}")
        groups[group][run] = entry
    return groups


def matched_metrics(records, candidate, reference):
    target = {}
    for frame, rows in records.items():
        pairs = []
        count = None
        shared_frame = None
        for seed in (0, 1):
            a, b = rows.get((*candidate, seed)), rows.get((*reference, seed))
            if a and b and a[0] == b[0] and a[2:] == b[2:]:
                if shared_frame is not None and shared_frame != a[0]:
                    raise ValueError(f"Different evaluation samples across seeds for {candidate}, {frame[0]}")
                shared_frame = a[0]
                pairs.append((a[1], b[1]))
                count = len(a[0]) if frame[0] == "twowiki" else a[0][0]
        if not pairs:
            continue
        task = frame[0]
        definitions = ([(3, "2Wiki F1", "f1"), (3, "2Wiki EM", "em"), (5, "2Wiki 정답 bpb", "bpb")] if task == "twowiki"
                       else [(5, "WikiText-2 PPL", "ppl"), (5, "WikiText-2 다음 토큰 정답률", "token_accuracy")])
        for col, label, metric in definitions:
            vals = ([math.exp(mean(a["mean_nll"] for a, _ in pairs)), math.exp(mean(b["mean_nll"] for _, b in pairs))]
                    if metric == "ppl" else [mean(a[metric] for a, _ in pairs), mean(b[metric] for _, b in pairs)])
            key = (col, label)
            if key in target:
                raise ValueError(f"Multiple manifests for {candidate}, {task}, {metric}")
            target[key] = (len(pairs), metric, *vals, count, "문항" if task == "twowiki" else "토큰")
    return target


def direct_transfer_details(records):
    rows = matched_metrics(records, ("0.11_D", "square"), ("0.11_D", "plain"))
    if not rows:
        return []
    lines = ["", "| 0.11_D · 같은 변수 수·별도 학습 | 표본·시드 | 한 번 읽기 | 두 번 읽기 | 한 번 대비 |", "|---|---:|---:|---:|---:|"]
    for (_, label), (n, metric, a, b, count, unit) in sorted(rows.items()):
        fmt = (lambda x: f"{100*x:.3f}%") if metric in ("f1", "em", "token_accuracy") else (lambda x: f"{x:.5f}")
        delta = f"{100*(a/b-1):+.2f}%".replace("-", "−") if b else "—"
        lines.append(f"| {label} | {count:,}{unit}·{n}시드 | {fmt(b)} | {fmt(a)} | {delta} |")
    return lines


def general_metrics(mirror, source_versions, records=None):
    if records is None:
        records = pinned_results(mirror, source_versions)
    complete = {}
    for tag in ("0.11_C", "0.11_D"):
        paired = matched_metrics(records, (tag, "square"), ("0.11_C", "all_lora"))
        if paired:
            complete[tag + " square"] = paired
    distractor = distractor_metrics(mirror, source_versions)
    if distractor:
        complete.setdefault("0.11_D square", {}).update(distractor)
    choices = {**pilot_qwen_metrics(mirror, source_versions), **finished_task_metrics(mirror, source_versions),
               **official_qwen_metrics(mirror, source_versions)}
    if choices:
        complete.setdefault("0.11_D square", {}).update(choices)
    return complete


def distractor_metrics(mirror, source_versions):
    evaluators = list(Path("code/0.12").glob("0.12_C*.ipynb"))
    if len(evaluators) != 1:
        return {}
    evaluator = hashlib.sha256(evaluators[0].read_bytes()).hexdigest()
    folder = mirror / "results/distractor_0.12_C"
    source = folder / f"paired_e00f3ace_{evaluator[:8]}.json"
    if not source.is_file():
        return {}
    report = json.loads(source.read_text())
    if (report.get("host"), report.get("gpu"), report.get("evaluator_sha")) != ("aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition", evaluator):
        return {}
    ref = report["results"].get("all_lora", {})
    matched = {}
    for seed in (0, 1):
        arm = []
        for row, tag in (("square", "0.11_D"), ("all_lora", "0.11_C")):
            sha = next(h for h, t in source_versions.items() if t == tag)
            stem = f"{row}_s{seed}_e00f3ace_{sha[:8]}"
            path = folder / f"{stem}_a0_{evaluator[:8]}.json"
            original = mirror / "results" / f"sft_{tag}" / (stem + ".json")
            if not path.is_file() or not original.is_file():
                break
            data, clean = json.loads(path.read_text()), json.loads(original.read_text())
            if (data.get("mode") != "train" or data.get("drop_alpha") is not False or
                data.get("original_identity") != clean["identity"] or data["identity"][:8] != clean["identity"] or
                data["identity"][8] != evaluator or clean["identity"][:1] != [sha] or clean["identity"][-2:] != [row, seed]):
                break
            ids = [(i["id"], i["answer"], i["answer_bytes"]) for i in data["items"]]
            if len(ids) != 128 or ids != [(i["id"], i["answer"], i["answer_bytes"]) for i in clean["items"]]:
                break
            arm.append((ids, data["identity"][-2], {k: mean(i[k] for i in data["items"]) for k in ("f1", "em", "bpb")}))
        if len(arm) == 2 and arm[0][:2] == arm[1][:2]:
            matched[seed] = (arm[0][2], arm[1][2])
    if set(matched) != {0, 1}:
        return {}
    metrics = {}
    for col, label, key in ((3, "방해문단 HotpotQA F1", "f1"), (3, "방해문단 HotpotQA EM", "em"), (5, "방해문단 HotpotQA 정답 bpb", "bpb")):
        raw = ref.get(key, {}).get("raw", [])
        if {item["seed"] for item in raw} != set(matched):
            return {}
        for item in raw:
            a, b = matched[item["seed"]]
            if not math.isclose(item["square"], a[key]) or not math.isclose(item["reference"], b[key]):
                return {}
        metrics[(col, label)] = (2, key, mean(i["square"] for i in raw), mean(i["reference"] for i in raw), 128, "문항")
    return metrics


def finished_task_metrics(mirror, source_versions, both=False, reference_row="all_lora"):
    """Read each completed full task from the server's per-document-verified compact receipt."""
    folder = mirror / "results/qwen_mc_0.11_D/aiclass"
    path = folder / "progress.json"
    notebooks = list(Path("code/0.11").glob("0.11_Dmc*.ipynb"))
    if not path.is_file() or len(notebooks) != 1:
        return {}
    sha = hashlib.sha256(notebooks[0].read_bytes()).hexdigest()
    r = json.loads(path.read_bytes())
    if r.get("evaluator_sha") != sha or r.get("host") != "aiclass" or r.get("seeds") != [0, 1]:
        return {}
    result = {}
    for task, label, size in (("piqa", "PIQA", 1838), ("arc_easy", "ARC-Easy", 2376), ("arc_challenge", "ARC-Challenge", 1172),
                              ("hellaswag", "HellaSwag", 10042)):
        selected = {(d["row"], d["seed"]): d for d in r.get("stages", {}).get("full", []) if d["task"] == task}
        pairs = []
        corpus = None
        for seed in (0, 1):
            arms = []
            for row in ("square", reference_row):
                entry = selected.get((row, seed))
                if not entry or entry["n"] != size or entry.get("gpu") != "NVIDIA RTX PRO 6000 Blackwell Server Edition":
                    break
                if source_versions.get(entry["source_notebook_sha"]) != ("0.11_C" if row == "all_lora" else "0.11_D"):
                    break
                if entry["source"] != f"results/qwen_mc_0.11_D/aiclass/full/{row}_s{seed}__{task}.json":
                    break
                pin = folder / "poc32" / f"{row}_s{seed}__{task}.json"
                if not pin.is_file():
                    break
                known = json.loads(pin.read_bytes())
                if any(entry[k] != known[k] for k in ("gpu", "weight_sha", "order_sha", "source_notebook_sha", "checkpoint_sha256", "installed_task_files")):
                    break
                if not re.fullmatch("[0-9a-f]{64}", entry.get("items_sha256", "")):
                    break
                frame = (entry["items_sha256"], entry["installed_task_files"])
                arms.append((frame, entry["order_sha"], entry["metrics"]))
            if len(arms) == 2 and arms[0][:2] == arms[1][:2] and (corpus is None or corpus == arms[0][0]):
                corpus = arms[0][0]
                pairs.append((arms[0][2], arms[1][2]))
        if not pairs:
            continue
        representative = "acc" if task in ("piqa", "arc_easy") else "acc_norm"
        for m in (("acc", "acc_norm") if both else (representative,)):
            a, b = (mean(v[m] for v in arm) for arm in zip(*pairs))
            result[3, label + " " + m] = (len(pairs), m, a, b, size, "문항")
    return result


def official_qwen_metrics(mirror, source_versions, both=False, reference_row="all_lora"):
    path = mirror / "results/qwen_mc_0.11_D/aiclass/full/paired.json"
    notebooks = list(Path("code/0.11").glob("0.11_Dmc*.ipynb"))
    if not path.is_file() or len(notebooks) != 1:
        return {}
    report = json.loads(path.read_text())
    evaluator = hashlib.sha256(notebooks[0].read_bytes()).hexdigest()
    if (report.get("stage"), report.get("host"), report.get("gpu"), report.get("evaluator_sha")) != (
            "full", "aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition", evaluator):
        return {}
    source = report.get("source_notebooks", {})
    if {r: source_versions.get(source.get(r)) for r in ("square", "plain", "all_lora")} != {
            "square": "0.11_D", "plain": "0.11_D", "all_lora": "0.11_C"}:
        return {}
    tasks = {"piqa": ("PIQA", 1838), "arc_easy": ("ARC-Easy", 2376),
             "arc_challenge": ("ARC-Challenge", 1172), "hellaswag": ("HellaSwag", 10042)}
    result, checkpoints = {}, None
    for name, (label, count) in tasks.items():
        task = report.get("task_results", {}).get(name, {})
        ck = task.get("checkpoints", {})
        if (task.get("n") != count or not re.fullmatch("[0-9a-f]{64}", task.get("items_sha256", "")) or
            not task.get("installed_task_files") or set(ck) != {f"{r}_s{s}" for r in source for s in (0, 1)} or
            any(not re.fullmatch("[0-9a-f]{64}", h) for h in ck.values()) or
            (checkpoints is not None and checkpoints != ck)):
            return {}
        checkpoints = ck
        # The official paired artifact checks item ids, harness sources and both adapter seeds before publishing.
        representative = "acc" if name in ("piqa", "arc_easy") else "acc_norm"
        for metric in (("acc", "acc_norm") if both else (representative,)):
            d = task.get("comparisons", {}).get(reference_row + "_" + metric)
            if (not d or len(d["per_seed"]) != 2 or not 0 <= d["square"] <= 1 or not 0 <= d["reference"] <= 1 or
                not math.isclose(d["square"] - d["reference"], d["delta"], abs_tol=1e-10)):
                return {}
            result[(3, label + " " + metric)] = (2, metric, d["square"], d["reference"], count, "문항")
    return result


def pilot_qwen_metrics(mirror, source_versions, both=False):
    folder = mirror / "results/qwen_mc_0.11_D/aiclass/poc32"
    notebooks = list(Path("code/0.11").glob("0.11_Dmc*.ipynb"))
    if not folder.is_dir() or len(notebooks) != 1:
        return {}
    evaluator = hashlib.sha256(notebooks[0].read_bytes()).hexdigest()
    group_fields = ("host", "gpu", "revision", "weight_sha", "train_manifest", "dev_manifest",
                    "split", "harness", "task_version", "num_fewshot", "max_context", "selection",
                    "items_sha256", "installed_task_files")
    result = {}
    for task, label in (("piqa", "PIQA"), ("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge"), ("hellaswag", "HellaSwag")):
        frames, paired = [], []
        for seed in (0, 1):
            arms = []
            for row, tag in (("square", "0.11_D"), ("all_lora", "0.11_C")):
                path = folder / f"{row}_s{seed}__{task}.json"
                if not path.is_file():
                    break
                r = json.loads(path.read_text())
                if (r.get("mode"), r.get("probe"), r.get("host"), r.get("gpu"), r.get("evaluator_sha"), r.get("n"),
                    r.get("task"), r.get("row"), r.get("seed"), r.get("source_tag"), source_versions.get(r.get("source_notebook_sha"))) != (
                    "poc32", False, "aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition", evaluator, 32, task, row, seed, tag, tag):
                    break
                training = mirror / "results" / f"sft_{tag}" / f"{row}_s{seed}_e00f3ace_{r['source_notebook_sha'][:8]}.json"
                if not training.is_file():
                    break
                trained = json.loads(training.read_text())
                if (any(r[k] != trained[k] for k in (*group_fields[:6], "order_sha")) or
                    not r.get("installed_task_files") or not re.fullmatch("[0-9a-f]{64}", r.get("checkpoint_sha256", ""))):
                    break
                samples = r.get("samples", [])
                items = [[s[k] for k in ("doc_id", "doc_hash", "prompt_hash", "target_hash")] for s in samples]
                if (len(items) != 32 or len({x[0] for x in items}) != 32 or items != r.get("items") or
                    hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest() != r["items_sha256"]):
                    break
                scores = {metric: mean(s[metric] for s in samples) for metric in ("acc", "acc_norm")}
                if any(not math.isclose(v, r["metrics"][k]) for k, v in scores.items()):
                    break
                arms.append((tuple(r[k] for k in group_fields), r["order_sha"], scores))
            if len(arms) == 2 and arms[0][:2] == arms[1][:2]:
                frames.append(arms[0][0])
                paired.append((arms[0][2], arms[1][2]))
        if len(paired) != 2 or frames[0] != frames[1]:
            continue
        primary = "acc" if task in ("piqa", "arc_easy") else "acc_norm"
        for metric in (("acc", "acc_norm") if both else (primary,)):
            result[(3, label + " 예비 " + metric)] = (
                len(paired), metric, mean(a[metric] for a, _ in paired), mean(b[metric] for _, b in paired), 32, "문항")
    return result


def choice_details(mirror, source_versions):
    lines = []
    def full(reference):
        return {**finished_task_metrics(mirror, source_versions, both=True, reference_row=reference),
                **official_qwen_metrics(mirror, source_versions, both=True, reference_row=reference)}

    for title, reference, scores in (("공식 객관식", "표준 LoRA", full("all_lora")),
                                     ("공식 객관식 1회 대비", "별도 학습 1회", full("plain")),
                                     ("객관식 예비 32문항", "표준 LoRA", pilot_qwen_metrics(mirror, source_versions, both=True))):
        if not scores:
            continue
        lines.extend(["", f"| 0.11_D {title} | {reference} | Square | 상대 차이 |", "|---|---:|---:|---:|"])
        for (_, name), (n, _, a, b, count, _) in scores.items():
            delta = f"{100*(a/b-1):+.2f}%".replace("-", "−") if b else "—"
            lines.append(f"| {name} · {count:,}문항·{n}시드 | {100*b:.2f}% | {100*a:.2f}% | {delta} |")
    return lines


def update_general_cells(cells, metrics):
    for (col, label), (n, metric, value, baseline, *size) in metrics.items():
        parts = cells[col].split(" / ")
        index = next((i for i, x in enumerate(parts) if len(fields := x.split(" · ")) > 1 and fields[1].split("(")[0].strip() == label), len(parts))
        if index == len(parts) and metric in ("acc", "acc_norm") and "예비" not in label:
            pending = "— · " + label.rsplit(" ", 1)[0]
            index = next((i for i, x in enumerate(parts) if x in (pending, pending + "(전체)")), len(parts))
        old = re.search(r"\((?:[^()]*·)?(\d+)시드\)", parts[index]) if index < len(parts) else None
        if old and int(old[1]) > n:
            continue
        display = (lambda x: f"{100*x:.2f}%") if metric in ("f1", "em", "token_accuracy", "acc", "acc_norm") else (lambda x: f"{x:.2f}" if metric == "ppl" else f"{x:.5f}")
        delta = f" ({100*(value/baseline-1):+.2f}%)".replace("-", "−") if baseline else ""
        span = f"{size[0]:,}{size[1]}·" if size else ""
        ref_name = size[2] if len(size) > 2 else "표준 LoRA"
        if metric == "time_ratio":
            placeholder = "— · 전체 시간" if label.startswith("전체 ") else "— · 층 시간"
            parts = [part for part in parts if part != placeholder]
            index = next((i for i, part in enumerate(parts) if re.search(r" · "+re.escape(label)+r"(?: \([+−-][\d.]+%\))? · ", part)), len(parts))
            parts[index:index + 1] = [f"{value/baseline:.3f}× · {label}{delta} · {ref_name} 1.000×"]
        else:
            parts[index:index + 1] = [f"{display(value)} · {label}({span}{n}시드){delta} · {ref_name} {display(baseline)}"]
        cells[col] = " / ".join(parts)


def interim_public_recall(mirror, source_versions, evaluator):
    folder = mirror / "results/public_recall_0.12_J"
    results = {}
    for row in ("all_lora", "plain", "square"):
        for seed in (0, 1):
            filename = f"{row}_s{seed}_e00f3ace_{evaluator[:8]}.json"
            path = folder / filename
            if not path.is_file():
                continue
            d = json.loads(path.read_bytes())
            source = d.get("source_sha", "")
            tag = source_versions.get(source)
            if tag != ("0.11_C" if row == "all_lora" else "0.11_D"):
                continue
            training = mirror / "results" / f"sft_{tag}" / f"{row}_s{seed}_e00f3ace_{source[:8]}.json"
            if not training.is_file():
                continue
            raw = training.read_bytes()
            fit = json.loads(raw)
            if (d.get("phase"), d.get("evaluator_sha"), d.get("row"), d.get("seed"), d.get("host"), d.get("gpu"),
                d.get("source_file_sha"), d.get("count"), d.get("weight_sha")) != (
                "eval", evaluator, row, seed, "aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                hashlib.sha256(raw).hexdigest(), 512, fit.get("weight_sha")):
                continue
            if len(set(d.get("bank", []))) != 64 or len(d.get("items", [])) != 512 or not re.fullmatch("[0-9a-f]{64}", d.get("adapter_sha", "")):
                continue
            rows = sorted((v for v in d["items"] if v["size"] == 64 and v["hops"] == 2), key=lambda v: (v["graph"], v["variant"]))
            if [(v["graph"], v["variant"]) for v in rows] != [(g, i) for g in range(64) for i in (0, 1)]:
                continue
            if any(a["target"] == b["target"] for a, b in zip(rows[::2], rows[1::2])) or any(
                    v["target"] not in d["bank"] or v["closed_correct"] != (v["closed_guess"] == v["target"]) for v in rows):
                continue
            frame = (d["manifest"], d["bank"], [(v["id"], v["target"]) for v in d["items"]], fit["order_sha"],
                     fit["train_manifest"], fit["dev_manifest"], fit["total_train_tokens"], fit["weight_sha"])
            results[row, seed] = (frame, {"64선택 정답률": mean(v["closed_correct"] for v in rows),
                  "원문·교환문 모두 정답률": mean(a["closed_correct"] and b["closed_correct"] for a, b in zip(rows[::2], rows[1::2]))})
    metrics = {}
    for row, reference in (("all_lora", "표준 LoRA"), ("plain", "별도 학습 1회")):
        pairs = []
        for seed in (0, 1):
            a, b = results.get(("square", seed)), results.get((row, seed))
            if a and b and a[0] == b[0]:
                pairs.append((a[1], b[1]))
        if not pairs:
            continue
        for name in ("64선택 정답률", "원문·교환문 모두 정답률"):
            if row == "plain" and name != "64선택 정답률":
                continue
            a, b = (mean(v[name] for v in arm) for arm in zip(*pairs))
            label = "두 단계 문맥 회상 " + name + (" 1회 대비" if row == "plain" else "")
            metrics[2, label] = (len(pairs), "acc", a, b, 64, "그래프", reference)
    return metrics


def public_recall(mirror, source_versions):
    folder = mirror / "results/public_recall_0.12_J"
    path = folder / "paired.json"
    notebooks = list(Path("code/0.12").glob("0.12_J*.ipynb"))
    if len(notebooks) != 1:
        return {}, []
    sha = hashlib.sha256(notebooks[0].read_bytes()).hexdigest()
    if not path.is_file():
        return interim_public_recall(mirror, source_versions, sha), []
    report = json.loads(path.read_bytes())
    sources = report.get("sources", {})
    if report.get("evaluator_sha") != sha or report.get("seeds") != [0, 1] or len(sources) != 6:
        return {}, []
    for seed in (0, 1):
        order = set()
        for row in ("all_lora", "plain", "square"):
            key = f"{row}_s{seed}"
            src = sources.get(key, {})
            raw = folder / f"{key}_e00f3ace_{sha[:8]}.json"
            if not raw.is_file() or hashlib.sha256(data := raw.read_bytes()).hexdigest() != src.get("sha"):
                return {}, []
            r = json.loads(data)
            if (r.get("phase"), r.get("row"), r.get("seed"), r.get("host"), r.get("gpu"), r.get("evaluator_sha"),
                r.get("manifest"), r.get("adapter_sha"), r.get("count"), source_versions.get(r.get("source_sha"))) != (
                "eval", row, seed, "aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition", sha,
                report.get("manifest"), src.get("adapter_sha"), 512, "0.11_C" if row == "all_lora" else "0.11_D"):
                return {}, []
            if not re.fullmatch("[0-9a-f]{64}", src.get("adapter_sha", "")) or not re.fullmatch("[0-9a-f]{64}", src.get("order", "")):
                return {}, []
            order.add(src["order"])
        if len(order) != 1:
            return {}, []
    metrics = report["scores"]["size64_hop2"]
    cells, details = {}, []
    names = {"closed_correct": "64선택 정답률", "both_correct": "원문·교환문 모두 정답률", "open_correct": "전체 어휘 정답률",
             "rank": "정답 평균 순위", "nll": "정답 NLL"}
    for row, ref in (("all_lora", "표준 LoRA"), ("plain", "별도 학습 1회")):
        details.extend(["", f"| 0.11_D 공개 Qwen 문맥 회상 · {ref} 대비 | 기준 | Square | 상대 차이 | 절대 차이 95% 구간 |",
                        "|---|---:|---:|---:|---:|"])
        for metric, name in names.items():
            r = metrics[row][metric]
            a, b = r["left"], r["right"]
            if (not math.isclose(a-b, r["delta"], abs_tol=1e-10) or len(r["each_seed"]) != 2 or
                not math.isclose(mean(r["each_seed"]), r["delta"], abs_tol=1e-10)):
                return {}, []
            rate = metric in ("closed_correct", "both_correct", "open_correct")
            fmt = (lambda v: f"{100*v:.2f}%") if rate else (lambda v: f"{v:.4f}")
            lo, hi = r["ci95"]
            interval = (f"{100*lo:+.2f}~{100*hi:+.2f}%p" if rate else f"{lo:+.4f}~{hi:+.4f}").replace("-", "−")
            delta = f"{(a/b-1)*100:+.2f}%".replace("-", "−") if b else "—"
            details.append(f"| {name} | {fmt(b)} | {fmt(a)} | {delta} | {interval} |")
            if row == "all_lora" and metric in ("closed_correct", "both_correct") or row == "plain" and metric == "closed_correct":
                label = "두 단계 문맥 회상 " + name + (" · 1회 대비" if row == "plain" else "")
                cells[(2, label.replace(" · ", " "))] = (2, "acc", a, b, 64, "그래프", ref)
    return cells, details
