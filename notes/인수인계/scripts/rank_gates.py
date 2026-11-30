"""Read paired token-gate scores only after checking the common frozen D checkpoint."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def gate_cost_scores(mirror):
    """Pair the eight prompts across all three randomized-start rotations on the same GB10."""
    notebook = next(Path("code/0.12").glob("0.12_Kcost *.ipynb"), None)
    parent = next(Path("code/0.12").glob("0.12_Kheld *.ipynb"), None)
    if not notebook or not parent:
        return {}
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    path = mirror.parent / "penguin" / "results/cost_0.12_Kcost" / f"gb10_s0_{digest[:8]}.json"
    if not path.is_file():
        return {}
    run = json.loads(path.read_bytes())
    if (run.get("sha"), run.get("source_sha"), run.get("seed"), run.get("gpu"), run.get("architecture")) != (
        digest, hashlib.sha256(parent.read_bytes()).hexdigest(), 0,
        "GPU-19c4fd37-eca1-02a0-67ab-4d6951ec50dc", "Qwen3.5-0.8B",
    ):
        return {}
    arms = ("standard", "constant", "content")
    blocks = run.get("results", [])
    expected = [(rep, arms[(rep + i) % 3]) for rep in range(3) for i in range(3)]
    if [(b["repeat"], b["arm"]) for b in blocks] != expected:
        return {}
    prompts = [(r["id"], r["tokens"]) for r in blocks[0]["rows"]]
    if len(prompts) != 8 or len({p[0] for p in prompts}) != 8:
        return {}
    times = {}
    for block in blocks:
        if [(r["id"], r["tokens"]) for r in block["rows"]] != prompts:
            return {}
        for row in block["rows"]:
            for phase in ("prefill", "decode"):
                values = row["times_ms"][phase]
                if any(not math.isfinite(values[s]) or values[s] <= 0 for s in ("model", "layer8", "layer20")):
                    return {}
                times[block["arm"], block["repeat"], row["id"], phase] = values
    metrics = {}
    for ref, reference in (("standard", "표준 LoRA"), ("constant", "학습 상수")):
        for scope, unit in (("model", "전체"), ("layer8", "8번 층"), ("layer20", "20번 층")):
            for phase, action in (("prefill", "입력"), ("decode", "캐시 1토큰 생성")):
                ratios = [times["content", rep, q, phase][scope] / times[ref, rep, q, phase][scope]
                          for rep in range(3) for q, _ in prompts]
                label = f"{unit} {action} 시간 · {reference} 대비".replace("시간 · ", "시간, ")
                label += "(공유 GB10·8문항·3회)"
                metrics[1, label] = (1, "time_ratio", median(ratios), 1.0, 8, "문항", reference)
    return metrics


def gate_scores(mirror, d_sha):
    studies = {name: list(Path("code/0.12").glob(f"0.12_{name} *.ipynb")) for name in ("K", "E", "H")}
    if any(len(paths) != 1 for paths in studies.values()):
        return {}, []
    shas = {name: hashlib.sha256(files[0].read_bytes()).hexdigest() for name, files in studies.items()}
    folder = mirror / "results/sft_0.12_K"
    score_rows, detail = {}, []
    refs = {"constant": "학습한 상수 비율", "on": "항상 켬", "off": "항상 끔"}
    for task, label in (("hotpot", "HotpotQA"), ("twowiki", "2Wiki"), ("wikitext", "WikiText-2")):
        path = folder / f"paired_{task}_{shas['K'][:8]}.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_bytes())
        if (report.get("notebook_sha"), report.get("H"), report.get("E"), report.get("D"), report.get("fixed_seeds")) != (
                shas["K"], shas["H"], shas["E"], d_sha, [0, 1]):
            continue
        sources = report.get("sources", {})
        if len(sources) != 8:
            continue
        for seed in (0, 1):
            checkpoint = sources.get(f"on_s{seed}", {})
            for name in ("content", "constant", "on", "off"):
                src = sources.get(f"{name}_s{seed}", {})
                rel = Path(src.get("path", ""))
                if (rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != "results" or
                    not (mirror / rel).is_file() or hashlib.sha256((mirror / rel).read_bytes()).hexdigest() != src.get("sha") or
                    any(not src.get(k) or src[k] != checkpoint.get(k) for k in ("source_d", "checkpoint"))):
                    break
            else:
                continue
            break
        else:
            names = {"ppl": "PPL", "token_accuracy": "다음 토큰 정답률"} if task == "wikitext" else {"f1": "F1", "em": "EM", "bpb": "정답 bpb"}
            lines = ["", f"| 0.12_K 동적 비율 · {label} | 기준 | 기준 원점수 | 동적 비율 | 상대 차이 | 상대 변화 95% 구간 |",
                     "|---|---|---:|---:|---:|---:|"]
            for ref, reference_label in refs.items():
                comparisons = report["contrasts"]["content_vs_" + ref]
                for metric, unit in names.items():
                    record = comparisons[metric]
                    a, b = record["value"], record["reference"]
                    lower = metric in ("ppl", "bpb")
                    delta = 100 * (a / b - 1) if b else None
                    if delta is None or not math.isclose((-delta if lower else delta), record["relative_improvement_percent"], abs_tol=1e-7):
                        continue
                    n, count_unit = (261409, "토큰") if task == "wikitext" else (128, "문항")
                    if ref == "constant" or metric == "f1" and task == "hotpot" or metric == "ppl":
                        col = (3 if metric in ("f1", "em") else 5) if ref == "constant" else 4
                        title = ("" if ref == "constant" else reference_label + " 대비 ") + f"{label} {unit}"
                        score_rows[col, title] = (2, metric, a, b, n, count_unit, reference_label)
                    fmt = (lambda v: f"{100*v:.3f}%") if metric in ("f1", "em", "token_accuracy") else (lambda v: f"{v:.5f}")
                    lo, hi = record["relative_ci95"]
                    if lower:
                        lo, hi = -hi, -lo
                    cells = [fmt(b), fmt(a), f"{delta:+.2f}%", f"{lo:+.2f}~{hi:+.2f}%"]
                    lines.append(f"| {unit} | {reference_label} | " + " | ".join(x.replace("-", "−") for x in cells) + " |")
            detail.extend(lines)
    return score_rows, detail
