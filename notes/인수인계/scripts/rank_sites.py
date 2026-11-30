"""Verify the frozen 0.11_D checkpoints against their own unchanged-weight control."""

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from rank_generalization import checked_scores


def frozen_site_metrics(mirror, source_sha):
    bases = list(Path("code/0.12").glob("0.12_E*.ipynb"))
    evaluators = list(Path("code/0.12").glob("0.12_H*.ipynb"))
    if len(bases) != 1 or len(evaluators) != 1:
        return {}
    sha = hashlib.sha256(evaluators[0].read_bytes()).hexdigest()
    base_sha = hashlib.sha256(bases[0].read_bytes()).hexdigest()
    by_mask = {}
    home = mirror / "results"
    keys = {"hotpot": ("HotpotQA", ("f1", "em", "bpb")), "twowiki": ("2Wiki", ("f1", "em", "bpb")),
            "wikitext": ("WikiText-2", ("ppl", "token_accuracy"))}
    for mask in ("neither", "only8", "only20"):
        scores = {}
        for task, (label, metrics) in keys.items():
            pairs = []
            frame = None
            for seed in (0, 1):
                stem = f"square_s{seed}_e00f3ace_{source_sha[:8]}"
                source = home / "sft_0.11_D" / (stem + ".json")
                path = home / "frozen_sites_0.12_H" / f"{task}_{mask}_s{seed}_e00f3ace_{sha[:8]}.json"
                anchor = home / "qwen_mc_0.11_D/aiclass/poc32" / f"square_s{seed}__piqa.json"
                if not all(f.is_file() for f in (source, path, anchor)):
                    continue
                raw = source.read_bytes()
                fit, modified, pin = json.loads(raw), json.loads(path.read_text()), json.loads(anchor.read_text())
                if (fit.get("steps") != 64 or fit.get("mode") != "train" or fit.get("identity", [])[-2:] != ["square", seed] or
                    fit.get("notebook_sha") != source_sha or modified.get("phase") != "eval" or
                    (modified.get("task"), modified.get("mask"), modified.get("seed"), modified.get("evaluator_sha")) != (task, mask, seed, sha) or
                    modified.get("source_file_sha") != hashlib.sha256(raw).hexdigest() or modified.get("source_sha") != source_sha or
                    any(modified.get(k) != fit.get(k) or pin.get(k) != fit.get(k) for k in ("host", "gpu", "weight_sha")) or
                    modified.get("host") != "aiclass" or modified.get("gpu") != "NVIDIA RTX PRO 6000 Blackwell Server Edition" or
                    pin.get("source_notebook_sha") != source_sha or pin.get("seed") != seed or pin.get("row") != "square" or
                    not re.fullmatch("[0-9a-f]{64}", str(modified.get("adapter_sha", ""))) or modified["adapter_sha"] != pin.get("checkpoint_sha256")):
                    continue
                if task == "hotpot":
                    if modified["manifest"] != fit["dev_manifest"]:
                        continue
                    reference = dict(fit, task="twowiki", count=len(fit["items"]))
                    reduced = dict(modified, task="twowiki")
                else:
                    original = home / "general_0.12_E" / f"{task}_square_s{seed}_e00f3ace_{base_sha[:8]}.json"
                    if not original.is_file():
                        continue
                    reference = json.loads(original.read_text())
                    if (reference.get("phase") != "eval" or reference.get("evaluator_sha") != base_sha or
                        reference.get("row") != "square" or reference.get("seed") != seed or reference.get("task") != task or
                        any(reference.get(k) != modified.get(k) for k in ("manifest", "weight_sha", "source_sha", "source_file_sha", "host", "gpu"))):
                        continue
                    reduced = dict(modified)
                    if task == "wikitext":
                        # The pinned H evaluator imports E's tokenization and scoring windows.
                        reduced.update({k: reference[k] for k in ("context", "stride", "wikitext_revision")})
                full, partial = checked_scores(reference), checked_scores(reduced)
                if full is None or partial is None or full[0] != partial[0] or (frame is not None and full[0] != frame):
                    continue
                frame = full[0]
                pairs.append((full[1], partial[1]))
            if not pairs:
                continue
            for m in metrics:
                a, b = (math.exp(mean(side["mean_nll"] for side in arm)) if m == "ppl"
                        else mean(side[m] for side in arm) for arm in zip(*pairs))
                name = {"f1": "F1", "em": "EM", "bpb": "정답 bpb", "ppl": "PPL", "token_accuracy": "다음 토큰 정답률"}[m]
                size, unit = (frame[0], "토큰") if task == "wikitext" else (len(frame), "문항")
                scores[f"{label} {name}"] = (len(pairs), m, a, b, size, unit)
        if scores:
            by_mask[mask] = scores
    return by_mask


def frozen_site_details(by_mask, mirror=None):
    lines = []
    masks = {"neither": "두 층 끔", "only8": "8번만 켬", "only20": "20번만 켬"}
    for mask, scores in by_mask.items():
        reference = masks[mask]
        lines.extend(["", f"| 0.11_D 같은 가중치 · {reference} → 모두 켬 | 표본·시드 | {reference} | 모두 켬 | 상대 차이 | 절대 차이 95% 구간 |",
                      "|---|---:|---:|---:|---:|---:|"])
        intervals = {}
        if mirror:
            for task, title in (("hotpot", "HotpotQA"), ("twowiki", "2Wiki"), ("wikitext", "WikiText-2")):
                folder = mirror / "results/frozen_sites_0.12_H"
                paired = folder / f"paired_{task}_both_vs_{mask}.json"
                if not paired.is_file():
                    continue
                rpt = json.loads(paired.read_bytes())
                if (rpt.get("left"), rpt.get("right"), rpt.get("task"), rpt.get("seeds")) != ("both", mask, task, [0, 1]):
                    continue
                verified = []
                for src in rpt.get("sources", []):
                    raw = folder / f"{task}_{mask}_s{src['seed']}_e00f3ace_{rpt['evaluator_sha'][:8]}.json"
                    if raw.is_file() and hashlib.sha256(raw.read_bytes()).hexdigest() == src.get("mask_sha"):
                        verified.append(src["seed"])
                if sorted(verified) == [0, 1]:
                    intervals[title] = rpt["scores"]
        for label, (n, metric, a, b, count, unit) in scores.items():
            fmt = (lambda x: f"{100*x:.3f}%") if metric in ("f1", "em", "token_accuracy") else (lambda x: f"{x:.5f}")
            delta = f"{100*(a/b-1):+.2f}%".replace("-", "−") if b else "—"
            paired = intervals.get(label.split()[0], {}).get(metric)
            ci = "—"
            if paired and n == 2 and math.isclose(paired["left"], a, abs_tol=1e-9) and math.isclose(paired["right"], b, abs_tol=1e-9):
                scale, suffix = (100, "%p") if metric in ("f1", "em", "token_accuracy") else (1, "")
                lo, hi = paired["ci95"]
                ci = f"{scale*lo:+.4f}~{scale*hi:+.4f}{suffix}".replace("-", "−")
            lines.append(f"| {label} | {count:,}{unit}·{n}시드 | {fmt(b)} | {fmt(a)} | {delta} | {ci} |")
    return lines


def qwen_timing(mirror, source_versions):
    """Use the comparable four real training prompts and six orders, keeping sharing explicit."""
    from statistics import median
    candidates = list(Path("code/0.11").glob("0.11_Dcost*.ipynb"))
    if len(candidates) != 1:
        return {}, []
    sha = hashlib.sha256(candidates[0].read_bytes()).hexdigest()
    path = mirror / "results/qwen_cost_0.11_D" / f"time_e00f3ace_{sha[:8]}.json"
    if not path.is_file():
        return {}, []
    rec = json.loads(path.read_bytes())
    if (rec.get("evaluator_sha"), rec.get("mode"), rec.get("host"), rec.get("gpu"), rec.get("seed"),
        rec.get("steps"), rec.get("gradient_accumulation"), rec.get("shared_input_and_upstream_grad"), rec.get("cycles")) != (
        sha, "time", "aiclass", "NVIDIA RTX PRO 6000 Blackwell Server Edition", 0, 64, 4, True, 6):
        return {}, []
    if len(set(rec.get("ids", []))) != 4 or len(rec.get("lengths", [])) != 4 or not re.fullmatch("[0-9a-f]{64}", rec.get("input_sha", "")):
        return {}, []
    groups = {}
    for row in ("all_lora", "plain", "square"):
        source = rec["sources"].get(row)
        if source_versions.get(source) != ("0.11_C" if row == "all_lora" else "0.11_D"):
            return {}, []
        pin = mirror / "results/qwen_mc_0.11_D/aiclass/poc32" / f"{row}_s0__piqa.json"
        training = mirror / "results" / ("sft_" + source_versions[source]) / f"{row}_s0_e00f3ace_{source[:8]}.json"
        if not training.is_file():
            return {}, []
        run = json.loads(training.read_bytes())
        if (run.get("host"), run.get("gpu"), run.get("seed"), run.get("steps"), run.get("row"), run.get("notebook_sha")) != (
                rec["host"], rec["gpu"], 0, 64, row, source):
            return {}, []
        checkpoint = rec["checkpoint_sha256"].get(row, "")
        if not re.fullmatch("[0-9a-f]{64}", checkpoint):
            return {}, []
        if pin.is_file():
            raw = json.loads(pin.read_bytes())
            if raw.get("checkpoint_sha256") != checkpoint or raw.get("source_notebook_sha") != source:
                return {}, []
        arm = [s for s in rec["samples"] if s["row"] == row]
        if len(arm) != 6 or {s["cycle"] for s in arm} != set(range(6)):
            return {}, []
        groups[row] = {f"{layer}번 층": median(s["layer"][str(layer)]["cuda_ms"] for s in arm) for layer in (8, 20)}
        groups[row]["선택 두 층 CUDA"] = median(sum(s["layer"][str(i)]["cuda_ms"] for i in (8,20)) for s in arm)
        groups[row]["전체 CUDA 업데이트"] = median(s["full"]["cuda_ms"] for s in arm)
        groups[row]["전체 업데이트"] = median(s["full"]["wall_ms"] for s in arm)
        if (not all(math.isfinite(v) and v > 0 for v in groups[row].values()) or
            not math.isclose(groups[row]["선택 두 층 CUDA"], rec["summary"][row]["layers_cuda_ms"]) or
            not math.isclose(groups[row]["전체 CUDA 업데이트"], rec["summary"][row]["full_cuda_ms"]) or
            not math.isclose(groups[row]["전체 업데이트"], rec["summary"][row]["full_wall_ms"])):
            return {}, []
    if len(rec.get("quiet_samples", [])) != 36 or rec["idle_at_all_samples"] != all(rec["quiet_samples"]):
        return {}, []
    sharing = "단독" if rec["idle_at_all_samples"] else "공유"
    cells, details = {}, ["", f"| 0.11_D 선택 층·전체 학습 시간 · {sharing} | 표준 LoRA | 별도 학습 1회 | Square | 표준 대비 |",
                         "|---|---:|---:|---:|---:|"]
    for name, value in groups["square"].items():
        ref = groups["all_lora"][name]
        cells[1, name + f" 시간({sharing}·4문항)"] = (1, "time_ratio", value, ref, 4, "문항", "표준 LoRA")
        details.append(f"| {name} | {ref:.3f} ms | {groups['plain'][name]:.3f} ms | {value:.3f} ms | {value/ref:.3f}× |")
    return cells, details
