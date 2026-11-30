"""Update measured ranking cells from the local result mirror, preserving editorial rank and notes."""

import fcntl
import hashlib
from collections import defaultdict
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import mean
from rank_capacity import capacity_scores
from rank_gates import gate_cost_scores, gate_scores
from rank_limits import cache_detail, trained_cache_evidence
from rank_residual import residual_scores
from rank_ridge import ridge_scores
from rank_cleanup import cleanup_scores
from rank_values import value_metrics
from rank_sites import frozen_site_details, frozen_site_metrics, qwen_timing
from rank_generalization import choice_details, direct_transfer_details, general_metrics, matched_metrics, pinned_results, public_recall, update_general_cells


NOTE = Path("notes/후보 상위 비교.md")
START = "<!-- rank-live "
END = "<!-- /rank-live -->"
QWEN_ROWS = ("zero_shot", "base_lora", "all_lora", "full_sft", "plain", "query_control", "square")
PRIMARY_QWEN = "cs103/1f4ffc65340d3f65"  # Fixed notebook, weights, GPU and train/dev manifests of the ranked run.
C_NOTEBOOK = "feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
D_NOTEBOOK = "794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3"


def signed(value):
    return f"{value:+.2f}%".replace("-", "−")


def qwen_scores(mirror):
    grouped = defaultdict(list)
    identity = ("host", "gpu", "notebook_sha", "revision", "weight_sha", "train_manifest", "dev_manifest")
    for server in (mirror, mirror.parent / "penguin"):
        folder = server / "results/sft_0.11_C"
        for path in sorted(folder.glob("*_s[01]_*.json")):
            r = json.loads(path.read_text())
            if r.get("mode") != "train" or r.get("tag") != "0.11_C" or r.get("row") not in QWEN_ROWS:
                continue
            frame = tuple(r.get(k) for k in identity)
            if not all(frame) or r.get("seed") not in (0, 1):
                continue
            grouped[(server.name, *frame)].append(r)
    groups = {}
    for frame, records in grouped.items():
        original = next((r for r in records if r["row"] == "zero_shot" and r["seed"] == 0), None)
        if not original:
            continue
        def questions(record):
            return [(i["id"], i["answer"], i["answer_tokens"], i["answer_bytes"]) for i in record.get("items", [])]
        items = questions(original)
        if len(items) != 128 or len({q[0] for q in items}) != 128:
            continue
        scores = {}
        for r in records:
            if questions(r) != items:
                continue
            if r["row"] == "zero_shot" and r["seed"] != 0:
                continue
            if any(not math.isclose(mean(i[k] for i in r["items"]), r[k]) for k in ("em", "f1", "bpb")):
                continue
            key = f'{r["row"]}.{r["seed"]}'
            values = tuple(r[k] for k in ("em", "f1", "bpb"))
            if key in scores and values != scores[key]:
                raise ValueError(f"Conflicting Qwen results for {frame[0]} {frame[2]} {key}")
            scores[key] = values
        if "zero_shot.0" not in scores:
            continue
        source, host, gpu, sha, *_ = frame
        if sha == C_NOTEBOOK:
            standard = {r["seed"]: r for r in records if r["row"] == "all_lora" and f"all_lora.{r['seed']}" in scores}
            d_folder = mirror.parent / source / "results/sft_0.11_D"
            for path in sorted(d_folder.glob("*_s[01]_*.json")):
                r = json.loads(path.read_text())
                seed, row = r.get("seed"), r.get("row")
                if (r.get("mode") != "train" or r.get("tag") != "0.11_D" or r.get("notebook_sha") != D_NOTEBOOK
                        or row not in ("plain", "square") or seed not in standard):
                    continue
                if any(r.get(k) != standard[seed].get(k) for k in (*identity[:2], *identity[3:], "order_sha", "total_train_tokens")):
                    continue
                if questions(r) != items or any(not math.isclose(mean(i[k] for i in r["items"]), r[k]) for k in ("em", "f1", "bpb")):
                    continue
                key, values = f"D_{row}.{seed}", tuple(r[k] for k in ("em", "f1", "bpb"))
                if key in scores and values != scores[key]:
                    raise ValueError(f"Conflicting Qwen D results for {source} {key}")
                scores[key] = values
        digest = hashlib.sha256(json.dumps(frame).encode()).hexdigest()[:16]
        groups[f"{source}/{digest}"] = (f"{source} · {gpu} · {sha[:8]}", scores)
    return groups


def qwen_table(label, qwen):
    output = ["", f"| {label} · HotpotQA 128문항 | EM | F1 | 정답 bpb |", "|---|---:|---:|---:|"]
    rows = (*QWEN_ROWS, "D_plain", "D_square") if any(k.startswith("D_") for k in qwen) else QWEN_ROWS
    for row in rows:
        matched = sorted((k.split(".")[1], v) for k, v in qwen.items() if k.split(".")[0] == row)
        for seed, (em, f1, bpb) in matched:
            cells = [f"{100*em:.2f}%", f"{100*f1:.2f}%", f"{bpb:.5f}"]
            if row != "zero_shot" and "zero_shot.0" in qwen:
                cells = [cell + (f" ({signed(100*(val/ref-1))})" if ref else "")
                         for cell, val, ref in zip(cells, (em, f1, bpb), qwen["zero_shot.0"])]
            output.append(f"| {row} · 시드 {seed} | " + " | ".join(cells) + " |")
        if not matched:
            output.append(f"| {row} | — | — | — |")
    direct = []
    for seed in (0, 1):
        candidate = qwen.get(f"square.{seed}")
        if candidate is None:
            continue
        for row in ("plain", "query_control", "base_lora", "all_lora", "full_sft"):
            ref = qwen.get(f"{row}.{seed}")
            if ref is None:
                continue
            cells = []
            for index, (base, val) in enumerate(zip(ref, candidate)):
                raw = f"{100*base:.2f}% → {100*val:.2f}%" if index != 2 else f"{base:.5f} → {val:.5f}"
                cells.append(raw + (f" ({signed(100*(val/base-1))})" if base else ""))
            direct.append(f"| {row} → square · 시드 {seed} | " + " | ".join(cells) + " |")
    if direct:
        output.extend(["", "| 같은 SFT 문항·시드의 직접 대조 | EM | F1 | 정답 bpb |", "|---|---:|---:|---:|", *direct])
    return output


def paired_snapshot(mirror):
    """Read the published paired bootstrap and check its means against the actual checkpoint files."""
    results = {}
    for root in (mirror, Path(".")):
        path = root / "results/eval_0.10_C_snapshot/answer_scores_32.json"
        if not path.is_file():
            continue
        summary = json.loads(path.read_text())
        for pair in summary.get("same_checkpoint_429", []):
            task, seeds = pair["task"], pair["seeds"]
            if task not in ("hotpotqa", "piqa") or pair["n"] != 32 or seeds not in ([0], [0, 1]):
                continue
            if task in results and len(results[task]["seeds"]) >= len(seeds):
                continue
            arms = []
            for field in ("one_sources", "eight_sources"):
                files = [root / src for src in pair[field]]
                if len(files) != len(seeds) or not all(f.is_file() for f in files):
                    break
                arms.append([json.loads(f.read_text()) for f in files])
            if len(arms) != 2:
                continue
            good = True
            for seed, low, high in zip(seeds, *arms):
                l, h = low["identity"], high["identity"]
                good &= (l["seed"] == seed and l["step"] == 429 and l["row"] == "stack_nowin_plain" and
                         l["notebook"] == summary["one_read_notebook"] and h["notebook"] == summary["native_notebook"] and
                         l.get("read_hops") == 1 and high.get("read_hops", 8) == 8 and
                         low["n"] == 32 and low["task"] == task and len(low["items"]) == 32 and
                         all(low[k] == high[k] for k in ("gpu", "task", "n", "items", "items_sha256")) and
                         all(l[k] == h[k] for k in ("row", "step", "seed", "weights_sha", "args_sha", "best_sha", "training")))
            if not good:
                continue
            for metric, vals in pair["metrics"].items():
                for arm, field in zip(arms, ("one", "eight")):
                    good &= math.isclose(mean(r["metrics"][metric] for r in arm), vals[field])
            if good:
                results[task] = pair
    return results


def snapshot_cells(pair):
    seeds, task = len(pair["seeds"]), pair["task"]
    label = f"429걸음·32문항·{seeds}시드"
    names = {"f1": "HotpotQA F1", "em": "HotpotQA EM", "acc": "PIQA 정답률"}
    cells = []
    for metric in (("f1", "em") if task == "hotpotqa" else ("acc",)):
        vals = pair["metrics"][metric]
        scale = 3 if metric == "f1" else 2
        delta = f" ({signed(vals['relative_improvement_pct'])})" if vals["relative_improvement_pct"] is not None else ""
        cells.append(f"{100*vals['eight']:.{scale}f}% · {names[metric]}({label}){delta} · 같은 가중치 1회 {100*vals['one']:.{scale}f}%")
    return cells


def update_qwen_row(cells, groups, candidate):
    primary = groups.get(PRIMARY_QWEN)
    if primary is None:
        return
    _, scores = primary
    comparisons = (
        (3, "base_lora", "두 층 LoRA", 1, "HotpotQA F1", "HotpotQA F1(128문항·2시드)", 2),
        (3, "base_lora", "두 층 LoRA", 0, "HotpotQA EM", "HotpotQA EM", 2),
        (4, "query_control", "회전 두 번", 1, "회전 읽기 대비 F1", "회전 읽기 대비 F1", 2),
        (4, "full_sft", "전체 SFT", 1, "전체 SFT F1", "전체 SFT F1", 1),
        (4, "all_lora", "표준 LoRA", 1, "표준 LoRA F1", "표준 LoRA F1", 1),
        (5, "plain", "한 번 읽기", 2, "HotpotQA 정답 bpb", "HotpotQA 정답 bpb", 2),
        (5, "plain", "한 번 읽기", 1, "한 번 읽기 대비 F1", "한 번 읽기 대비 F1", 2),
    )
    if candidate == "D_square":
        comparisons = (
            (3, "all_lora", "표준 LoRA", 1, "HotpotQA F1", "HotpotQA F1(128문항·2시드)", 2),
            (3, "all_lora", "표준 LoRA", 0, "HotpotQA EM", "HotpotQA EM", 2),
            (4, "D_plain", "별도 학습 1회", 1, "한 번 읽기 대비 F1", "한 번 읽기 대비 F1", 2),
            (4, "full_sft", "전체 SFT", 1, "전체 SFT F1", "전체 SFT F1", 1),
            (5, "all_lora", "표준 LoRA", 2, "HotpotQA 정답 bpb", "HotpotQA 정답 bpb", 2),
            (5, "D_plain", "별도 학습 1회", 2, "HotpotQA 한 번 읽기 대비 bpb", "HotpotQA 한 번 읽기 대비 bpb", 2),
        )
    for col, row, ref_name, metric, marker, label, minimum in comparisons:
        parts = cells[col].split(" / ")
        idx = next((i for i, part in enumerate(parts) if " · " + marker in part), len(parts))
        if idx < len(parts):
            observed = re.search(r"\((?:[^()]*·)?(\d+)시드\)", parts[idx])
            if observed:
                minimum = max(minimum, int(observed[1]))
        pairs = [(scores[f"{candidate}.{seed}"], scores[f"{row}.{seed}"]) for seed in (0, 1)
                 if f"{candidate}.{seed}" in scores and f"{row}.{seed}" in scores]
        if len(pairs) < minimum:
            continue
        trial = mean(a[metric] for a, _ in pairs)
        baseline = mean(b[metric] for _, b in pairs)
        if row == "full_sft" or (row == "all_lora" and candidate == "square"):
            label += f"({len(pairs)}시드)"
        delta = f" ({signed(100*(trial/baseline-1))})" if baseline else ""
        display = (lambda v: f"{v:.5f}") if metric == 2 else (lambda v: f"{100*v:.2f}%")
        if candidate == "D_square" and row == "all_lora" and metric == 1:
            display = lambda v: f"{100*v:.3f}%"
            delta = f" ({100*(trial/baseline-1):+.3f}%)".replace("-", "−") if baseline else ""
        replacement = f"{display(trial)} · {label}{delta} · {ref_name} {display(baseline)}"
        parts[idx:idx + 1] = [replacement]
        cells[col] = " / ".join(parts)


def preserve_detail_tables(previous, measured):
    """Keep verified scores when a mirror is absent or syncing an earlier seed."""
    def split_tables(text):
        tables = {}
        for table in re.findall(r"(?:^\|[^\n]*\|\n?)+", text, re.M):
            lines = table.rstrip("\n").splitlines()
            if len(lines) >= 3 and lines[0].startswith(("| 0.11_D ", "| 0.12_K ")):
                kind = (lines[0].split(" |")[0] if lines[0].startswith("| 0.12_K ") or "같은 가중치 ·" in lines[0] or "공개 Qwen 문맥 회상" in lines[0] or "선택 층·전체 학습 시간" in lines[0] else "공식 1회" if "공식 객관식 1회" in lines[0] else "공식" if "공식 객관식" in lines[0] else "예비" if "객관식 예비" in lines[0] else "직접 대조")
                tables[kind] = lines
        return tables

    tables = split_tables(previous)
    for key, rows in split_tables("\n".join(measured or [])).items():
        def parts(row):
            return [c.strip() for c in row.strip("|").split("|")]

        def seeds(row):
            match = re.search(r"(\d+)시드", row)
            return int(match[1]) if match else 0

        def score_name(row):
            if key.startswith("| 0.12_K "):
                return tuple(parts(row)[:2])
            return re.sub(r" · [\d,]+문항(?:·\d+시드)?$", "", parts(row)[0])

        retained = {score_name(row): row for row in tables.get(key, [])[2:]}
        for row in rows[2:]:
            label = score_name(row)
            if label not in retained or seeds(retained[label]) < seeds(row):
                retained[label] = row
            elif seeds(retained[label]) == seeds(row):
                old, new = parts(retained[label]), parts(row)
                if len(new) != len(old) or not (new[-1] == "—" and old[-1] != "—"):
                    retained[label] = row
        tables[key] = rows[:2] + list(retained.values())
    return [line for rows in tables.values() for line in ["", *rows]]


def research_priorities(content):
    order = ("0.11_D square", "0.12_K content", "0.14_F aligned_two")
    archive_order = ("0.16_A selected_two", "0.14_P two")
    reviewed = {*order, *archive_order}
    pattern = r"^\| ([123]위|이전 후보) · ([^·|]+?) · [^\n]+"
    rows = [m for m in re.finditer(pattern, content, re.M) if m[2] in reviewed]
    if len(rows) != len(reviewed) or {m[2] for m in rows} != reviewed:
        return content
    top = [m for m in rows if m[1] != "이전 후보"]
    if len(top) != 3:
        return content
    by_name = {m[2]: m[0] for m in rows}
    names = iter(order)
    archived = iter(archive_order)
    edits = []
    for match in rows:
        name = next(names) if match in top else next(archived)
        row = re.sub(r"^\| ([123]위|이전 후보)", "| " + match[1], by_name[name])
        if name == "0.11_D square":
            row = re.sub(r"표준 대비 2Wiki 개선 불확실|표준 대비 Hotpot F1 \+0[.]005% · 우위 기각", "실제 언어 대조가 가장 넓음 · 표준과 생성 F1 동률권", row)
        if name == "0.12_K content":
            row = re.sub("2Wiki 고정 비율 대조 통과|별도 학습 상수 대비 개선 · 같은 가중치 대조 기각", "학습량을 맞춘 공개 모델 대조 · 새 512문항 우위 기각", row)
            if "새 2Wiki F1(512문항·2시드)" not in row:
                cells = row.split("|")
                cells[4] = " 60.90% · 새 2Wiki F1(512문항·2시드) (+0.245%) · 학습 상수 60.75% / " + cells[4].lstrip()
                cells[5] = " 60.90% · 새 2Wiki 표준 대비 F1(512문항·2시드) (+0.534%) · 표준 LoRA 60.57% / " + cells[5].lstrip()
                row = "|".join(cells)
            if "훈련 평균 63.99%" not in row:
                cells = row.split("|")
                cells[5] = " 63.21% · 같은 가중치 2Wiki F1(128문항·2시드) (−1.22%) · 훈련 평균 63.99% / " + cells[5].lstrip()
                row = "|".join(cells)
        if name == "0.14_P two":
            row = row.replace(" · 실제 문서·정적 주소 |", " · 표준 대비 HotpotQA 개선 불확실 |")
            if "GB10 실제 답" not in row:
                row = row.replace("| 1.210×", "| 1.074× · GB10 실제 답 시간(16문항·시드1·3회) · 표준 LoRA 1.000× / 1.210×", 1)
        edits.append((match, row))
    for match, row in reversed(edits):
        content = content[:match.start()] + row + content[match.end():]
    summary = "D는 실제 언어 대조가 가장 넓고 표준 대비 Hotpot F1 차이는 +0.005%였다. K는 새 512문항에서 같은 학습량의 상수 대비 F1이 0.245% 높았지만 시드 방향이 갈려 재현 기준을 기각했다. F의 우위는 합성 회상에서 확인됐다."
    content = content.replace("D는 실제 언어 대조가 가장 넓지만 표준 대비 Hotpot F1 0.005% 상승에 그쳐 구조 우위는 기각됐다. K는 같은 가중치의 고정 강도보다 2Wiki F1이 1.22% 낮았다. F의 우위는 합성 회상에서 확인됐다.", summary)
    content = content.replace("첫째는 독립 2Wiki에서 고정 비율을 이긴 K, 둘째는 실제 언어 평가가 가장 넓은 D, 셋째는 두 사실을 기억하는 능력이 확인된 F다. 강한 표준보다 언어 성능이 확실히 높은 후보는 아직 없다.", summary)
    content = re.sub(r"^(?:강한 표준 대비 다섯 지표의 종합 우위 미확인 · |실제 생성 답에 따른 후속 연구 순서다[.] )[^\n]+\n\n", "", content, flags=re.M)
    if summary not in content:
        content = content.replace("| 종합 | 비용 |", summary + "\n\n| 종합 | 비용 |", 1)
    return content


def updated_note(original, curves, choices, qwen, snapshot=None, general=None, mc_details=None):
    block = re.search(re.escape(START) + r"(\{[^\n]*\}) -->.*?" + re.escape(END), original, re.S)
    if not block:  # The editor removed or rearranged the live block.
        return original
    old = json.loads(block[1])
    keys = sorted(f"{group}:{row}" for group, (_, scores) in qwen.items() for row in scores)
    previous_qwen = old["qwen"]
    if previous_qwen == ["zero_shot.0"]:  # First version recorded only the cs103 original.
        previous_qwen = ["cs103"] if not any(k.startswith("cs103/") and k.endswith(":zero_shot.0") for k in keys) else []
    state = dict(steps=[r["step"] for r in curves], mc=choices["all_task_seeds"], qwen=keys)
    if (len(old["steps"]) != len(state["steps"]) or
        any(a > b for a, b in zip(old["steps"], state["steps"])) or
        not set(old["mc"]).issubset(state["mc"]) or not set(previous_qwen).issubset(state["qwen"])):
        return original
    active_snapshot = {}
    known = old.get("snapshot", {"hotpotqa": [0, 1], "piqa": [0]})
    for task, pair in (snapshot or {}).items():
        if set(known.get(task, [])).issubset(pair["seeds"]):
            active_snapshot[task] = pair
    state["snapshot"] = {**known, **{k: v["seeds"] for k, v in active_snapshot.items()}}
    square, square_parent, stack, stack_parent = curves

    def score(r, key, label, ref):
        values, delta = (r["ppl"], r["ppl_relative_pct"]) if key == "ppl" else (r["accuracy_pct"], r["accuracy_relative_pct"])
        unit = "" if key == "ppl" else "%"
        return f"{values[0]:.2f}{unit} · {label} ({signed(delta)}) · {ref} {values[1]:.2f}{unit}"

    def replace_part(cell, label, replacement):
        parts = cell.split(" / ")
        for i, part in enumerate(parts):
            if f" · {label} (" in part:
                parts[i] = replacement
        return " / ".join(parts)

    lines = original.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not re.match(r"^\| (?:\d+위|대조군|이전 후보) · ", line):
            continue
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(cells) != 6:
            continue
        candidate = cells[0].split(" · ")[1]
        if candidate in ("0.11_C square", "0.11_D square"):
            update_qwen_row(cells, qwen, "D_square" if candidate.startswith("0.11_D") else "square")
            update_general_cells(cells, (general or {}).get(candidate, {}))
            if candidate == "0.11_D square" and "선택 두 층 CUDA" in cells[1]:
                parts = cells[1].split(" / ")
                priority = ("선택 두 층 CUDA", "전체 CUDA 업데이트", "전체 FLOPs")
                cells[1] = " / ".join(sorted(parts, key=lambda item: next((i for i, name in enumerate(priority) if " · " + name in item), len(priority))))
        if candidate in ("0.12_I early_two", "0.12_K content", "0.13_A matched", "0.13_E answer_square", "0.14_F aligned_two", "0.14_K predicted_write"):
            update_general_cells(cells, (general or {}).get(candidate, {}))
        if candidate in ("0.10_C stack_nowin_plain", "0.10_C stack_nowin"):
            c, direct, ref = (square, square_parent, "한 번 읽기") if candidate.endswith("_plain") else (stack, stack_parent, "값 잔차 GDN")
            cells[3] = replace_part(cells[3], "합성 사슬", score(c, "accuracy", "합성 사슬", "GDN"))
            cells[4] = replace_part(cells[4], "PPL", score(direct, "ppl", "PPL", ref))
            label = "FineWeb PPL" if " · FineWeb PPL (" in cells[5] else "PPL"
            cells[5] = replace_part(cells[5], label, score(c, "ppl", label, "GDN"))
            if candidate.endswith("_plain"):
                for task in ("hotpotqa", "piqa"):
                    if task not in active_snapshot:
                        continue
                    tags = ("HotpotQA F1(", "HotpotQA EM(") if task == "hotpotqa" else ("PIQA 정답률(",)
                    parts = cells[3].split(" / ")
                    pos = next((j for j, v in enumerate(parts) if any(t in v for t in tags)), len(parts))
                    parts = [v for v in parts if not any(t in v for t in tags)]
                    parts[pos:pos] = snapshot_cells(active_snapshot[task])
                    cells[3] = " / ".join(parts)
        if candidate == "0.8_J plain" and choices["all_task_seeds"]:
            a, b = choices["acc_norm_pct"]
            mc = f"{a:.2f}% · 객관식 4과제({len(state['mc'])}시드) ({signed(choices['relative_pct'])}) · GDN {b:.2f}%"
            cells[5] = re.sub(r"[^/|]+ · 객관식 4과제\(\d+시드\) \([^)]*\) · GDN [\d.]+%", lambda _: " " + mc, cells[5])
        lines[i] = "| " + " | ".join(cells) + " |\n"
    content = "".join(lines)
    content = research_priorities(content)
    stamps = [f"{r['candidate'][1]} 대 {r['reference'][1]} {r['step']}걸음(시드 {'·'.join(map(str, r['seeds']))})"
              for r in curves]
    output = [START + json.dumps(state, ensure_ascii=False) + " -->", " · ".join(stamps) + "."]
    for _, (label, scores) in sorted(qwen.items()):
        output.extend(qwen_table(label, scores))
    output.extend(preserve_detail_tables(block[0], mc_details))
    output.append(END)
    content = content.replace(block[0], "\n".join(output))
    if content != original:
        stamp = subprocess.check_output(["date", "+%F %T %Z"], text=True, env={**os.environ, "TZ": "Asia/Seoul"}).strip()
        content = re.sub(r"(?m)^근거 확인 시각 .+$", "근거 확인 시각 " + stamp, content, count=1)
    return content


def edit_note(note, build):
    # The collector and the ranking agent can run at the same time.
    with note.open() as current:
        if time.time() - os.fstat(current.fileno()).st_mtime < 2:
            return
        try:
            fcntl.flock(current, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        original = current.read()
        new = build(original)
        if new == original:
            return
        with tempfile.NamedTemporaryFile("w", dir=note.parent, prefix=".rank-", delete=False) as tmp:
            tmp.write(new)
            temp = Path(tmp.name)
        try:
            if note.read_text() == original:
                os.chmod(temp, note.stat().st_mode & 0o777)
                os.replace(temp, note)
        finally:
            temp.unlink(missing_ok=True)


def refresh(curves, choices, mirror, note=NOTE):
    def build(original):
        versions = {C_NOTEBOOK: "0.11_C", D_NOTEBOOK: "0.11_D"}
        records = pinned_results(mirror, versions)
        cross_task = general_metrics(mirror, versions, records)
        cross_task["0.12_I early_two"] = value_metrics(mirror, C_NOTEBOOK, D_NOTEBOOK)
        cross_task["0.12_K content"], gate_details = gate_scores(mirror, D_NOTEBOOK)
        cross_task["0.12_K content"].update(gate_cost_scores(mirror))
        cross_task["0.13_E answer_square"] = capacity_scores(mirror)
        cross_task["0.14_F aligned_two"] = ridge_scores(mirror)
        cross_task["0.14_K predicted_write"] = cleanup_scores(mirror)
        cross_task["0.13_A matched"] = residual_scores(mirror, C_NOTEBOOK, D_NOTEBOOK)
        gb10 = pinned_results(mirror.parent / "penguin", versions, "0.11_C", "0.11_Cgeneral", "penguin", "NVIDIA GB10")
        gb10_scores = matched_metrics(gb10, ("0.11_C", "square"), ("0.11_C", "all_lora"))
        if gb10_scores:
            archive = cross_task.setdefault("0.11_C square", {})
            for (column, label), score in gb10_scores.items():
                archive[column, "GB10 " + label] = (*score, "같은 GB10 표준 LoRA")
        frozen = frozen_site_metrics(mirror, D_NOTEBOOK)
        controls = cross_task.setdefault("0.11_D square", {})
        for label in ("HotpotQA F1", "2Wiki F1", "WikiText-2 PPL"):
            if label in frozen.get("neither", {}):
                controls[4, "같은 가중치 " + label] = (*frozen["neither"][label], "같은 D 두 층 끔")
        recall_scores, recall_details = public_recall(mirror, versions)
        controls.update(recall_scores)
        timing_scores, timing_details = qwen_timing(mirror, versions)
        controls.update(timing_scores)
        details = direct_transfer_details(records) + frozen_site_details(frozen, mirror) + choice_details(mirror, versions) + recall_details + timing_details + gate_details
        ranking = updated_note(original, curves, choices, qwen_scores(mirror), paired_snapshot(mirror), cross_task, details)
        return cache_detail(ranking, trained_cache_evidence(mirror))

    edit_note(note, build)
