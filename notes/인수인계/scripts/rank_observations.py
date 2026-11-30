"""Read the paired observations for the ranking from the cs103 project directory."""

import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from statistics import mean


EVAL = re.compile(r"^\s*eval step (\d+) val loss ([\d.]+).*?\(filler 0\) ([\d.]+)")
TASKS = ("piqa", "hellaswag", "arc_easy", "arc_challenge")
MC_DIR = Path("results/h_0.10_H/mc/cs103/full")
LOG_DIR = Path("logs")
RECALL_DIR = Path("results/h_0.10_H/w")
LIVE_CURVES = {}


def live_curves(path):
    if not path.is_file():
        return {}
    try:
        snapshot = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    rows = {}
    for r in snapshot:
        if not isinstance(r, dict):
            continue
        if (r.get("tag") not in ("0.10_C", "0.8_J") or r.get("kind") != "lm" or
                r.get("group") != "tok6e8" or r.get("total") != 2288):
            continue
        key = (r["tag"], r["name"], r.get("seed"))
        if key in rows:
            rows[key] = {}  # Ambiguous source row. The matched log remains available.
            continue
        points = {}
        for p in r.get("curve", []):
            if not isinstance(p, list) or len(p) < 4:
                continue
            step, loss, _, acc = p[:4]
            if (not isinstance(step, int) or not isinstance(loss, (int, float)) or not math.isfinite(loss)
                    or not isinstance(acc, (int, float)) or not 0 <= acc <= 1):
                continue
            point = (loss, acc)
            if step in points and point != points[step]:
                points.clear()
                break
            points[step] = point
        rows[key] = points
    return rows


@lru_cache
def read_curve(tag, row, seed):
    path = LOG_DIR / tag.split("_")[0] / (tag + "_tok6e8") / f"{row}_s{seed}.log"
    curve, frame = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("2288 steps"):
            frame = line.strip()
        match = EVAL.match(line)
        if match:
            step = int(match[1])
            point = (float(match[2]), float(match[3]))
            if step in curve and curve[step] != point:
                raise ValueError(f"Conflicting records in {path} at {step}")
            curve[step] = point
    if not frame:
        raise ValueError(f"Missing training settings in {path}")
    live = LIVE_CURVES.get((tag, f"tok6e8/{row}_s{seed}", seed), {})
    overlap = curve.keys() & live.keys()
    if overlap and all(curve[step] == live[step] for step in overlap):
        curve.update(live)
    return frame, curve


def compare(candidate, reference, seeds):
    pairs = []
    for seed in seeds:
        trial_frame, trial = read_curve(*candidate, seed)
        ref_frame, ref = read_curve(*reference, seed)
        if trial_frame != ref_frame:
            raise ValueError(f"Training settings differ for {candidate}, {reference}, seed {seed}")
        pairs.append((trial, ref))
    step = max(set.intersection(*(set(curve) for pair in pairs for curve in pair)))
    data = [[curve[step] for curve in side] for side in zip(*pairs)]
    ppls = [math.exp(mean(x[0] for x in side)) for side in data]
    accuracies = [100 * mean(x[1] for x in side) for side in data]
    return dict(candidate=candidate, reference=reference, seeds=seeds, step=step,
                ppl=ppls, ppl_relative_pct=100 * (ppls[0] / ppls[1] - 1),
                accuracy_pct=accuracies, accuracy_relative_pct=100 * (accuracies[0] / accuracies[1] - 1))


def official_choices():
    recipe = json.loads((MC_DIR / "probe_gdn.json").read_text())["recipe"]
    task_scores = {}
    for task in TASKS:
        by_seed = {}
        item_order = None
        for seed in range(3):
            files = [MC_DIR / f"{prefix}_s{seed}__{task}.json" for prefix in ("plain_hs2-4-8", "gdn")]
            if not all(p.is_file() for p in files):
                continue
            rows = [json.loads(p.read_text()) for p in files]
            if item_order is None:
                item_order = rows[0]["items"]
            if any(r["recipe"] != recipe or r["items"] != item_order or len(r["acc_norm"]) != len(item_order)
                   for r in rows):
                raise ValueError(f"Unmatched official evaluation for {task}, seed {seed}")
            by_seed[seed] = [100 * mean(r["acc_norm"]) for r in rows]
        task_scores[task] = by_seed
    seeds = sorted(set.intersection(*(set(r) for r in task_scores.values())))
    if not seeds:
        return dict(all_task_seeds=[], tasks=task_scores)
    macro = [mean(task_scores[t][s][arm] for t in TASKS for s in seeds) for arm in range(2)]
    return dict(all_task_seeds=seeds, tasks=task_scores, acc_norm_pct=macro,
                relative_pct=100 * (macro[0] / macro[1] - 1))


def answer_recall():
    directory = RECALL_DIR
    pairs = []
    for seed in range(3):
        seed_tasks = []
        for task in ("swde", "fda", "nq"):
            rows = [json.loads((directory / f"0.8_J__{row}_s{seed}__{task}__win950.json").read_text())
                    for row in ("plain_hs2-4-8", "gdn")]
            trial, baseline = rows
            if any(trial[k] != baseline[k] for k in ("ids", "items_sha256", "ans_bytes", "ans_in_window")):
                raise ValueError(f"Unpaired answer windows for {task}, seed {seed}")
            if any(len(r["bpb"]) != r["n"] or len(r["ids"]) != r["n"] or
                   len(r["ans_in_window"]) != r["n"] or not all(r["ans_in_window"]) for r in rows):
                raise ValueError(f"Incomplete answer windows for {task}, seed {seed}")
            seed_tasks.append([mean(r["bpb"]) for r in rows])
        pairs.append([mean(scores) for scores in zip(*seed_tasks)])
    macro = [mean(scores) for scores in zip(*pairs)]
    return dict(answer_bpb=macro, relative_pct=100 * (macro[0] / macro[1] - 1),
                per_seed_relative_pct=[100 * (a / b - 1) for a, b in pairs])


def paired_curves():
    stack = ("0.10_C", "stack_nowin")
    square = ("0.10_C", "stack_nowin_plain_hs2-4-8")
    gdn = ("0.8_J", "gdn")
    controls = [(square, gdn, [0, 1]), (square, stack, [0, 1]), (stack, gdn, [0, 1, 2]),
                (stack, ("0.10_C", "sg_vres"), [0, 1])]
    return [compare(*c) for c in controls]


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh-note"]:
        # The existing single collector invokes this entry point every poll, including between agent sessions.
        from research_clock import tick
        try:
            tick()
        except (OSError, ValueError, KeyError, TypeError) as err:
            print(f"Research clock source unavailable: {err}", file=sys.stderr)
        from rank_limits import updated_limits
        from rank_refresh import NOTE, edit_note, refresh
        mirror = Path("backup/cs103")
        LOG_DIR = mirror / "run_logs"
        MC_DIR = mirror / MC_DIR
        if LOG_DIR.is_dir() and MC_DIR.is_dir():
            try:
                LIVE_CURVES = live_curves(Path("dashboard/.runs_cs103.json"))
                refresh(paired_curves(), official_choices(), mirror)
            except (OSError, ValueError, KeyError) as err:
                print(f"Ranking source retained: {err}", file=sys.stderr)
        try:
            if NOTE.is_file():
                edit_note(Path("notes/한계 현황.md"), lambda current: updated_limits(current, NOTE.read_text(), mirror))
        except (OSError, ValueError, KeyError) as err:
            print(f"Limit source retained: {err}", file=sys.stderr)
    else:
        print(json.dumps(dict(paired_curves=paired_curves(), official_0_8_J=official_choices(),
                              recall_0_8_J=answer_recall()), ensure_ascii=False))
