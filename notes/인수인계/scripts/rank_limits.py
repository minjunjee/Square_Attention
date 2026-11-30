"""Show the same measured candidate scores alongside the five fixed research decisions."""

import hashlib
import json
import re
import os
import subprocess
from pathlib import Path


def candidate_scores(note):
    scores = {}
    for line in note.splitlines():
        if not re.match(r"^\| (?:\d+위|이전 후보|대조군) · ", line):
            continue
        fields = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(fields) != 6:
            continue
        name = fields[0].split(" · ")[1]
        metrics = {}
        for cell in fields[1:]:
            for entry in cell.split(" / "):
                parts = entry.split(" · ")
                if len(parts) != 3 or parts[0] == "—":
                    continue
                value, raw, ref = parts
                label = raw.split("(")[0].strip()
                delta = re.search(r"\(([+−-][\d.]+%)\)$", raw)
                conditions = raw[len(label):].split(" (")[0].strip("() ")
                comparable = f"{ref} → {value}" + (f" ({delta[1]})" if delta else "")
                metrics[label if not value.endswith("×") else raw] = (comparable, conditions)
        scores[name] = metrics
    return scores


def route_result(mirror):
    path = mirror / "results/native_route_0.12_F/paired.json"
    notebook = next(iter(Path("code/0.12").glob("0.12_F*.ipynb")), None)
    if not path.is_file() or notebook is None:
        return ""
    report = json.loads(path.read_bytes())
    if report.get("notebook_sha") != hashlib.sha256(notebook.read_bytes()).hexdigest():
        return ""
    if not report.get("sft_eligible") and report.get("lexical_pass"):
        return "0.12_F의 학습된 투영은 실제 질문 끝의 근거 선택에서 같은 비용 교란을 넘지 못해 SFT 승급 기준에 미달했다."
    return ""


def cache_exchange(mirror):
    path = mirror / "results/qwen_state_swap_0.13_F/paired.json"
    books = list(Path("code/0.13").glob("0.13_F *.ipynb"))
    if not path.is_file() or len(books) != 1:
        return ""
    data = json.loads(path.read_bytes())
    if (data.get("notebook_sha"), data.get("seeds"), data.get("n_graphs")) != (hashlib.sha256(books[0].read_bytes()).hexdigest(), [0,1], 64):
        return ""
    two,one=data["scores"]["2"]["effects"],data["scores"]["1"]["effects"]
    return (f" 0.13_F 두 단계·64그래프에서 전체 캐시 교환의 답 방향 변화 대비 전체 어텐션 KV {100*two['full_kv']['fraction_of_full']:.2f}%, "
            f"8·20번 행렬 {100*two['target_matrices']['fraction_of_full']:.2f}%, 전체 선형 행렬 {100*two['linear_matrices']['fraction_of_full']:.2f}%. "
            f"한 단계 KV는 {100*one['full_kv']['fraction_of_full']:.2f}%였다.")


def trained_cache_evidence(mirror):
    """Read paired two-seed cache effects with their original evaluation and SFT identities."""
    books = list(Path("code/0.14").glob("0.14_B *.ipynb"))
    if len(books) != 1:
        return {}
    digest = hashlib.sha256(books[0].read_bytes()).hexdigest()
    arms = (("E", "answer", "all_lora", "E 표준 LoRA"), ("E", "answer", "square", "E Square"),
            ("H", "pair", "square", "H Square"), ("G", "answer", "two", "G 두 번"))
    messages = {}
    for letter, objective, row, label in arms:
        tag = "0.13_" + letter
        folder = mirror / "results/cache_transfer_0.14_B" / tag / objective / row
        result = folder / "paired.json"
        if not result.is_file():
            continue
        data = json.loads(result.read_bytes())
        if (data.get("notebook_sha"), data.get("graphs"), data.get("seeds")) != (digest, 64, [0, 1]):
            continue
        source_books = list(Path("code/0.13").glob(tag + " *.ipynb"))
        if len(source_books) != 1:
            continue
        source_digest = hashlib.sha256(source_books[0].read_bytes()).hexdigest()
        fingerprints = []
        correct_pairs = []
        for seed in (0, 1):
            raw = folder / f"s{seed}.json"
            if not raw.is_file():
                break
            blob = raw.read_bytes()
            packet = json.loads(blob)
            info = packet.get("info", {})
            if (info.get("tag"), info.get("objective"), info.get("row"), info.get("seed"), info.get("source_notebook"),
                info.get("notebook_sha"), info.get("device"), info.get("host"), len(packet.get("graphs", []))) != (
                    tag, objective, row, seed, source_digest, digest, "cpu", "aiclass", 64):
                break
            fingerprints.append(hashlib.sha256(blob).hexdigest())
            for graph in packet["graphs"]:
                rows = [r for r in graph if r["hops"] == 2]
                if len(rows) == 2 and all(r["conditions"]["recipient"]["open_guess"] == r["own"] for r in rows):
                    correct_pairs.append(rows)
        if len(fingerprints) != 2 or fingerprints != data.get("source_hashes"):
            continue
        two = data["scores"]["2"]
        names = [("full_kv", "KV"), ("target_matrices", "8·20 행렬")]
        if letter == "G":
            names.append(("side_history", "별도 상태 전체"))
        parts = []
        for key, short in names:
            effect = two["effects"][key]
            fraction = effect.get("fraction_of_full")
            parts.append(f"{short} {100*fraction:.2f}%" if fraction is not None else f"{short} {effect['mean']:+.3f} 로짓")
        if correct_pairs:
            moved = {key: sum(all(r["conditions"][key]["open_guess"] == r["donor"] for r in pair) for pair in correct_pairs)
                     for key, _ in names}
            parts.append("양쪽 정답이 모두 바뀐 시드·그래프 " + ", ".join(
                f"{short} {moved[key]}/{len(correct_pairs)}" for key, short in names))
        cohort = "" if two["comparable_to_native"] else " (CPU 내부 비교)"
        messages[label] = ", ".join(parts) + cohort
    return messages


def cache_detail(ranking, evidence):
    """Keep the last verified result if the mirror drops an older seed temporarily."""
    eligible = {"E 표준 LoRA": "0.13_E answer_square", "E Square": "0.13_E answer_square",
                "H Square": "0.13_H pair_square", "G 두 번": "0.13_G two"}
    for label, value in evidence.items():
        heading = "## " + eligible[label] + "\n"
        if heading not in ranking:
            continue
        start = ranking.index(heading) + len(heading)
        end = ranking.find("\n## ", start)
        end = len(ranking) if end == -1 else end
        marker = "0.14_B · " + label + " · "
        paragraph = marker + "두 단계 64그래프·2시드. 전체 캐시 교환의 답 로짓 변화 대비 " + value + "."
        body = ranking[start:end]
        if marker in body:
            body = re.sub(r"(?m)^" + re.escape(marker) + r"[^\n]*", lambda _: paragraph, body)
        else:
            body = body.rstrip() + "\n\n" + paragraph + "\n"
        ranking = ranking[:start] + body + ranking[end:]
    return ranking


def trained_cache_exchange(ranking, mirror):
    evidence = trained_cache_evidence(mirror)
    for match in re.finditer(r"(?m)^0\.14_B · ([^·]+?) · 두 단계 64그래프·2시드\. 전체 캐시 교환의 답 로짓 변화 대비 (.+)\.$", ranking):
        evidence.setdefault(match[1], match[2])
    if not evidence:
        return ""
    return " 0.14_B 그래프 학습 뒤 두 단계·64그래프·2시드에서 전체 캐시 교환의 답 로짓 차이 대비 " + " / ".join(f"{key} {value}" for key, value in evidence.items()) + "."


def updated_limits(original, ranking, mirror):
    records = candidate_scores(ranking)
    expected = ("0.11_D square", "0.12_I early_two", "0.8_J plain")
    if any(name not in records for name in expected):
        return original
    d, i, small = (records[name] for name in expected)
    trained = records.get("0.13_E answer_square", {})
    gate = records.get("0.12_K content", {})
    residual = records.get("0.13_A matched", {})
    ridge = records.get("0.14_F aligned_two", {})
    clean = records.get("0.14_K predicted_write", {})
    bridge = records.get("0.14_A standard_free", {})

    def measured(source, key, short=None):
        if key not in source:
            return ""
        value, conditions = source[key]
        return f"{short or key} {value}" + (f" [{conditions}]" if conditions and "시드" in conditions else "")

    def join(*parts):
        return " · ".join(p for p in parts if p)

    cost = [measured(d, k, k.split("(")[0] + ("(단독)" if "단독" in k else "(공유)"))
            for k in d if re.match(r"(?:8번 층|20번 층|전체 업데이트) 시간", k)]
    combined = [measured(d, k) for k in d if k.startswith(("선택 두 층 CUDA 시간(", "전체 CUDA 업데이트 시간("))]
    if len(combined) == 2:
        cost = combined
    if not cost:
        cost = [measured(d, k) for k in d if k.startswith("전체 시간(")]
    flops = measured(d, "전체 FLOPs", "학습 주요 FLOPs")
    capacity = measured(d, "두 단계 문맥 회상 64선택 정답률", "공개 Qwen 64선택")
    regular = measured(d, "WikiText-2 PPL")
    transfer = measured(i, "WikiText-2 PPL", "0.12_I WikiText-2 PPL")
    general_i = measured(i, "2Wiki F1", "0.12_I 2Wiki F1")
    ridge_scores = join(measured(ridge, "두 단계 중간·끝 동시 정답", "역할 제공"),
                        measured(ridge, "두 단계 공백 변경", "열쇠 앞 공백 제거"))
    bridge_score = measured(bridge, "두 단계 전체 어휘 정답률", "표준 Qwen 재조회")
    trained_ridge = measured(ridge, "두 단계 합성 Qwen 128선택 동시 정답", "실제 Qwen 128선택")
    cleanup = measured(clean, "두 단계 중간·끝 동시 정답", "29,200단어 사전")
    gate_qa = join(measured(gate, "HotpotQA F1"), measured(gate, "HotpotQA EM"))
    residual_qa = join(measured(residual, "HotpotQA F1"), measured(residual, "2Wiki F1"),
                       measured(residual, "같은 비용 좌표 회전 대비 HotpotQA F1", "같은 비용 회전 대조"))
    gate_lm = measured(gate, "WikiText-2 PPL", "0.12_K WikiText-2 PPL")
    residual_lm = measured(residual, "WikiText-2 PPL", "0.13_A WikiText-2 PPL")
    full = [measured(d, t) for t in ("PIQA acc", "ARC-Easy acc", "HellaSwag acc_norm", "ARC-Challenge acc_norm")]
    if not all((capacity, regular, flops, measured(i, "HotpotQA F1"), measured(small, "FineWeb PPL"))):
        return original
    values = {
        "학습 비용": (
            "0.7_E 단독 학습 시간 · GDN 1.000× → 1.074×",
            "길이 4,096·micro 8·cs103 단독에서 기준층 두 곳의 전체 학습 시간이 1.2배 기준을 충족했다. 공개 Qwen 0.11_D · " +
            join(*cost, flops) + ". 0.12_I · " + join(*(measured(i, k) for k in i if k.startswith("전체 시간("))) + ".",
            "공유 GPU 측정과 단독 판정을 구분한다. 1.2B 모양의 비용과 실제 성능은 따로 판정한다.",
            ("0.12_I",)),
        "표현 용량": (
            "훈련 MQAR · GDN 84.8% → 0.7_S 98.1% (+15.7%)",
            "학습한 64쌍 MQAR의 세 시드 차이 95% 하한은 +9.0%p다. 가중치를 고정한 0.12_J의 두 단계 문맥 회상 · " +
            join(capacity, measured(d, "두 단계 문맥 회상 64선택 정답률 1회 대비", "1회 직접 대조"),
                 measured(d, "두 단계 문맥 회상 원문·교환문 모두 정답률", "원문·교환문 모두 정답")) + "." + cache_exchange(mirror) + trained_cache_exchange(ranking, mirror) +
            (" 0.13_E 그래프 SFT · " + join(measured(trained, "두 단계 64선택 정답률"), measured(trained, "같은 가중치 한 번 대비 64선택 정답률")) + "." if trained else "") +
            (" 0.14_F · " + join(trained_ridge, ridge_scores) + "." if ridge_scores else "") +
            (" 0.14_K 역할 제공 재조회 · " + cleanup + "." if cleanup else "") +
            (" 0.14_A · " + bridge_score + "." if bridge_score else ""),
            "0.12_D의 앞 근거 선택은 무작위 좌표 30/128 → 맞춤 27/128(10% 낮음). " + route_result(mirror),
            ("0.12_D", "0.12_F", "0.12_J", "0.13_E", "0.13_F", "0.13_G", "0.13_H", "0.14_A", "0.14_B", "0.14_F", "0.14_K")),
        "배운 깊이 정답률": (
            join(measured(d, "HotpotQA F1"), measured(d, "2Wiki F1")),
            "0.11_D · " + join(measured(d, "방해문단 HotpotQA F1"), measured(d, "HotpotQA EM"), measured(d, "2Wiki EM"), measured(d, "2Wiki 정답 bpb")) +
            ". 0.12_H의 같은 가중치에서 · " + join(measured(d, "같은 가중치 HotpotQA F1", "HotpotQA F1"), measured(d, "같은 가중치 2Wiki F1", "2Wiki F1")) +
            ". 두 F1의 문항 짝 구간이 0을 포함했다. 0.12_I · " + join(measured(i, "HotpotQA F1"), measured(i, "HotpotQA 정답 bpb"), general_i) + "." +
            (" 0.12_K · " + gate_qa + "." if gate_qa else "") + (" 0.13_A · " + residual_qa + "." if residual_qa else ""),
            "0.12_I가 정답 bpb의 시드별 2% 감소 조건을 충족했다. 생성 F1과 겹치지 않는 질문에서의 전이는 별도로 판정한다.",
            ("0.12_C", "0.12_E", "0.12_H", "0.12_I", "0.12_K", "0.12_L", "0.12_M", "0.13_A")),
        "다른 구조와 비교": (
            measured(d, "외부 전체 어텐션 F1", "HotpotQA F1 · 외부 Qwen3 대비"),
            "Qwen3.5 자체의 표준 LoRA도 외부 Qwen3-0.6B보다 F1이 6.04% 높았다. 같은 Qwen3.5의 공식 전체 객관식 · " + join(*full) +
            ". 소형 0.8_J의 공식 네 과제 · " + measured(small, "객관식 4과제", "평균 acc_norm") + ".",
            "같은 예산의 0.11_E Transformer++와 GDN을 최종 세 시드로 비교한다. 1.2B·24B 토큰의 판정 시점은 사용자가 정한다.",
            ("0.11_I", "0.12_E", "0.12_H", "0.12_I")),
        "언어 모델 안의 이득": (
            join(measured(small, "FineWeb PPL", "0.8_J FineWeb PPL"), regular),
            "GDN과 같은 소형 조건 · " + measured(small, "SWDE·FDA·NQ 회상 bpb") + ". 0.12_E의 공개 Qwen · " +
            join(regular, measured(d, "WikiText-2 다음 토큰 정답률", "다음 토큰 정답률")) + ". 0.12_H의 같은 가중치 · " +
            measured(d, "같은 가중치 WikiText-2 PPL", "WikiText-2 PPL") + ". 두 시드의 PPL이 모두 올랐고 짝 구간도 악화 쪽이다." +
            (" " + transfer + "." if transfer else "") + (" " + gate_lm + "." if gate_lm else "") +
            (" " + residual_lm + "." if residual_lm else ""),
            "0.11_H는 6번의 추가 읽기가 7번 복원 이득의 원인이라는 가설을 기각했다. 공개 후보의 WikiText-2와 QA는 같은 체크포인트에서 따로 비교한다.",
            ("0.12_E", "0.12_H", "0.12_I", "0.12_K", "0.13_A")),
    }
    changed = []
    for line in original.splitlines(keepends=True):
        fields = [v.strip() for v in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if len(fields) == 8 and fields[0] in values:
            num, why, following, candidates = values[fields[0]]
            prior = re.findall(r"\d+\.\d+_[A-Z]", fields[7])
            versions = sorted(set([*prior, *candidates]), key=lambda t: (-int(t.split(".")[0]), -int(t.split(".")[1].split("_")[0]), t.split("_")[1]))
            line = "| " + " | ".join([*fields[:4], num, why, following.strip(), ", ".join(versions)]) + " |\n"
        changed.append(line)
    content = "".join(changed)
    if content != original:
        stamp = subprocess.check_output(["date", "+%F %T %Z"], text=True, env={**os.environ, "TZ": "Asia/Seoul"}).strip()
        content = re.sub(r"(?m)^근거 확인 시각 .+$", "근거 확인 시각 " + stamp, content, count=1)
    return content
