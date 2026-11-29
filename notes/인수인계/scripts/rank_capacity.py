"""Verified score pairs for the trained counterfactual graph task, with 64 graph IDs per seed."""
from pathlib import Path
import hashlib
import json
from statistics import mean


def capacity_scores(mirror):
    books = list(Path("code/0.13").glob("0.13_E *.ipynb"))
    if len(books) != 1:
        return {}
    notebook_sha = hashlib.sha256(books[0].read_bytes()).hexdigest()
    folder = mirror / "results/sft_0.13_E"
    report_path = folder / f"paired_answer_{notebook_sha[:8]}.json"
    if not report_path.is_file():
        return {}
    report = json.loads(report_path.read_bytes())
    if report.get("sha") != notebook_sha or len(report.get("source",{})) != 6:
        return {}
    times = {}
    for arm in ("all_lora","plain","square"):
        arm_times = []
        for seed in (0,1):
            source=report["source"].get(f"answer_{arm}_s{seed}",{})
            raw = folder / "answer" / f"{arm}_s{seed}_e00f3ace_{notebook_sha[:8]}.json"
            if not raw.is_file() or hashlib.sha256(raw.read_bytes()).hexdigest()!=source.get("sha"):
                return {}
            rec=json.loads(raw.read_bytes())
            if (rec["row"],rec["seed"],rec["objective"],rec["notebook_sha"],rec["steps"],rec["mode"],rec["host"],rec["gpu"],
                rec["train_manifest"],rec["j_manifest"],rec["dev_manifest"],len(rec["recall"]),len(rec["items"])) != (
                arm,seed,"answer",notebook_sha,64,"train","aiclass","NVIDIA RTX PRO 6000 Blackwell Server Edition",
                report["training"],report["J"],report["Hotpot"],512,128):
                return {}
            arm_times.append(rec["step_time_s"])
        times[arm] = mean(arm_times)
    out = {}
    for arm,name in (("answer_all_lora","같은 SFT 표준 LoRA"),("answer_plain","별도 학습 한 번"),("frozen_first","같은 가중치 한 번")):
        contrast=report["contrasts"]["answer_square_vs_"+arm]
        for m,label in (("closed_correct","64선택 정답률"),("open_correct","전체 어휘 정답률"),("closed_pair","64선택 두 답 모두"),
                        ("open_pair","전체 어휘 두 답 모두")):
            record=contrast["64/2"][m]
            col=2 if arm=="answer_all_lora" else 4
            title="두 단계 "+label if col==2 else name+" 대비 "+label
            out[col,title]=(2,"acc",record["candidate"],record["reference"],64,"그래프",name)
        if arm=="answer_all_lora":
            for m,title in (("f1","HotpotQA F1"),("em","HotpotQA EM"),("bpb","HotpotQA 정답 bpb")):
                r=contrast["Hotpot"][m]
                out[5 if m=="bpb" else 3,title]=(2,m,r["candidate"],r["reference"],128,"문항",name)
    out[1,"전체 업데이트 시간(공유)"]=(2,"time_ratio",times["square"],times["all_lora"],64,"걸음","같은 SFT 표준 LoRA")
    return out
