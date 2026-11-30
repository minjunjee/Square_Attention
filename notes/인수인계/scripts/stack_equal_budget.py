"""Match 0.10_C FineWeb validation points at equal tokens, major FLOPs and recorded wall time."""

import bisect
import hashlib
import math
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from stack_lm_flops import cost, draws


ARMS = {"GDN": ("0.8_J", "gdn"), "몸체": ("0.10_C", "stack_nowin"),
        "몸체+읽기": ("0.10_C", "stack_nowin_plain_hs2-4-8")}
STEPS = (286, 429, 572, 715, 858, 1001, 1144, 1287)
SECONDS = (3000, 6000, 9000, 12000, 14000)
EVAL = re.compile(r"^\s*eval step (\d+) val loss ([\d.]+)")
CLOCK = re.compile(r"^step (\d+)/2288 .*? t (\d+)s(?: hops (\d+))?$")
FRAME = "2288 steps x 256 seqs x 1024 tokens (1 GPU(s) x micro_bs 8 x accum 32), peak lr 0.003, warmup 45, 597073 chunks"
OUT = Path("notes/인수인계/agent_reports/0.10_C_같은_토큰_FLOPs_시간.md")


@dataclass
class Run:
    path: Path
    file_sha: str
    evals: dict
    clocks: dict
    petaflops: list

    def time_window(self, step):
        clocks = sorted(self.clocks)
        i, k = bisect.bisect_left(clocks, step)-1, bisect.bisect_right(clocks, step)
        if i < 0 or k == len(clocks):
            return None
        return self.clocks[clocks[i]], self.clocks[clocks[k]]

    def around(self, budget, mode):
        if mode == "flops":
            before = [step for step in self.evals if self.petaflops[step] <= budget + 1e-8]
            after = [step for step in self.evals if self.petaflops[step] >= budget - 1e-8]
        else:
            stamped = {s:self.time_window(s) for s in self.evals}
            before = [s for s,window in stamped.items() if window and window[1] <= budget]
            after = [s for s,window in stamped.items() if window and window[0] >= budget]
        if not before or not after:
            return None
        return max(before), min(after)


def read_runs(mirror):
    sample = draws(2288)
    runs = {}
    for arm, (tag, name) in ARMS.items():
        for seed in (0, 1):
            path = mirror / "run_logs" / tag.split("_")[0] / (tag + "_tok6e8") / f"{name}_s{seed}.log"
            raw = path.read_bytes()
            lines = raw.decode().splitlines()
            if FRAME not in lines:
                raise ValueError(f"Training frame mismatch in {path}")
            points, clocks = {}, {}
            for line in lines:
                m = EVAL.match(line)
                if m:
                    step, nll = int(m[1]), float(m[2])
                    if step in points and nll != points[step]:
                        raise ValueError(f"Conflicting validation at {step} in {path}")
                    points[step] = nll
                m = CLOCK.match(line)
                if m:
                    step, seconds = int(m[1]), int(m[2])
                    if step in clocks or clocks and seconds <= max(clocks.values()):
                        raise ValueError(f"Non-monotonic clock in {path}")
                    clocks[step] = seconds
                    if arm == "몸체+읽기" and int(m[3]) != sample[seed][step-1]:
                        raise ValueError(f"Hop draw mismatch in {path} at {step}")
            if not clocks or not points:
                raise ValueError(f"No clock or evaluation in {path}")
            work = [0.]
            for hop in sample[seed]:
                n = hop if arm == "몸체+읽기" else 1
                work.append(work[-1] + cost(n, arm != "GDN", True)[0]*32/1000)
            runs[arm,seed] = Run(path,hashlib.sha256(raw).hexdigest(),points,clocks,work)
    return runs


def fmt_change(ratio):
    pct = 100*(ratio-1)
    return ("+" if pct>0 else "−" if pct<0 else "") + f"{abs(pct):.3f}%"


def pack(runs, choices, arm):
    pairs = [choices[arm,s] for s in (0,1)]
    if any(p is None for p in pairs):
        return None,"후행 실측 대기"
    ends = [(lo,hi) for lo,hi in pairs]
    low = [min(runs[arm,s].evals[k] for k in ends[s]) for s in (0,1)]
    high = [max(runs[arm,s].evals[k] for k in ends[s]) for s in (0,1)]
    bounds=(math.exp(statistics.mean(low)),math.exp(statistics.mean(high)))
    def span(x,y):return str(x) if x==y else f"{x}–{y}"
    steps_by_seed=[span(*e) for e in ends]
    step_label=steps_by_seed[0] if steps_by_seed[0]==steps_by_seed[1] else "/".join(steps_by_seed)
    a,b=bounds
    return bounds,f"{a:.2f}" + (f"–{b:.2f}" if abs(b-a)>.000001 else "") + f" ({step_label})"


def diff(candidate,reference):
    if not candidate or not reference:
        return "후행 실측 대기"
    return fmt_change(candidate[0]/reference[1]) + (" ~ " + fmt_change(candidate[1]/reference[0]) if candidate[0]!=candidate[1] or reference[0]!=reference[1] else "")


def table(runs,mode):
    labels,sections=[],[]
    if mode in ("steps","flops"):
        budgets=[(s, runs["GDN",0].petaflops[s]) for s in STEPS]
    else:
        budgets=[(s,s) for s in SECONDS]
    for step,budget in budgets:
        choices={key:(step,step) if mode=="steps" and step in run.evals else
                 None if mode=="steps" else run.around(budget,mode) for key,run in runs.items()}
        values={arm:pack(runs,choices,arm) for arm in ARMS}
        (base,btxt),(body,stxt),(hop,htxt)=values.values()
        unit = f"{step:,} / {step*262144/1e6:.2f}M" if mode=="steps" else f"{budget:.2f} PF ({step}걸음)" if mode=="flops" else f"{budget:,}초"
        labels.append(f"| {unit} | {btxt} | {stxt} | {htxt} | {diff(body,base)} | {diff(hop,base)} | {diff(hop,body)} |")
    return labels


def break_even(runs):
    lines=[]
    for s in STEPS:
        data=[r for r in (runs["몸체+읽기",0],runs["몸체+읽기",1]) if s in r.evals]
        if len(data)!=2:
            continue
        trial=statistics.mean(r.evals[s] for r in data)
        common=sorted(set(runs["GDN",0].evals)&set(runs["GDN",1].evals))
        next_step=next((t for t in common if t>=s and statistics.mean(runs["GDN",seed].evals[t] for seed in (0,1))<=trial),None)
        if next_step is None:continue
        prior=common[common.index(next_step)-1] if common.index(next_step)>0 else 0
        g=[runs["GDN",seed].time_window(next_step) for seed in (0,1)]
        h=[runs["몸체+읽기",seed].time_window(s) for seed in (0,1)]
        if None in g or None in h:continue
        gt=[statistics.mean(w[k] for w in g) for k in (0,1)]
        ht=[statistics.mean(w[k] for w in h) for k in (0,1)]
        lines.append(f"| {s} | {math.exp(trial):.2f} | {prior}–{next_step} | {(next_step/s-1)*100:.1f}% | {gt[0]:,.0f}–{gt[1]:,.0f} | {ht[0]:,.0f}–{ht[1]:,.0f} |")
    return lines


def report(mirror):
    runs=read_runs(mirror)
    now=subprocess.check_output(["date","+%Y-%m-%d %H:%M:%S %Z"],text=True).strip()
    lines=["# 0.10_C의 같은 토큰·FLOPs·경과시간 비교","",f"{now} cs103 원로그. 고정된 시드 0·1에서 GDN, 창 없는 몸체, 그 몸체의 2·6번 층에만 추가 읽기를 넣은 모델을 비교했다. 모두 한 걸음 262,144토큰이다. PPL은 각 시드의 검증 손실을 평균한 뒤 지수화했다. 아래의 상대 변화는 음수일수록 좋다.",""]
    sections=[("steps","같은 걸음·같은 토큰","걸음 / 누적 토큰"),("flops","같은 누적 주요 학습 FLOPs","GDN 누적 예산"),("seconds","같은 실제 경과시간","각 실행의 경과시간")]
    for mode,title,head in sections:
        lines+=["## "+title,""]
        if mode=="flops":
            lines+=["기존 산식에서 순전파와 역전파의 주요 연산을 세었다. 1 PF는 10¹⁵ FLOPs다. 실제 장치의 명령 수와 차이가 있을 수 있다. 매 걸음 micro 8·누적 32회, GDN과 몸체의 비용은 고정이고 추가 읽기는 각 시드의 실제 2·4·8회 추첨을 반영했다. 각 10걸음에 남은 읽기 횟수가 추첨표와 일치함을 확인했다. [산식](../scripts/stack_lm_flops.py)",""]
        if mode=="seconds":
            lines+=["원로그에 10걸음마다 기록된 훈련 시작 이후 경과초를 사용했다. 기록에는 평가와 당시 다른 프로세스의 간섭이 들어 있다. 두 시드에서 표시된 검증이 예산 이전에 이미 끝났거나 이후에 시작되는지 양옆 시간 로그로 확인했다. 두 시간 로그 사이에 예산이 걸치면 그 검증점은 양쪽에서 건너뛰었다. 단독 GPU 성능 비교는 별도다.",""]
        lines += [f"| {head} | GDN PPL (걸음) | 몸체 PPL (걸음) | 몸체+읽기 PPL (걸음) | 몸체 대 GDN | 몸체+읽기 대 GDN | 추가 읽기 대 몸체 |","|---|---:|---:|---:|---:|---:|---:|"]+table(runs,mode)+[""]
    lines += ["## 속도 차가 토큰당 이득을 지우는 지점","","추가 읽기 모델의 해당 걸음 PPL 이상으로 좋아진 최초의 후속 GDN 검증점과 직전점을 찾았다. 정확한 교차 걸음은 두 검증 사이에 있다. 오른쪽의 시간 구간은 검증 앞뒤의 실제 시간 로그를 두 시드에 평균한 것이다. ‘추가 걸음’은 같은 PPL에 도달하는 데 GDN에 필요할 수 있는 최대 추가 걸음 수를 해당 후보 걸음으로 나눈 값이다.","","| 후보 걸음 | 후보 PPL | GDN 교차 전·후 걸음 | GDN 추가 걸음 상한 | 그 후속 GDN 검증 (초) | 후보 검증 (초) |","|---:|---:|---:|---:|---:|---:|"]+break_even(runs)
    common=set.intersection(*(set(r.evals) for r in runs.values()))
    single=[]
    for seed in (0,1):
        newest=sorted(set.intersection(*(set(runs[arm,seed].evals) for arm in ARMS))-common)
        if not newest:continue
        t=newest[-1]
        g,b,h=[math.exp(runs[arm,seed].evals[t]) for arm in ARMS]
        single.append(f"| {seed} | {t:,} | {g:.3f} | {b:.3f} | {h:.3f} | {fmt_change(h/g)} | {fmt_change(h/b)} |")
    if single:
        lines+=["","## 두 시드 공통점 뒤의 단일 시드","","세 모델의 같은 걸음이 모두 있는 최신 시드별 기록이다. 두 시드 판정에 합치지 않았다.","","| 시드 | 걸음 | GDN | 몸체 | 몸체+읽기 | 읽기 모델 대 GDN | 읽기 대 몸체 |","|---:|---:|---:|---:|---:|---:|---:|"]+single
    lines+=["","## 범위와 원자료","","보간하지 않았다. 범위는 두 실제 인접 검증점이 낸 값이고 신뢰구간이 아니다. 시드의 걸음 범위가 다르면 시드 0 / 1 순으로 적었다. 두 모델이 모두 범위를 가질 때 비교 열은 각 시드의 두 끝 값에서 좋은 쪽과 나쁜 쪽을 각각 조합한 보수적 끝점 비교다. 검증 사이의 실제 학습 곡선은 위 범위 밖으로도 움직일 수 있다. FLOPs·시간 표의 숫자 차이는 해당 방식의 직접 측정과 예산에 맞는 검증점 해상도를 함께 읽어야 한다.","","| 모델·시드 | 마지막 검증 걸음 | 마지막 시간 로그 (걸음 / 초) | 확인 시점 원로그 SHA256 (12자리) |","|---|---:|---:|---|"]
    import os
    for (arm,seed),r in runs.items():
        k=max(r.clocks); path=os.path.relpath(r.path,OUT.parent)
        lines.append(f"| [{arm} s{seed}]({path}) | {max(r.evals):,} | {k:,} / {r.clocks[k]:,} | {r.file_sha[:12]} |")
    lines+=["","[토큰·걸음 및 시간 재산출 코드](../scripts/stack_equal_budget.py)",""]
    return "\n".join(lines)


if __name__=="__main__":
    if len(sys.argv)>1:
        raise SystemExit("Run in the project root without arguments.")
    OUT.write_text(report(Path("backup/cs103")))
