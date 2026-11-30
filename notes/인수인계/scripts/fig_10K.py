"""0.10_K structure diagram (kit style, from fig_10B.py): 0.8_J gdn, 0.9_H plain_810 (control), pow_810, clean_810 at layers 8, 10.
Usage: python3 fig_10K.py <out.svg> [preview.png]"""
import sys
from kit import *

W, H = 480, 420
f = Fig(W, H)

# ---- the 12-layer model strip
f.text(8, 12, "12층 모델", size=9, w="bold")
f.text(8 + f.width("12층 모델", 9, "bold") + 6, 12,
       "은닉 768 · head 6개 × 128 · 실제 글 6억 token (2,288 step) · seed 0, 1 · 0.8_J와 같은 학습 설정", size=7.5, c=SUB)
CW_, CH_, GAP = 30, 16, 3
x0, y0 = 8, 24
kinds = ["G", "G", "G", "A", "G", "G", "G", "A", "X", "G", "X", "A"]
for i, k in enumerate(kinds):
    x = x0 + i * (CW_ + GAP)
    if k == "X":
        b = f.rect(x, y0, CW_, CH_, fc=ORF, ec=OR, lw=1.0, ls=(0, (2.2, 1.4)))
    elif k == "A":
        b = f.rect(x, y0, CW_, CH_, fc=BLF, ec=BL, lw=0.7)
    else:
        b = f.rect(x, y0, CW_, CH_, fc=FILL, ec=EDGE, lw=0.7)
    f.text(x + CW_ / 2, y0 + CH_ / 2, str(i), size=8, c=OR if k == "X" else INK, w="bold" if k == "X" else "normal", ha="center", box=b, pad=1)
lx = x0 + 12 * (CW_ + GAP) + 6
for j, (fc, ec, ls, lab) in enumerate(((FILL, EDGE, "-", "Gated DeltaNet"), (BLF, BL, "-", "어텐션"),
                                       (ORF, OR, (0, (2.2, 1.4)), "읽기 층 (8, 10)"))):
    yy = y0 - 3 + j * 9.5
    f.rect(lx, yy, 7, 7, fc=fc, ec=ec, lw=0.7, ls=ls)
    f.text(lx + 11, yy + 3.6, lab, size=7.5, c=SUB)

# ---- the ladder
XN, XP, XM, XR, XB = 8, 92, 132, 254, 398
WP, WM, WR = 30, 112, 136
f.text(XN, 64, "층 8과 10의 섞는 층", size=9, w="bold")
f.rect(XN + f.width("층 8과 10의 섞는 층", 9, "bold") + 10, 60, 7, 7, fc=ORF, ec=OR, lw=0.7)
f.text(XN + f.width("층 8과 10의 섞는 층", 9, "bold") + 21, 64, "바로 위 행에서 바뀐 곳", size=7.5, c=SUB)
HY = 82
f.text(XP + WP / 2, HY, "투영", size=8, c=SUB, ha="center")
f.text(XM + WM / 2, HY, "키·값·질문 만들기", size=8, c=SUB, ha="center")
f.text(XR + WR / 2, HY, r"읽기 (상태 $S_t$, 쓰기는 모두 같다)", size=8, c=SUB, ha="center")
f.text(XB, HY, "차이로 가르는 몫", size=8, c=SUB)
f.line([(XN, HY + 7), (W - 8, HY + 7)], c="#d5d9de", lw=0.6)

RH, RG, RY = 40, 8, 96
rows = [
    ("기존 층", "gdn (0.8_J 실행)"),
    ("대조: 지금 읽기", "plain_810 (0.9_H 실행)"),
    ("S만 읽기", "pow_810"),
    ("+ 걸음마다 정리", "clean_810"),
]
MIX_T = r"$\mathrm{norm}\,\Sigma_{j=0}^{11}\, w_{h,j}\,(\cdot)_{t-j}$"
MIX_C = r"$\mathrm{norm}\,\Sigma_{j=0}^{11}\, w_{h,j}\,c_{t-j}$"
READN = r"$o_0+g\,\Vert o_0\Vert\,\mathrm{unit}((I+S_t)^n q_t)$"
READS = r"$o_0+αg\,\Vert o_0\Vert\,y_n,\ y\leftarrow \mathrm{unit}(S_t y)$"
READC = r"$o_0+αg\,\Vert o_0\Vert\,y_n,\ y\leftarrow C(\mathrm{unit}(S_t y))$"
cells = {   # row -> (proj three?, proj changed, mix text, mix sub, mix changed, read text, read sub, read changed)
    0: (True, False, r"$\mathrm{SiLU}(\mathrm{conv}_4(\cdot))$", "채널마다 최근 4 token", False, r"$o_0=S_t q_t/\sqrt{d}$", "한 번 읽기", False),
    1: (True, False, r"$\mathrm{SiLU}(\mathrm{conv}_4(\cdot))$", "기존 층의 q, k, v 그대로", False, READN, r"학습 $n\in\{2,4,8\}$ 뽑기, 시험 8 · 정리 없음", True),
    2: (False, True, MIX_C, r"같은 코드 $c=Wx$ (k는 한 칸 앞)", True, READS, r"$I$ 없이 $S$만 · $n$은 위와 같다 · 정리 없음", True),
    3: (False, False, MIX_C, "위와 같다", False, READC, r"걸음마다 정리 $C$ · $n$은 위와 같다", True),
}
centres = []
for r, (kor, code) in enumerate(rows):
    y = RY + r * (RH + RG)
    yc = y + RH / 2
    centres.append(yc)
    three, pch, mt, ms, mch, rt, rs, rch = cells[r]
    f.text(XN, yc - 6, kor, size=8.5, w="bold")
    f.text(XN, yc + 7, code, size=6.6, c=MUTE)
    if three:
        for k, nm in enumerate(("q", "k", "v")):
            bb = f.rect(XP, y + k * 14, WP, 12, fc=FILL, ec=EDGE, lw=0.6)
            f.text(XP + WP / 2, y + k * 14 + 6, rf"$W_{nm}$", size=8, ha="center", box=bb, pad=1)
    else:
        bb = f.rect(XP, y, WP, RH, fc=ORF if pch else FILL, ec=OR if pch else EDGE, lw=0.8 if pch else 0.6)
        f.text(XP + WP / 2, yc, r"$W$", size=9, ha="center", box=bb, pad=1)
    bm = f.rect(XM, y, WM, RH, fc=ORF if mch else "white", ec=OR if mch else EDGE, lw=0.8 if mch else 0.6)
    f.text(XM + WM / 2, yc - 7, mt, size=8.5, c=INK if (mch or r == 0) else MUTE, ha="center", box=bm)
    f.text(XM + WM / 2, yc + 9, ms, size=7.5, c=SUB if (mch or r == 0) else MUTE, ha="center", box=bm)
    br = f.rect(XR, y, WR, RH, fc=ORF if rch else "white", ec=OR if rch else EDGE, lw=0.8 if rch else 0.6)
    f.text(XR + WR / 2, yc - 7, rt, size=8.5, c=INK if (rch or r == 0) else MUTE, ha="center", box=br)
    f.text(XR + WR / 2, yc + 9, rs, size=7.5, c=SUB if (rch or r == 0) else MUTE, ha="center", box=br)
    for xa, xb in ((XP + WP, XM), (XM + WM, XR)):
        f.arrow([(xa + 1, yc), (xb - 1, yc)], head=3.6, hw=1.5)

# brackets between neighbouring rows: the difference each pair isolates (report only, except the multi-hop clause)
labels = [("긴 기억에서", "지금 읽기 (참고)", False), ("읽기 고침의 몫", "(보고만)", False), ("정리의 몫", "(조항)", True)]
for i, (l1, l2, crit) in enumerate(labels):
    ya, yb = centres[i] + 3, centres[i + 1] - 3
    f.bracket(XB + 2, ya, yb)
    ym = (ya + yb) / 2
    col = OR if crit else SUB
    f.text(XB + 8, ym - 5.5, l1, size=7.5, c=col, w="bold" if crit else "normal")
    f.text(XB + 8, ym + 5.5, l2, size=7.5, c=col, w="bold" if crit else "normal")

yf = RY + 4 * (RH + RG) + 6
f.line([(XN, yf - 4), (W - 8, yf - 4)], c="#d5d9de", lw=0.6)
f.text(XN, yf + 8, r"정리 $C(y)_t=\mathrm{unit}(\Sigma_{j\leq t}\,\mathrm{softmax}_j(\tau_h\langle y_t, k_j\rangle)\,k_j)$, $k$ = 그 층의 같은 코드 키 (자리 $t$까지), $\tau_h$는 20에서 시작해 배움.",
       size=7.2, c=OR)
f.text(XN, yf + 22, "두 고친 읽기의 head별 배율 α는 0에서 시작한다. 걸음마다 정리하는 행은 매번 과거 키 전체를 읽는다.",
       size=7.2, c=SUB)
f.text(XN, yf + 36, "근거 (0.10_A): 완벽한 기억 4걸음 정확히 (I + S) 0.000, S·정리 1.000 · 2·6번 층은 2~12 token, 8~10번 층은 160~520 token 기억.",
       size=7.2, c=SUB)
f.text(XN, yf + 51, r"규칙: $d_s$ = L(행, seed $s$) − L(0.8_J gdn, seed $s$), step 2288의 최종 검증 손실 (검증 조각 3,906개).", size=7.5, c=INK, w="bold")
f.text(XN, yf + 64, r"채택: $d_0$ ≤ −0.0202이고 $d_1$ ≤ −0.0202 (perplexity 2% 이상 낮음) · 그 밖은 기각.", size=7.2, c=INK)
f.text(XN, yf + 77, r"조항: clean_810 − pow_810이 두 seed 모두 < −0.005이면 “오래 기억하는 층에서 정리가 돕는다”.", size=7.2, c=OR)
f.text(XN, yf + 90, "보고: clean_810 − 0.10_B 2·6번 정리 행 (자리의 몫) · 회상: 드문 짝 손실, 문맥 안 회상 bpb (0.10_H R·W).", size=7.2, c=SUB)
f.text(XN, yf + 103, "step 1001: 계획 노트 14절 이른 규칙 (순서·멈춤에만) · 비용 (gdn 대비 step 시간, 목표 1.2배 이하)은 적기만 한다.", size=7.2, c=SUB)
print("bottom", yf + 103, "of", H)

ok = f.check("0.10_K")
if len(sys.argv) > 2:
    f.fig.savefig(sys.argv[2], format="png", facecolor="white", dpi=200)
f.save(sys.argv[1])
sys.exit(0 if ok else 1)
