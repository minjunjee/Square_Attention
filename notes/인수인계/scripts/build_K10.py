"""Builds code/0.10/0.10_K from 0.10_B (sha256 c55e3379...). Static text edits only; every replacement must match exactly once."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path("/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Square_Attention")
SRC = REPO / "code/0.10/0.10_B 묶은 코드와 걸음마다 정리.ipynb"
DST = REPO / "code/0.10/0.10_K 오래 기억하는 층에서 정확한 읽기.ipynb"
CELL0 = Path(sys.argv[1]).read_text()
raw = SRC.read_bytes()
assert hashlib.sha256(raw).hexdigest().startswith("c55e3379"), "source notebook changed"
nb = json.loads(raw)
cells = [''.join(c["source"]) for c in nb["cells"]]


def rep(i, old, new, count=1):
    n = cells[i].count(old)
    assert n == count, (i, n, old[:120])
    cells[i] = cells[i].replace(old, new)


# ---- cell 0: the question, rows and rules of 0.10_K
cells[0] = CELL0
# ---- cell 2
rep(2, 'VERSION = "0.10_B"\nNOTEBOOK = "code/0.10/0.10_B 묶은 코드와 걸음마다 정리.ipynb"',
    'VERSION = "0.10_K"\nNOTEBOOK = "code/0.10/0.10_K 오래 기억하는 층에서 정확한 읽기.ipynb"')

# ---- cell 13 (launcher): rows only, plus the controls read from other notebooks
rep(13, "# Jupyter에서 열면 RUN_HERE = True로 바꿀 때만 돈다.\nTAG = VERSION",
    "# 0.10_K (0.10_B sha256 c55e3379를 복사, 행 설정만 바꿈; main 2026-11-29 22:3x): 0.10_A에서 지금 읽기 (I + S)^n은 완벽한 기억에서도\n"
    "#   4걸음을 0% 맞혔고 S만 읽기와 걸음마다 정리는 100%였다(A부). 또 2·6번 층의 기억은 2~12 token 안에 잊고 8~10번 층에는\n"
    "#   160~520 token 가는 head가 있다(B부). 그래서 0.10_B의 정확한 읽기 두 행을 0.9_H가 plain_810에 쓴 방법(행 플래그 끝의\n"
    "#   --square_layers 8,10이 DESIGN_FLAGS의 2,6을 이긴다)으로 8·10번 층에 둔다. 행: clean_810(0.10_B square_clean_noaux + 8·10),\n"
    "#   pow_810(0.10_B square_pow_noaux + 8·10). 판정의 기존 층은 0.8_J의 gdn 실행 기록이다(CTRL, 결과 칸). 0.7_B gdn 기록은 띄우기 전\n"
    "#   설정 확인(gdn_reuse; 코드가 같음이 확인된 기록)으로만 남긴다. 0.9_H plain_810, 0.10_B square_clean_noaux·square_pow_noaux는\n"
    "#   CTRL로 읽어 보고만 한다(이 노트북에서 학습하지 않는다).\n"
    "# Jupyter에서 열면 RUN_HERE = True로 바꿀 때만 돈다.\nTAG = VERSION")
old_rows_start = cells[13].index("ROWS = {\n")
old_rows_end = cells[13].index('assert all(ROWS[r]["flags"] == f for r, f in T09_FLAGS.items()), f"{TAG}: the flags of {list(T09_FLAGS)} differ from 0.9_T\'s"\n')
old_rows_end += len('assert all(ROWS[r]["flags"] == f for r, f in T09_FLAGS.items()), f"{TAG}: the flags of {list(T09_FLAGS)} differ from 0.9_T\'s"\n')
cells[13] = cells[13][:old_rows_start] + '''# 0.10_K: 0.10_B's two exact-read rows, character for character (0.10_B sha256 c55e3379), moved to layers 8 and 10 the way 0.9_H moved
# its plain_810 (a later --square_layers wins over DESIGN_FLAGS' 2,6; main parses the flags in order)
B10_FLAGS = {"square_pow_noaux": f"--variant square {PURE_S} {NOAUX}",
             "square_clean_noaux": f"--variant square {PURE_S} {NOAUX} {CLEAN}"}
assert B10_FLAGS == {
    "square_pow_noaux": "--variant square --square_identity 0 --hop_aux 0.0 --hop_aux_on rand --hop_aux_frac 0.05 --hops_sample 2,4,8 --tap_attn 0",
    "square_clean_noaux": ("--variant square --square_identity 0 --hop_aux 0.0 --hop_aux_on rand --hop_aux_frac 0.05 --hops_sample 2,4,8 "
                           "--tap_attn 0 --hop_clean 20.0")}, f"{TAG}: the flags differ from 0.10_B's rows"
LAYERS_810 = "--square_layers 8,10"                             # 0.9_H plain_810's placement: the GDN layers with the longest memory (0.10_A Part B)
ROWS = {
    "gdn":       dict(group=1, seeds=(), mem="gdn", flags="--variant gdn", design={}, b07="gdn"),
    "clean_810": dict(group=1, seeds=LAUNCH_SEEDS, mem="clean_810", flags=f"{B10_FLAGS['square_clean_noaux']} {LAYERS_810}",
                      design=dict(square_identity=0, hops_sample="2,4,8", hop_clean=CLEAN_TAU), b07=None),
    "pow_810":   dict(group=1, seeds=LAUNCH_SEEDS, mem="pow_810", flags=f"{B10_FLAGS['square_pow_noaux']} {LAYERS_810}",
                      design=dict(square_identity=0, hops_sample="2,4,8"), b07=None),
}
''' + cells[13][old_rows_end:]
rep(13, '''REF_ROW = "square_final_noaux"                                # the reference row: the (I + S) multi-hop read without the cleanup (reported against gdn)
POW_ROW = "square_pow_noaux"                                    # v2: the pure-S read without the cleanup (the cleanup clauses compare with it)
JUDGED = ("square_pow_noaux", "square_clean_noaux", "square_clean2_noaux")   # the rows of the pre-registered rule against BASE (cell 0, section 2)
CLEAN_ROWS = ("square_clean_noaux", "square_clean2_noaux")      # the rows with the per-hop cleanup, also against POW_ROW
TRAINED = (REF_ROW, *JUDGED)                                    # the rows this notebook trains''',
    '''REF_ROW = None                                                  # 0.10_K: no reference row trained here (the (I + S) read at 8·10 is 0.9_H's plain_810, a control)
POW_ROW = "pow_810"                                             # the pure-S read at 8·10 without the cleanup (the cleanup clause compares with it)
JUDGED = ("clean_810", "pow_810")                               # the rows of the pre-registered rule against BASE (0.8_J's gdn; cell 0, section 2)
CLEAN_ROWS = ("clean_810",)                                     # the row with the per-hop cleanup, also against POW_ROW
TRAINED = JUDGED                                                # the rows this notebook trains''')
rep(13, '''assert len(ORDER_ALL) == len(TRAINED) * len(LAUNCH_SEEDS)''',
    '''assert all(row_flag == "8,10" for row_flag in (ROWS[r]["flags"].split()[-1] for r in TRAINED)), "0.10_K: every trained row reads at 8,10"
assert len(ORDER_ALL) == len(TRAINED) * len(LAUNCH_SEEDS)''')
rep(13, '''    """The design flags a row's records carry: DESIGN with the row's own values (square_final_noaux carries 0.7_B's switch values
    hops_sample 2,4,8 and tap_attn 0; square_pow_noaux also square_identity 0; square_clean_noaux square_identity 0 and hop_clean 20;
    square_clean2_noaux square_identity 0, hops_r 1, no draw, hop_clean 20) and the chain share mix_hop 0.05 (in every record's args)."""''',
    '''    """The design flags a row's records carry: DESIGN with the row's own values (pow_810: square_identity 0 and hops_sample 2,4,8;
    clean_810: also hop_clean 20) and the chain share mix_hop 0.05 (in every record's args). --square_layers is not a design flag:
    the records carry it in args and this tag holds only the 8·10 rows."""''')
rep(13, '''        why = [f"{k}: {r} {getattr(row_args(r, s), k)!r} != gdn {getattr(g, k)!r}" for r in TRAINED for k in SAME_KEYS
               if getattr(row_args(r, s), k) != getattr(g, k)]''',
    '''        why = [f"{k}: {r} {getattr(row_args(r, s), k)!r} != gdn {getattr(g, k)!r}" for r in TRAINED for k in SAME_KEYS
               if k != "square_layers" and getattr(row_args(r, s), k) != getattr(g, k)]   # 0.10_K: the rows read at 8,10 on purpose''')
rep(13, '''          + ", ".join(f"s{s} {ok[s]['val_loss']:.4f}" for s in sorted(ok)), flush=True)
''', '''          + ", ".join(f"s{s} {ok[s]['val_loss']:.4f}" for s in sorted(ok)), flush=True)
    ok8, bad8 = ctrl_records(BASE, LAUNCH_SEEDS)                # 0.10_K: the judged baseline, 0.8_J's gdn (said, never blocks training)
    print(f"{TAG}: 판정 기준 0.8_J gdn: " + (", ".join(f"s{s} {ok8[s]['val_loss']:.4f}" for s in sorted(ok8)) or "짝 없음")
          + ("" if not bad8 else f"; 경고: 짝이 되지 않는 seed {sorted(bad8)} ({bad8}), 결과 칸이 그 seed의 규칙을 보지 못한다"), flush=True)


# ---- 0.10_K: the controls read from other notebooks' finished run records, never trained here (cell 0, section 3). The judged
# baseline gdn is 0.8_J's gdn (main 2026-11-29 22:3x); 0.7_B's gdn above stays the launch gate only. A control pairs only when it is a
# finished, full-length (2,288 step), non-smoke run of that tag, row and seed, written by that notebook, on this notebook's data
# folder, with its per-chunk validation file, without the extra loss, and with every SAME_KEYS argument and the variant equal to
# this notebook's row `like` (row_args) but the keys in `free` (eval_bs: 0.9_H evaluates in batches of 8; square_layers: 0.10_B
# reads at 2·6); `sq` also asks the model keys SQ_KEYS + hop_clean (0.10_B's rows differ from ours in the layers alone).
CTRL = {
    "gdn": dict(tag="0.8_J", notebook="code/0.8/0.8_J 기존 층에 여러 번 읽기만 더한 언어 모델.ipynb", row="gdn", like="gdn",
                free=(), sq=False),
    "plain_810@0.9_H": dict(tag="0.9_H", notebook="code/0.9/0.9_H 여러 번 읽기를 넣는 층 옮기기.ipynb", row="plain_810",
                            like="clean_810", free=("eval_bs",), sq=False),
    "clean_26@0.10_B": dict(tag="0.10_B", notebook="code/0.10/0.10_B 묶은 코드와 걸음마다 정리.ipynb", row="square_clean_noaux",
                            like="clean_810", free=("square_layers",), sq=True),
    "pow_26@0.10_B": dict(tag="0.10_B", notebook="code/0.10/0.10_B 묶은 코드와 걸음마다 정리.ipynb", row="square_pow_noaux",
                          like="pow_810", free=("square_layers",), sq=True),
}
CTRL_SQ_KEYS = SQ_KEYS + ("hop_clean",)


def ctrl_problems(rec, key, seed):
    """Why the record `rec` does not pair as control `key` at `seed` (an empty list when it does; CTRL above)."""
    c, a = CTRL[key], rec.get("args") or {}
    mine = row_args(c["like"], seed)
    out = []
    if rec.get("tag") != c["tag"] or rec.get("row") != c["row"] or rec.get("seed") != seed or rec.get("notebook") != c["notebook"]:
        out.append(f"tag/row/seed/notebook {rec.get('tag')}/{rec.get('row')}/{rec.get('seed')}/{rec.get('notebook')}")
    if rec.get("smoke") or rec.get("steps") != rec.get("steps_planned") or rec.get("steps") != STEPS:
        out.append(f"steps {rec.get('steps')}/{rec.get('steps_planned')} (want {STEPS}, not smoke)")
    d, mine_d = Path(str(rec.get("data", ""))), data_dir(mine)
    if (d.name, d.parent.name) != (mine_d.name, mine_d.parent.name):
        out.append(f"data {rec.get('data')} (want {mine_d})")
    if not rec.get("val_chunks"):
        out.append("no per-chunk validation file in the record")
    if float(a.get("hop_aux") or 0.0) != 0.0:
        out.append(f"hop_aux {a.get('hop_aux')} (want 0)")
    keys = ("variant",) + tuple(k for k in SAME_KEYS if k not in c["free"]) + (CTRL_SQ_KEYS if c["sq"] else ())
    out += [f"{k} {a.get(k, '(missing)')!r} != {getattr(mine, k)!r}" for k in keys if a.get(k, "(missing)") != getattr(mine, k)]
    if key == "plain_810@0.9_H" and not (a.get("tie_kv") == 0 and a.get("square_identity") == 1 and a.get("hops_sample") == "2,4,8"):
        out.append(f"tie_kv/square_identity/hops_sample {a.get('tie_kv')}/{a.get('square_identity')}/{a.get('hops_sample')} (want 0/1/2,4,8)")
    return out


def ctrl_records(key, seeds):
    """{seed: record} of control `key` at `seeds` that pass ctrl_problems, and {seed: [problems]} for the others (no record:
    ['no record']). The last full-length record of a (tag, row, seed) is the one read."""
    c, found = CTRL[key], {}
    for r in (r for p in RUNS_FILES for r in load_jsonl(p)):
        if r.get("tag") == c["tag"] and r.get("row") == c["row"] and r.get("seed") in seeds and not r.get("smoke") \\
                and r.get("steps") == r.get("steps_planned"):
            found[r["seed"]] = r
    ok, bad = {}, {}
    for s in seeds:
        why = ctrl_problems(found[s], key, s) if s in found else ["no record"]
        (bad if why else ok)[s] = why or found[s]
    return ok, bad
''')
rep(13, '(e.g. square0_noaux,square_final_noaux)', '(e.g. clean_810,pow_810)')

# ---- cell 15 (results): the controls, the rule of 0.10_K, plain names, the figure
rep(15, '''ROW_NAMES = list(ROWS)                                          # table order: gdn (0.7_B's runs), square_final_noaux, square_clean_noaux, square_clean2_noaux''',
    '''ROW_NAMES = list(ROWS)                                          # table order: gdn (0.8_J's runs), clean_810, pow_810''')
rep(15, '''PARAM_PAIRS = (("square_final_noaux", "gdn"), ("square_pow_noaux", "square_final_noaux"), ("square_clean_noaux", "square_pow_noaux"),
               ("square_clean2_noaux", "square_pow_noaux"))   # parameter counts in the probe table''',
    '''PARAM_PAIRS = (("pow_810", "gdn"), ("clean_810", "pow_810"))   # parameter counts in the probe table''')
rep(15, '''REF = "@0.7_B"                                                  # key suffix of the 0.7_B square rows (with the extra loss), report only''',
    '''REF = "@"                                                       # 0.10_K: the controls' keys are row@tag (CTRL), report only''')
rep(15, '''ROW_LABEL = {"gdn": "기존 층", "square_final_noaux": "지금 읽기 (I+S)", "square_pow_noaux": "S만으로 여러 번 읽기",
             "square_clean_noaux": "걸음마다 정리", "square_clean2_noaux": "정리 두 번"}
assert set(ROW_LABEL) == set(ROWS)
lab = lambda v: ROW_LABEL.get(v, ROW_LABEL.get(v[:-len(REF)], v) + " (0.7_B, 따로 주는 점수 있음)" if v.endswith(REF) else v)''',
    '''ROW_LABEL = {"gdn": "기존 층", "clean_810": "오래 기억하는 층 + 걸음마다 정리", "pow_810": "오래 기억하는 층 + S만 읽기",
             "plain_810@0.9_H": "오래 기억하는 층 + 지금 읽기 (0.9_H)", "clean_26@0.10_B": "빨리 잊는 층 + 걸음마다 정리 (0.10_B)",
             "pow_26@0.10_B": "빨리 잊는 층 + S만 읽기 (0.10_B)"}
assert set(ROW_LABEL) == set(ROWS) | set(CTRL)
lab = lambda v: ROW_LABEL.get(v, v)''')
rep(15, '''def finished_runs():
    """(row, seed) -> record: this notebook's finished runs of the trained rows, and (gdn, seed) = the 0.7_B gdn run of that seed when
    it pairs (gdn_reuse, cell 0 section 3) at seeds 0, 1 and at every other seed a trained row has finished. Seeds whose gdn record
    does not pair are said and left out."""
    last = own_runs()
    seeds = tuple(sorted(set(RULE_SEEDS) | {s for _, s in last}))
    ok, bad = gdn_reuse(seeds)
    for s, why in sorted(bad.items()):
        print(f"- gdn seed {s}: 0.7_B의 기록을 짝으로 쓰지 않는다 ({'; '.join(why)})")
    print(f"- gdn: 0.7_B의 gdn 실행을 짝으로 읽는다 (seed {', '.join(map(str, sorted(ok))) or '없음'}; tag {REUSE_TAG}, 코드 {REUSE_CODE}, "
          f"인자 {len(SAME_KEYS)}개와 데이터 폴더가 같음)")
    last.update({(BASE, s): r for s, r in ok.items()})
    return last


def ref_runs(last):
    """Report only: {(row + REF, seed): record} of the 0.7_B square row paired with each trained row (the same flags with --hop_aux
    0.3; b07_records) at the seeds the trained row has finished."""
    out = {}
    for row in (r for r in TRAINED if ROWS[r]["b07"]):          # the cleanup rows have no 0.7_B counterpart
        seeds = tuple(s for s in SEEDS if (row, s) in last)
        if not seeds:
            continue
        ok, bad = b07_records(row, seeds)
        for s, why in sorted(bad.items()):
            print(f"- 보고: 0.7_B {ROWS[row]['b07']} seed {s}는 {row}와 짝짓지 않는다 ({'; '.join(why)})")
        out.update({(row + REF, s): r for s, r in ok.items()})
    return out''',
    '''def finished_runs():
    """(row, seed) -> record: this notebook's finished runs of the trained rows, and (gdn, seed) = 0.8_J's gdn run of that seed when
    it pairs (ctrl_records, cell 0 section 3) at seeds 0, 1 and at every other seed a trained row has finished. Seeds whose gdn record
    does not pair are said and left out."""
    last = own_runs()
    seeds = tuple(sorted(set(RULE_SEEDS) | {s for _, s in last}))
    ok, bad = ctrl_records(BASE, seeds)
    for s, why in sorted(bad.items()):
        print(f"- gdn seed {s}: 0.8_J의 기록을 짝으로 쓰지 않는다 ({'; '.join(why)})")
    print(f"- gdn: 0.8_J의 gdn 실행을 짝으로 읽는다 (seed {', '.join(map(str, sorted(ok))) or '없음'}; 인자 {len(SAME_KEYS)}개와 데이터 폴더가 같음)")
    last.update({(BASE, s): r for s, r in ok.items()})
    return last


def ref_runs(last):
    """Report only: {(control key, seed): record} of the controls of CTRL but gdn (0.9_H plain_810, 0.10_B square_clean_noaux and
    square_pow_noaux) at seeds 0-5 (ctrl_records); the problems of seeds 0, 1 are said."""
    out = {}
    for key in (k for k in CTRL if k != BASE):
        ok, bad = ctrl_records(key, SEEDS)
        for s, why in sorted(bad.items()):
            if s in RULE_SEEDS:
                print(f"- 보고: {key} seed {s}는 짝짓지 않는다 ({'; '.join(why)})")
        out.update({(key, s): r for s, r in ok.items()})
    return out''')
rep(15, '''    show(f"token 예산 {TRAIN_TOKENS}(2,288 step, 0.7_B와 같은 데이터·순서·일정). gdn 줄은 0.7_B의 gdn 실행 기록이다(이 노트북에서 학습하지 "
         "않음; 설정이 같은지 확인한 seed만). 네 행은 모두 따로 주는 점수 없이(가중치 0.0) 학습했다. square_final_noaux는 읽기 한 번이 y ← unit(y + S y), "
         "나머지 세 행은 y ← unit(S y)이고, square_clean_noaux와 square_clean2_noaux는 2·6번 층에서 S를 한 번 적용할 때마다 지금까지 나온 키 코드 쪽으로 정리한다. 값은 끝난 seed의 평균이다''',
    '''    show(f"token 예산 {TRAIN_TOKENS}(2,288 step, 0.8_J·0.7_B와 같은 데이터·순서·일정). gdn 줄은 0.8_J의 gdn 실행 기록이다(이 노트북에서 학습하지 "
         "않음; 설정이 같은지 확인한 seed만). 두 행은 모두 따로 주는 점수 없이(가중치 0.0) 학습했다. 두 행 모두 8·10번 층에서 읽기 한 번이 y ← unit(S y)이고, "
         "clean_810은 S를 한 번 적용할 때마다 지금까지 나온 키 코드 쪽으로 정리한다. 값은 끝난 seed의 평균이다''')
rep(15, '''(square_final_noaux·square_pow_noaux·square_clean_noaux는 학습 때 2·4·8번 뽑고 시험 때 8번, square_clean2_noaux는 늘 2번)''',
    '''(두 행 모두 학습 때 2·4·8번 뽑고 시험 때 8번)''')
rep(15, '''"token/s는 GPU를 나눠 썼을 수 있는 seed 평균이고(gdn은 0.7_B 때의 값)''', '''"token/s는 GPU를 나눠 썼을 수 있는 seed 평균이고(gdn은 0.8_J 때의 값)''')
rep(15, '''v + (" (0.7_B)" if v == BASE else "")''', '''v + (" (0.8_J)" if v == BASE else "")''')
rep(15, '''"(square_final_noaux, square_pow_noaux, square_clean_noaux)은 가장 큰 횟수(8번)로 먼저 재고(최대 메모리와 최악의 step 시간), 학습처럼 2·4·8번을 돌아가며 이어서 잰다(보통의 "
         "step 시간). square_clean2_noaux는 늘 2번 읽는다. 정리가 있는 두 행은 읽기 한 번마다 2·6번 층에서 인과 어텐션을 한 번 더 한다. "''',
    '''"(clean_810, pow_810)은 가장 큰 횟수(8번)로 먼저 재고(최대 메모리와 최악의 step 시간), 학습처럼 2·4·8번을 돌아가며 이어서 잰다(보통의 "
         "step 시간). clean_810은 읽기 한 번마다 8·10번 층에서 인과 어텐션을 한 번 더 한다. "''')
# the rule of 0.10_K (cell 0, section 2): clear gain = perplexity 2% below 0.8_J's gdn in both seeds
rep(15, '''ADOPT_SEED = -0.010                                             # 채택: d_0 and d_1 below -0.010
PART_MEAN = -0.005                                              # 일부 채택: the mean below -0.005 with d_0, d_1 below 0
CLEAN_SEED = -0.005                                             # the cleanup clause: square_clean* - square_pow_noaux below -0.005 in both seeds (v2)''',
    '''ADOPT_SEED = math.log(0.98)                                     # 0.10_K 채택(뚜렷한 이득): d_0 and d_1 at most ln 0.98 = -0.0202 (perplexity 2% lower)
PART_MEAN = None                                                # 0.10_K: no 일부 채택 (main's rule has one bar)
CLEAN_SEED = -0.005                                             # the cleanup clause: clean_810 - pow_810 below -0.005 in both seeds''')
rep(15, '''CLAUSES = (("square_clean_noaux", "square_pow_noaux", CLEAN_SEED, "걸음마다 정리가 실제 글에서 돕는다(같은 S 읽기 위에서)"),
           ("square_clean2_noaux", "square_pow_noaux", CLEAN_SEED, "걸음마다 정리가 실제 글에서 돕는다(같은 S 읽기 위에서, 읽기 2번)"))''',
    '''CLAUSES = (("clean_810", "pow_810", CLEAN_SEED, "오래 기억하는 층에서 걸음마다 정리가 실제 글에서 돕는다(같은 S 읽기 위에서)"),)''')
rep(15, '''PAIRS = (("square_pow_noaux", BASE, "규칙: S만으로 여러 번 읽기(정리 없음), 기존 층 대비"),
         ("square_clean_noaux", BASE, "규칙: 걸음마다 정리(S 읽기 + 정리), 기존 층 대비"),
         ("square_clean2_noaux", BASE, "규칙: 정리 두 번(S 읽기 + 정리, 읽기 2번으로 고정), 기존 층 대비"),
         ("square_clean_noaux", "square_pow_noaux", "조항: 걸음마다 정리의 몫(걸음마다 정리 − S만으로 여러 번 읽기)"),
         ("square_clean2_noaux", "square_pow_noaux", "조항: 걸음마다 정리의 몫, 읽기 2번(정리 두 번 − S만으로 여러 번 읽기)"),
         ("square_final_noaux", BASE, "보고: 지금 읽기 (I+S)(정리 없음; 0.9_T의 같은 행과 같은 설정), 기존 층 대비"),
         ("square_pow_noaux", "square_final_noaux", "보고: 읽기 식의 몫(S만으로 여러 번 읽기 − 지금 읽기 (I+S))"),
         ("square_clean_noaux", "square_final_noaux", "보고: 읽기 식과 정리를 합친 몫(걸음마다 정리 − 지금 읽기 (I+S))"),
         ("square_clean2_noaux", "square_clean_noaux", "보고: 정리가 있을 때 읽기 2번 대 2·4·8번(정리 두 번 − 걸음마다 정리)"))''',
    '''PAIRS = (("clean_810", BASE, "규칙: 오래 기억하는 층 + 걸음마다 정리, 기존 층(0.8_J) 대비"),
         ("pow_810", BASE, "규칙: 오래 기억하는 층 + S만 읽기, 기존 층(0.8_J) 대비"),
         ("clean_810", "pow_810", "조항: 오래 기억하는 층에서 걸음마다 정리의 몫"))''')
rep(15, '''REF_PAIRS = tuple((r, r + REF, f"보고: 따로 주는 점수를 뺀 몫({lab(r)} − 0.7_B의 같은 층)") for r in TRAINED if ROWS[r]["b07"])
ROW_TEXT = {"gdn": "기존 층(0.7_B의 gdn 실행)",''',
    '''REF_PAIRS = (("clean_810", "plain_810@0.9_H", "보고: 긴 기억 위에서 읽기 고침의 몫(같은 8·10번 층; 묶은 코드·S 읽기·정리를 함께 바꿈)"),
             ("pow_810", "plain_810@0.9_H", "보고: 긴 기억 위에서 정리 없는 읽기 고침의 몫(같은 8·10번 층)"),
             ("clean_810", "clean_26@0.10_B", "보고: 자리의 몫(같은 정리 읽기, 8·10번 − 2·6번)"),
             ("pow_810", "pow_26@0.10_B", "보고: 자리의 몫(같은 S 읽기, 8·10번 − 2·6번)"),
             ("plain_810@0.9_H", BASE, "참고: 0.9_H 지금 읽기 8·10번, 기존 층 대비"),
             ("clean_26@0.10_B", BASE, "참고: 0.10_B 걸음마다 정리 2·6번, 기존 층(0.8_J) 대비"))
ROW_TEXT = {"gdn": "기존 층(0.8_J의 gdn 실행)",''')
i0 = cells[15].index('            "square_final_noaux": ("2·6번 층에서 키·값·질문을')
i1 = cells[15].index('assert set(ROW_TEXT) == set(ROWS)')
cells[15] = cells[15][:i0] + '''            "pow_810": ("8·10번 층에서 키·값·질문을 투영 하나(같은 코드)에서 만들고 최근 12 token을 head마다 숫자 12개로 섞음, "
                        "여러 번 따라가기 y ← unit(S y)(S만 거듭 적용, 학습 때 2·4·8번 뽑기, 시험 때 8번)를 gate로 더함, 정리 없음"),
            "clean_810": ("8·10번 층의 S만 읽기 + 걸음마다 정리: S를 한 번 적용할 때마다 y ← unit(Σ_{j≤t} softmax_j(τ_h⟨y_t, k_j⟩) k_j), "
                          "k = 그 층의 같은 코드 키(자리 t까지), τ는 head마다 배우는 숫자로 20에서 시작")}
''' + cells[15][i1:]
rep(15, '''f"따로 주는 점수 없음(0.7_B는 0.3), bf16"''', '''f"따로 주는 점수 없음, 8·10번 층, bf16"''')
rep(15, "s = 0, 1, gdn = 0.7_B's run of seed s.", "s = 0, 1, gdn = 0.8_J's run of seed s.")
rep(15, '''    (gdn: 0.7_B's, already finished)."""''', '''    (gdn: 0.8_J's, already finished)."""''')
rep(15, '''    m = float(np.mean(list(ds.values())))
    if all(d < ADOPT_SEED for d in ds.values()):
        return "채택", ds, exact
    if m < PART_MEAN and all(d < 0 for d in ds.values()):
        return "일부 채택", ds, exact
    return "기각", ds, exact''',
    '''    if all(d <= ADOPT_SEED for d in ds.values()):            # 0.10_K: perplexity at least 2% below 0.8_J's gdn in both seeds
        return "채택", ds, exact
    return "기각", ds, exact''')
rep(15, '''f"비교는 같은 seed의 기존 층(0.7_B의 gdn 실행, 같은 6억 token 학습 설정). 채택은 seed 0·1 모두 "
                           f"gdn {ADOPT_SEED:+.3f} 미만, 일부 채택은 평균 {PART_MEAN:+.3f} 미만이고 두 seed 모두 음수. 낮을수록 좋다"),''',
    '''f"비교는 같은 seed의 기존 층(0.8_J의 gdn 실행, 같은 6억 token 학습 설정). 채택(뚜렷한 이득)은 seed 0·1 모두 "
                           f"gdn {ADOPT_SEED:+.4f} 이하(perplexity 2% 이상 낮음). 낮을수록 좋다"),''')
rep(15, '''              + f"; 채택: seed 모두 {ADOPT_SEED:+.3f} 미만; 일부 채택: 평균 {PART_MEAN:+.3f} 미만이고 seed 모두 음수 -> {w}"''',
    '''              + f"; 채택(뚜렷한 이득): seed 모두 {ADOPT_SEED:+.4f} 이하(perplexity 2% 이상 낮음) -> {w}"''')
rep(15, '''    missing = [f"{r} s{s}" for r, s in rule_runs() if (r, s) not in last] + [f"gdn s{s} (0.7_B)" for s in RULE_SEEDS if (BASE, s) not in last]
    ref_d = rule_row(last, REF_ROW)[1]                         # the reference row against gdn: report only (0.9_T judges the same setting)
    print(f"- 보고 기준 행 {REF_ROW} − gdn(규칙에 넣지 않음): " + (", ".join(f"s{s} {d:+.4f}" for s, d in sorted(ref_d.items())) or "아직"))''',
    '''    missing = [f"{r} s{s}" for r, s in rule_runs() if (r, s) not in last] + [f"gdn s{s} (0.8_J)" for s in RULE_SEEDS if (BASE, s) not in last]''')
rep(15, '''"멈춤 권고 (채택 기준 −0.010에 닿을 수 없다고 본다)"''', '''"멈춤 권고 (채택 기준 −0.0202에 닿을 수 없다고 본다)"''')
rep(15, '''records have measured (1,144 with 0.7_B's records: no point between 572 and 1,144 there, and no interpolation),''',
    '''records have measured (1,001 with 0.8_J's records, measured every 143 steps; no interpolation),''')
rep(15, '''    show("학습 중 검증 손실(nats, 매번 같은 검증 글 200만 token)을 0.7_B gdn 기록이 잰 step에서 적은 값과 최종 검증 손실(조각 3,906개 전체). "
         f"이 노트북의 실행은 {EVAL_EVERY} step마다 쟀고, 0.7_B gdn 실행은 앞부분을 4분의 1마다 재던 판으로 돌아 1,144 step 전에는 572 step 한 점뿐이다. "''',
    '''    show("학습 중 검증 손실(nats, 매번 같은 검증 글 200만 token)을 0.8_J gdn 기록이 잰 step에서 적은 값과 최종 검증 손실(조각 3,906개 전체). "
         f"이 노트북의 실행과 0.8_J gdn 실행은 모두 {EVAL_EVERY} step마다 쟀다. "''')
rep(15, '''(seed가 둘이라 거칠다). '0.7_B 행'은 같은 seed·같은 플래그에서 따로 주는 점수(가중치 0.3)만 있던 0.7_B의 실행이다."''',
    '''(seed가 둘이라 거칠다). '(0.9_H)', '(0.10_B)'가 붙은 행은 그 노트북의 끝난 실행 기록을 읽은 대조다(같은 데이터·step·학습률 일정을 확인함)."''')
rep(15, '''(실행끼리, 카드를 함께 썼고 gdn은 0.7_B 때라 참고)''', '''(실행끼리, 카드를 함께 썼고 gdn은 0.8_J 때라 참고)''')
rep(15, '''(2·6번 층, head마다 하나, 0.88에서 시작)''', '''(8·10번 층, head마다 하나, 0.88에서 시작)''')
rep(15, '''(2·6번 층, head마다 하나, 20에서 시작)''', '''(8·10번 층, head마다 하나, 20에서 시작)''')
rep(15, '''"학습을 마친 gate σ(g) (head마다, 2·6번 층)" if ko else "final gate sigmoid(g) per head (layers 2, 6)"''',
    '''"학습을 마친 gate σ(g) (head마다, 8·10번 층)" if ko else "final gate sigmoid(g) per head (layers 8, 10)"''')
rep(15, '''FIG_ROWS = tuple(ROWS)                                          # the curves of the result figure
FIG_PAIRS = (((REF_ROW, BASE),) + tuple((a, b) for a, b, _ in PAIRS[:len(JUDGED) + len(CLAUSES)])
             + ((POW_ROW, REF_ROW),))                           # its paired differences: every trained row against gdn, the clauses, the read formula
FIG_COLOR = {"gdn": "#555b66", "square_final_noaux": "#d9480f", "square_pow_noaux": "#1971c2", "square_clean_noaux": "#7048e8",
             "square_clean2_noaux": "#ae3ec9"}
FIG_STYLE = {v: ("--" if v == BASE else "-") for v in ROWS}''',
    '''FIG_ROWS = tuple(ROWS) + ("plain_810@0.9_H", "clean_26@0.10_B")   # the curves of the result figure (the two controls dashed)
FIG_PAIRS = (tuple((a, b) for a, b, _ in PAIRS) + (("clean_810", "plain_810@0.9_H"), ("clean_810", "clean_26@0.10_B")))
FIG_COLOR = {"gdn": "#555b66", "clean_810": "#7048e8", "pow_810": "#1971c2", "plain_810@0.9_H": "#d9480f", "clean_26@0.10_B": "#ae3ec9"}
FIG_STYLE = {v: ("--" if v == BASE or "@" in v else "-") for v in FIG_ROWS}''')
rep(15, '''label=f"{lab(v)}{' (0.7_B 실행)' if v == BASE else ''} (seed {len(rs)})")''', '''label=f"{lab(v)}{' (0.8_J 실행)' if v == BASE else ''} (seed {len(rs)})")''')
rep(15, '''    a2.axhline(PART_MEAN, color="#868c96", lw=0.7, ls=":")\n''', '')
rep(15, '''LAST = finished_runs()                                          # this notebook's finished runs and the paired 0.7_B gdn runs, read once
REF_LAST = ref_runs(LAST)                                       # report only: the 0.7_B square rows with the extra loss
results_table(LAST, REF_LAST)
result_figure(LAST, extra=gate_panel)''',
    '''LAST = finished_runs()                                          # this notebook's finished runs and the paired 0.8_J gdn runs, read once
REF_LAST = ref_runs(LAST)                                       # report only: the controls 0.9_H plain_810, 0.10_B square_clean_noaux / square_pow_noaux
results_table(LAST, REF_LAST)
result_figure({**LAST, **REF_LAST}, extra=gate_panel)''')

for i, s in enumerate(cells):
    lines = s.splitlines(keepends=True)
    nb["cells"][i]["source"] = lines
    if nb["cells"][i]["cell_type"] == "code":
        nb["cells"][i]["outputs"], nb["cells"][i]["execution_count"] = [], None
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print(hashlib.sha256(DST.read_bytes()).hexdigest())
