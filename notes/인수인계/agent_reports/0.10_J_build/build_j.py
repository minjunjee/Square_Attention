"""Builds 0.10_J from 0.10_E (text edits only; no model code runs). Usage: python3 -I build_j.py <repo> <scratch>"""
import json
import sys
from pathlib import Path

repo, S = Path(sys.argv[1]), Path(sys.argv[2])
src = repo / "code/0.10/0.10_E 기억이 못 담은 token만 정확히 적기.ipynb"
dst = repo / "code/0.10/0.10_J 어텐션 없는 모델에서 여러 번 읽기.ipynb"
srcB = repo / "code/0.10/0.10_B 묶은 코드와 걸음마다 정리.ipynb"
nb = json.loads(src.read_text())
nbB = json.loads(srcB.read_text())
cell = lambda n, i: "".join(n["cells"][i]["source"])
rd = lambda name: (S / name).read_text()


def rep(text, old, new, count=1):
    n = text.count(old)
    assert n == count, (old[:80], n)
    return text.replace(old, new)


def block(text, start, end):
    """The text from the line starting with `start` up to (not including) the line starting with `end` ('' = to the end)."""
    i = text.index(start)
    j = text.index(end, i + 1) if end else len(text)
    return text[i:j]


B7 = cell(nbB, 7)
# ---------------- cell 0, 2
c0 = rd("J_00.txt").rstrip("\n")
c2 = rep(cell(nb, 2), 'VERSION = "0.10_E"\nNOTEBOOK = "code/0.10/0.10_E 기억이 못 담은 token만 정확히 적기.ipynb"',
         'VERSION = "0.10_J"\nNOTEBOOK = "code/0.10/0.10_J 어텐션 없는 모델에서 여러 번 읽기.ipynb"')
# ---------------- cell 7 (models): 0.10_B's per-hop cleanup, character for character where it can be
c7 = cell(nb, 7)
c7 = rep(c7, "             statistics during a forward (sel_stats).\n\"\"\"",
         "             statistics during a forward (sel_stats).\n\n"
         "0.10_J (copied from 0.10_B, sha256 c55e3379):\n"
         + block(B7, "--hop_clean TAU (0.10_B", "hops_n (plain attribute") +
         "             0.10_J: also refused with 0.9_A's switches (--tok_gate, --hop_bridge, --hop_qout); --attn_every 0 (no attention layer) is\n"
         "             the model cell's own setting (attn_layers), unchanged.\n\"\"\"")
hc = block(B7, "def hop_clean(y, keys, tau, dtype):", "class TorchRMSNormGated")
c7 = rep(c7, "class TorchRMSNormGated(nn.Module):", hc + "class TorchRMSNormGated(nn.Module):")
c7 = rep(c7, "                 sel_bias=True, sel_seed=0):", "                 sel_bias=True, sel_seed=0, hop_clean=0.0):")
c7 = rep(c7, "            self.hop_gate._no_weight_decay = True\n",
         "            self.hop_gate._no_weight_decay = True\n"
         "        self.clean = float(hop_clean) > 0                       # 0.10_J (0.10_B): the per-hop cleanup over the key codes seen so far\n"
         "        if self.clean:\n"
         "            assert self.gated and not zero_hop and tie_kv and not self.untie and not self.tap_attn and not self.part \\\n"
         "                and not (tok_gate or hop_bridge or hop_qout), \\\n"
         "                \"--hop_clean: a tied multi-hop square layer (scalar taps, every head square, 0.9_A's switches off)\"\n"
         "            self.hop_tau = nn.Parameter(torch.full((n_heads,), float(hop_clean)))   # torch.full: no random number is drawn\n"
         "            self.hop_tau._no_weight_decay = True\n")
old_hr = block(c7, "    def hop_read(self, q, o0, op):", "    def forward_heads(self, x, k_sq):")
new_hr = old_hr
new_hr = rep(new_hr, "    def hop_read(self, q, o0, op):", "    def hop_read(self, q, o0, op, keys=None):")
new_hr = rep(new_hr, "0 applications return unit(q).\"\"\"",
             "0 applications return unit(q).\n"
             "        0.10_J (0.10_B), --hop_clean (self.clean): after every application y <- hop_clean(y, keys, hop_tau), keys = this layer's key codes\n"
             "        k [B, T, H, D], in the dtype of the hop kernel calls; without it `fix` is the identity and the read is unchanged.\"\"\"")
new_hr = rep(new_hr, "        if self.identity:                                        # first step (I + S) q\n",
             "        if self.clean:                                           # 0.10_J (0.10_B): cleanup after every application\n"
             "            dt = torch.float32 if self.hop_fp32 else q.dtype\n"
             "            fix = lambda z: hop_clean(z, keys, self.hop_tau, dt)\n"
             "        else:\n"
             "            fix = lambda z: z\n"
             "        if self.identity:                                        # first step (I + S) q\n")
new_hr = rep(new_hr, "            y = unit(unit(q.float()) + br(o0 * self.D ** 0.5))", "            y = fix(unit(unit(q.float()) + br(o0 * self.D ** 0.5)))")
new_hr = rep(new_hr, "            y = unit(br(o0))", "            y = fix(unit(br(o0)))")
new_hr = rep(new_hr, "            y = unit(y + br(s)) if self.identity else unit(br(s))", "            y = fix(unit(y + br(s)) if self.identity else unit(br(s)))")
c7 = rep(c7, old_hr, new_hr)
c7 = rep(c7, "                y = self.hop_read(q, o0, hop_op)                # float32; cast back to the model dtype below",
         "                y = self.hop_read(q, o0, hop_op, keys=k)        # float32; cast back to the model dtype below (keys: 0.10_J cleanup)")
c7 = rep(c7, "                 sel_bias=True):", "                 sel_bias=True, hop_clean=0.0):")
c7 = rep(c7, "                          sel_rank=sel_rank, sel_bias=sel_bias, sel_seed=seed * 1000 + 700 + i)            # --sel_layers; own generators",
         "                          sel_rank=sel_rank, sel_bias=sel_bias, sel_seed=seed * 1000 + 700 + i,            # --sel_layers; own generators\n"
         "                          hop_clean=hop_clean if is_sq and variant == \"square\" else 0.0)                   # 0.10_J (0.10_B): the square layers")
c7 = rep(c7, "                 sel_bias=bool(args.sel_bias))                   # 0.10_E",
         "                 sel_bias=bool(args.sel_bias), hop_clean=args.hop_clean)   # 0.10_E; 0.10_J: the cleanup (0.10_B)")
cs = block(B7, "def clean_selftest(dev, H=2, D=128, hid=256, T=64):", "")
c7 = c7.rstrip("\n") + "\n\n\n" + cs.rstrip("\n")
# ---------------- cell 10 (training)
B10 = cell(nbB, 10)
c10 = cell(nb, 10)
c10 = rep(c10, "cut), sel_stats (the choice on 16 held-out chunks and the trained gate) and sel_layers.\n",
          "cut), sel_stats (the choice on 16 held-out chunks and the trained gate) and sel_layers.\n"
          "0.10_J (from 0.10_B): a --hop_clean run runs clean_selftest first (and a probe with such a row too); --hop_clean needs --variant\n"
          "square with tied codes; the record keeps the learned cleanup tau per head (clean_tau). The probe records are matched on\n"
          "attn_every and hop_clean too (MODEL_KEYS).\n")
arg = B10[B10.index('    ap.add_argument("--hop_clean"'):]
arg = arg[:arg.index('"starting at TAU); 0 = off")') + len('"starting at TAU); 0 = off")')] + "\n"
c10 = rep(c10, '    ap.add_argument("--tap_attn", type=int, default=0,', arg + '    ap.add_argument("--tap_attn", type=int, default=0,')
c10 = rep(c10, '              "sel_mode", "sel_layers", "sel_chunk", "sel_m", "sel_hop", "sel_rank", "sel_bias")   # 0.10_E: the exact memory',
          '              "sel_mode", "sel_layers", "sel_chunk", "sel_m", "sel_hop", "sel_rank", "sel_bias",   # 0.10_E: the exact memory\n'
          '              "attn_every", "hop_clean")                         # 0.10_J: no attention layers; the cleanup (0.10_B)')
ca = B10[B10.index("    if args.hop_clean:                                          # 0.10_B"):]
ca = ca[:ca.index("    assert math.isfinite(args.token_ratio)")]
ca = ca.replace("# 0.10_B: the per-hop cleanup", "# 0.10_J (0.10_B): the per-hop cleanup")
c10 = rep(c10, "    assert math.isfinite(args.token_ratio) and args.token_ratio >= 1.0,", ca + "    assert math.isfinite(args.token_ratio) and args.token_ratio >= 1.0,")
c10 = rep(c10, "            sel_selftest(dev)                                   # 0.10_E: only when this run (or probe) builds the exact memory\n",
          "            sel_selftest(dev)                                   # 0.10_E: only when this run (or probe) builds the exact memory\n"
          "        if args.hop_clean or (args.probe and any(\"--hop_clean\" in f for f in json.loads(args.probe_row_flags or \"{}\").values())):\n"
          "            clean_selftest(dev)                                 # 0.10_J (0.10_B): only when this run (or probe) builds a cleanup layer\n")
c10 = rep(c10, "             for i, b in enumerate(model.blocks) if hasattr(b.mixer, \"hop_gate\")}\n",
          "             for i, b in enumerate(model.blocks) if hasattr(b.mixer, \"hop_gate\")}\n"
          "    clean_tau = {i: [round(float(x), 3) for x in b.mixer.hop_tau.detach().float().cpu()]   # 0.10_J (0.10_B): the learned cleanup tau per head\n"
          "                 for i, b in enumerate(model.blocks) if hasattr(b.mixer, \"hop_tau\")}\n")
c10 = rep(c10, "                   sel_layers=[i for i, _ in sel_mixers(model)],   # 0.10_E\n",
          "                   sel_layers=[i for i, _ in sel_mixers(model)],   # 0.10_E\n"
          "                   clean_tau=clean_tau,                            # 0.10_J (0.10_B)\n")
# ---------------- cell 13 (experiment)
c13 = cell(nb, 13)
c13 = rd("J_13_top.txt") + c13[c13.index("def design_of(row):"):]
c13 = rep(c13, "    return r.get(\"row\") in ROWS and same_design(r, TAG, design_of(r[\"row\"]), TRAIN_TOKENS)",
          "    return (r.get(\"row\") in ROWS and same_design(r, TAG, design_of(r[\"row\"]), TRAIN_TOKENS)\n"
          "            and r.get(\"args\", {}).get(\"attn_every\") == ROWS[r[\"row\"]][\"attn\"])   # 0.10_J: the row's attention layout")
c13 = rep(c13, "    row's design flags (design_of); training runs also this token budget.\"\"\"",
          "    row's design flags (design_of); training runs also this token budget. 0.10_J: and the row's --attn_every (ROWS attn).\"\"\"")
stress = '''def stress_drop():
    """(0.10_J, note section 2; pre-registered) The stress row STRESS is trained only when its probe fits: a probe record of its model
    at MICRO_BS and GRAD_CKPT that did not run out of memory, and a typical step time at most STRESS_MAX_RATIO (2.5) x gdn_noattn's
    record at the same micro-batch and grad_ckpt. Returns the reason it is left out, or None when it stays (or is not in this launch)."""
    if STRESS not in {r for r, _ in ORDER}:
        return None
    a, b = probe_rec(STRESS), probe_rec(BASE)
    if a is None or b is None:
        return (f"no fitting probe record of {STRESS if a is None else BASE} at micro_bs {MICRO_BS}, grad_ckpt {GRAD_CKPT} "
                f"(missing or out of memory)")
    ratio = a["step_s"] / b["step_s"]
    if not ratio <= STRESS_MAX_RATIO:
        return f"its probe step time is {ratio:.2f} x {BASE}'s, above {STRESS_MAX_RATIO}"
    print(f"{TAG}: stress row {STRESS} stays: probe step time {ratio:.2f} x {BASE}'s (at most {STRESS_MAX_RATIO})", flush=True)
    return None


def run_all():
    global ORDER, GRID                                          # 0.10_J: stress_drop may leave the stress row out of this launch'''
c13 = rep(c13, "def run_all():", stress)
c13 = rep(c13, '    assert MODE == "train", f"MODE must be \'probe\' or \'train\', not {MODE!r}"\n',
          '    assert MODE == "train", f"MODE must be \'probe\' or \'train\', not {MODE!r}"\n'
          '    why = stress_drop()                                        # 0.10_J: the stress row only when its probe cost fits (said, never silent)\n'
          '    if why:\n'
          '        print(f"{TAG}: stress row {STRESS} is left out of this launch (note section 2): {why}", flush=True)\n'
          '        ORDER = [(r, s) for r, s in ORDER if r != STRESS]\n'
          '        GRID = [g for g in GRID if g["row"] != STRESS]\n')
# ---------------- cell 15 (results)
c15 = cell(nb, 15)
L = c15.split("\n")
seg = lambda a, b: "\n".join(L[a - 1:b])                        # lines a..b of 0.10_E's cell, 1-based inclusive
p1 = seg(1, 18)
p2 = seg(23, 200)
p2 = rep(p2, '"step s (보통)", "step s (최악)", "token/s", "gdn 대비 시간",', '"step s (보통)", "step s (최악)", "token/s", f"{BASE} 대비 시간",')
p2 = rep(p2, '"이어서 잰다(보통의 step 시간). token/s, gdn 대비 시간, 학습 시간은', 'f"이어서 잰다(보통의 step 시간). token/s, {BASE} 대비 시간, 학습 시간은')
p3 = seg(284, 584)
p4 = seg(618, 647)
p5 = seg(660, 677)
p6 = seg(969, 1062)
c15 = "\n".join([p1, rd("J_15_new_a.txt"), "", p2, rd("J_15_new_b.txt"), "", p3, p4, p5, rd("J_15_new_c.txt"), "", p6, rd("J_15_new_d.txt")]).rstrip("\n")
for i, text in ((0, c0), (2, c2), (7, c7), (10, c10), (13, c13), (15, c15)):
    lines = text.split("\n")
    nb["cells"][i]["source"] = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
    if nb["cells"][i]["cell_type"] == "code":
        nb["cells"][i]["outputs"], nb["cells"][i]["execution_count"] = [], None
dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("wrote", dst)
