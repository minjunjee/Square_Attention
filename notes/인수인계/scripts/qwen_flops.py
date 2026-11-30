"""Calculate Qwen C/D MAC-based cost from a real CPU trace and the fixed HotpotQA lengths; no model or GPU."""
import json
import math
from pathlib import Path

REPORTS = Path(__file__).resolve().parent.parent / "agent_reports"
TRACE = json.loads((REPORTS / "비용_Qwen_CPU.json").read_text())
ROWS = ("zero_shot", "base_lora", "plain", "query_control", "square", "all_lora", "D_plain", "D_square", "full_sft")
PROF = {(r["row"], r["phase"]): r for r in TRACE["results"]}
SIZES = {"zero_shot": 0, "base_lora": 24576, "plain": 24608, "query_control": 24608,
         "square": 24608, "all_lora": 2705664, "D_plain": 2705696, "D_square": 2705696, "full_sft": 752393024}
H, K, V = 16, 128, 128
HEAD = 2 * 1024 * 248320
CONV = 2 * 6144 * 4
ATTN = 4 * 8 * 256
DENSE = 2 * (18 * 10518528 + 6 * 7340032 + 24 * 11010048)
T, TARGETS, PAIRS, N, CHUNKS = 36331, 1155, 2786021, 256, 695
assert all(v["sum"] == sum(v["ops"].values()) for v in PROF.values())

def config(row):
    second = row in ("square", "query_control", "D_square")
    selected = row in ("base_lora", "plain", "square", "query_control")
    train_lora = 24576 if selected else (2705664 if row in ("all_lora", "D_plain", "D_square") else 0)
    return 18 + 2 * second, (11 + second if selected else 18 + 2 * second), (4 if selected else 6), train_lora

def fwd(row, length, logits, decode_context=None):
    scans, _, _, lora = config(row)
    mm = (DENSE + 2*lora) * length + HEAD*logits
    pairs = length*(length+1)//2 if decode_context is None else length*decode_context
    conv_positions = length+3 if decode_context is None else 2*length
    conv = 18*CONV*conv_positions
    attn = 6*ATTN*pairs
    if decode_context is None:
        # Full-tile nominal forward model for the pinned NVIDIA chunk64 generic kernels; excludes elementwise operations.
        # Ten 16x16 KKT tiles; 16 16x16x16 matmuls for block inverse composition;
        # 2 WY, 2 boundary-state GEMMs, q@H, q@k.T and A@v (some tiles can be skipped/duplicated).
        c, b = 64, 16
        tile = 6*c*K*V + 4*c*c*(K+V) + 20*b*b*K + 32*b**3
        scan = scans*H*math.ceil(length/c)*tile
    else:
        # Exact leading 3 recurrence MACs + state decay multiply per cell of each head.
        scan = scans*H*length*7*K*V
    return mm+conv+attn+scan

def training(row):
    scans, backward_scans, backward_attn, _ = config(row)
    p = PROF[row,"train"]
    # Dense linear dX/dW participation comes from actual row-specific autograd trace. No blanket fwd x3.
    head_scale = 3 if row=="full_sft" else 2
    mm83 = p["ops"]["aten.mm"] - head_scale*HEAD*2
    assert mm83 % 83 == 0
    mm = mm83//83 * T + head_scale*HEAD*TARGETS
    backward_conv = 36 if row=="full_sft" else (11 if row in ("base_lora","plain","square","query_control") else 18)
    conv = (18+backward_conv)*CONV*(T+3*N)
    attn = ATTN*(6+2*backward_attn)*PAIRS
    # FLA chunk lower accounting of major contractions for this control flow, ignoring all intra-chunk and scalar work.
    main_scan = H*K*V*T*(6*scans+16*backward_scans)
    # Nominal complete forward tiles; keep backward as a lower component, not an exact total.
    c, b = 64, 16
    fwd_tile = 6*c*K*V + 4*c*c*(K+V) + 20*b*b*K + 32*b**3
    fwd = H*scans*CHUNKS*fwd_tile
    return dict(dense=mm, conv=conv, sdpa=attn, major_scan=main_scan,
                major_subtotal=mm+conv+attn+main_scan,
                nominal_fwd_and_bwd_kv=mm+conv+attn+fwd+H*K*V*T*16*backward_scans,
                adamw=64*13*SIZES[row], clip=64*3*SIZES[row])

if __name__=="__main__":
    for row in ROWS:
        t=None if row=="zero_shot" else training(row)
        print(row,"prefill(82) GF",round(fwd(row,82,1)/1e9,4),"decode(ctx83) GF",round(fwd(row,1,1,83)/1e9,4),
              "epoch principal TF",round(t["major_subtotal"]/1e12,4) if t else 0,
              "epoch dense TF",round(t["dense"]/1e12,4) if t else 0,
              "AdamW+clip TF",round((t["adamw"]+t["clip"])/1e12,4) if t else 0)

def dev_cost(row):
    """Two independent forward passes for answer NLL + greedy generation, range 1..24 output tokens."""
    scans, _, _, lora = config(row)
    c, b = 64, 16
    tile = 6*c*K*V + 4*c*c*(K+V) + 20*b*b*K + 32*b**3
    def summed(t, k, pairs, chunks):
        return ((DENSE+2*lora)*t+HEAD*k+6*ATTN*pairs+18*CONV*(t+3*128)+scans*H*chunks*tile)
    first = summed(17143,128,1233946,328)+summed(17507,492,1285922,332)
    n = 23*128
    context = 23*17143 + 128*23*24//2
    more = ((DENSE+2*lora+HEAD)*n+6*ATTN*context+18*CONV*2*n+scans*H*7*K*V*n)
    return first,first+more

if __name__=="__main__":
    print("128 dev, reference-NLL and greedy, TF range for 1..24 generated tokens")
    for row in ROWS:print(row, [round(x/1e12,4) for x in dev_cost(row)])
