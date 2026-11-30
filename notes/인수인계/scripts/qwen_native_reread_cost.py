"""Leading FLOPs of one repeated native GDN scan in the frozen Qwen3.5 SFTs."""
import json
import math
from pathlib import Path

from qwen_flops import H, K, V, fwd
from qwen_ridge_cost import mixer

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / 'notes/인수인계/agent_reports'
CHUNK = 64
BLOCK = 16
# Three LoRA rank-4 FFN projections, including activation projection widths.
FFN_PER_TOKEN = 2 * 3 * (1024 * 3584 + 4 * (1024 + 3584))


def compare(lengths, decode):
    totals = dict(extra_scan=0, native_mixer=0, native_block=0, native_model=0)
    tile = 6*CHUNK*K*V + 4*CHUNK**2*(K+V) + 20*BLOCK**2*K + 32*BLOCK**3
    for prompt in lengths:
        tokens = 1 if decode else prompt
        extra = H * 7 * K * V if decode else H * math.ceil(prompt / CHUNK) * tile
        native_mixer = mixer(tokens, decode)
        totals['extra_scan'] += extra
        totals['native_mixer'] += native_mixer
        totals['native_block'] += native_mixer + tokens * FFN_PER_TOKEN
        totals['native_model'] += fwd('all_lora', tokens, 1, prompt + 1 if decode else None)
    for name in ('mixer', 'block', 'model'):
        baseline = totals['native_' + name]
        totals[name + '_ratio'] = (baseline + totals['extra_scan']) / baseline
    totals['candidate_model'] = totals['native_model'] + totals['extra_scan']
    return totals


if __name__ == '__main__':
    source = ROOT / 'backup/cs103/results/sft_0.16_G/inputs_89d34ba4.json'
    manifest = json.loads(source.read_bytes())
    assert manifest['dev_sha'] == 'b686862394b1f1f3d7ad5a4fd79db2c628f6e9a740beff2e9374d74edc707946'
    historical = json.loads((REPORTS / '0.14_N_Qwen_실제비용.json').read_bytes())
    prompt_sets = {'F_calibration_five': historical['prompt_lengths'],
                   'G_all_heldout': [len(row['prompt']) for row in manifest['dev']]}
    assert len(prompt_sets['G_all_heldout']) == 256
    report = {'scope': 'Theoretical leading forward FLOPs, 2 per MAC. All-linear LoRA. Prefill counts one last-position vocab head; decode counts one generated token. F and G run a second full scan against the original carry. Native Q/K/V projections and the output projection run once. The nominal full-tile prefill convention includes boundary-state GEMMs even when the last state is discarded. Excludes small elementwise gate, activation, norm, masks, memory traffic, and training backward. These are not hardware counters.',
              'g_eval_manifest': manifest['dev_sha'], 'cases': {}}
    for name, lengths in prompt_sets.items():
        report['cases'][name] = dict(prompts=len(lengths), total_prompt_tokens=sum(lengths),
                                     prefill=compare(lengths, False), decode=compare(lengths, True))
    (REPORTS / '0.16_FG_원래한층과모델_FLOPs.json').write_text(json.dumps(report, indent=2)+'\n')
