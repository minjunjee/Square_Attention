"""Forward FLOPs for P/Q on the five real HotpotQA prompts timed in N."""
import json
from pathlib import Path
from qwen_flops import DENSE, fwd
from qwen_ridge_cost import PROJECTIONS, mixer, ridge_extra


def summarize(measurement):
    # The first frozen Qwen decoder block has no LoRA and includes its MLP.
    mixer_weights = sum(rows * cols for rows, cols in PROJECTIONS)
    mlp_weights = 3 * 1024 * 3584
    assert 2 * (18*mixer_weights + 6*7340032 + 24*mlp_weights) == DENSE
    mixer_lora = 2 * 4 * sum(rows + cols for rows, cols in PROJECTIONS)
    lengths = measurement['prompt_lengths']
    result = {'prompt_lengths': lengths, 'timing_input_sha': measurement['sha'], 'phases': {}}
    for name, decode in [('prefill', False), ('decode', True)]:
        standard = extra = shadow = 0
        for context in lengths:
            t = 1 if decode else context
            standard += fwd('all_lora', t, 1, decode_context=context if decode else None)
            extra += 2 * ridge_extra(t)
            shadow += mixer(t, decode) - mixer_lora*t + 2*mlp_weights*t
        assert abs((standard+extra)/standard - measurement['flops'][name]['whole_ratio']) < 1e-9
        result['phases'][name] = {'standard': standard, 'ridge': extra, 'frozen_first_block': shadow,
                                  'p_over_standard': (standard+extra)/standard,
                                  'q_over_standard': (standard+extra+shadow)/standard}
    return result


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent.parent/'agent_reports'
    measurement = json.loads((folder/'0.14_N_Qwen_실제비용.json').read_bytes())
    print(json.dumps(summarize(measurement), indent=2))
