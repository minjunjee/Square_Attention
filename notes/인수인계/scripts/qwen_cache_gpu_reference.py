"""Compare the same unmodified donor/recipient logit margins in CPU B and GPU A."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def percentiles(values):
    values = sorted(values)
    position = .95 * (len(values) - 1)
    i = int(position)
    p95 = values[i] + (values[min(i+1, len(values)-1)] - values[i]) * (position-i)
    return dict(mean=mean(values), p95=p95, max=values[-1])


def assess(source):
    gpu_sha = hashlib.sha256(next(Path('code/0.14').glob('0.14_A *.ipynb')).read_bytes()).hexdigest()
    cpu_sha = hashlib.sha256(next(Path('code/0.14').glob('0.14_B *.ipynb')).read_bytes()).hexdigest()
    roots = source / 'results'
    results = {}
    for paired in sorted((roots / 'cache_transfer_0.14_B').glob('0.13_*/*/*/paired.json')):
        tag, objective, row = paired.parts[-4:-1]
        pair = json.loads(paired.read_bytes())
        if (pair.get('notebook_sha'), pair.get('seeds'), pair.get('graphs')) != (cpu_sha, [0, 1], 64):
            continue
        seeds = []
        for seed in (0, 1):
            cpu = paired.parent / f's{seed}.json'
            gpu = roots / 'free_bridge_0.14_A' / tag / objective / f'{row}_s{seed}_e00f3ace_{gpu_sha[:8]}.json'
            if not cpu.is_file() or not gpu.is_file():
                break
            raw = cpu.read_bytes()
            if hashlib.sha256(raw).hexdigest() != pair['source_hashes'][seed]:
                break
            b, a = json.loads(raw), json.loads(gpu.read_bytes())
            info = b['info']
            if (a.get('phase'), a.get('gpu'), a.get('evaluator'), a.get('parent'), a.get('objective'), a.get('row'), a.get('seed'),
                a.get('notebook_sha'), a.get('source_sha'), a.get('adapter_sha'), a.get('j'), a.get('host')) != (
                'eval', 'NVIDIA RTX PRO 6000 Blackwell Server Edition', gpu_sha, tag, objective, row, seed,
                info['source_notebook'], info['record_sha'], info['adapter_sha'], info['graph'], info['host']):
                break
            native = {r['id']:r for g in b['graphs'] for r in g if r['hops'] == 2}
            device = {r['id']:r for r in a['rows']}
            if len(native) != 128 or set(native) != set(device):
                break
            delta, matrix, switch, full = [], [], [], []
            for key,r in native.items():
                d = device[key]
                if (r['graph'],r['recipient'],r['own'],r['donor']) != (d['graph'],d['variant'],d['target'],d['alternate']):
                    raise ValueError(f'Counterfactual answer mismatch at {key}')
                z = r['conditions']; base = z['recipient']; ref = d['direct']
                margin = ref['alternate_logit'] - ref['gold_logit']
                delta.append(base['margin'] - margin)
                matrix.append(z['target_matrices']['margin'] - base['margin'])
                full.append(z['all']['margin'] - base['margin'])
                switch.append(base['open_guess'] == ref['guess'])
            seeds.append(dict(seed=seed, matched=128, open_agreement=mean(switch),
                abs_margin_difference=percentiles([abs(x) for x in delta]), signed_margin_difference=mean(delta),
                root_mean_square_margin_difference=math.sqrt(mean(x*x for x in delta)), cpu_target_matrix_effect=mean(matrix),
                cpu_whole_cache_effect=mean(full), gpu_source=str(gpu.relative_to(source)),
                gpu_sha=hashlib.sha256(gpu.read_bytes()).hexdigest(), cpu_source_sha=pair['source_hashes'][seed]))
        if len(seeds)==2:
            results['/'.join((tag,objective,row))] = seeds
    return dict(evaluator_cpu=cpu_sha, evaluator_gpu=gpu_sha, seeds=[0,1], source='paired identical unmodified prefixes; logit = donor minus own', results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mirror',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=assess(args.mirror)
    if args.output and result['results']:
        encoded=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        temp=args.output.with_suffix('.tmp');temp.write_text(encoded);temp.replace(args.output)
    print(json.dumps(result,ensure_ascii=False))
