"""Read the 0.14 role experiments' graph- and question-paired measurements."""
import hashlib
import json
from statistics import mean


def role_metrics(root, notes):
    output = {}
    mirror = root / 'backup/cs103'
    pins = {n['version']: n.get('nb_sha256', '') for n in notes}
    for tag, folder, arm, one in (
        ('0.14_E', 'role_ridge_ablation', 'Eroles_two', 'Eroles_one'),
        ('0.14_H', 'spelling_role_ablation', 'Sjoin_two', 'Sjoin_one'),
    ):
        if not pins.get(tag):
            continue
        report = mirror / 'results' / folder / 'paired.json'
        if not report.is_file():
            continue
        data = json.loads(report.read_bytes())
        base = 'Hanswer_all_lora'
        sources = data['sources']
        arms = (arm, one, base)
        if any(f'{a}/{s}' not in sources for a in arms for s in (0, 1)):
            continue
        def valid(a, s):
            src = sources[f'{a}/{s}']
            path = mirror / src['file']
            return (a == base or pins[tag][:8] in path.name) and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == src['sha256']
        if not all(valid(a, s) for a in arms for s in (0, 1)):
            continue
        cells = {}
        for axis, group, metric, control, label in (
            ('language', 'Hotpot', 'bpb', base, 'Hotpot 답 bpb'),
            ('accuracy', 'Hotpot', 'em', base, 'Hotpot EM'),
            ('capacity', '64', 'joint128', base, '합성 128선택'),
            ('structure', '64', 'joint128', one, '합성 독립 1회 대조'),
        ):
            stats = data['contrasts'][f'{arm}_vs_{control}'][group][metric]
            x, ref = stats['candidate'], stats['reference']
            fmt = (lambda v: f'{v:.5f}') if metric == 'bpb' else (lambda v: f'{100*v:.2f}%')
            name = '표준 LoRA' if control == base else '독립 1회'
            cells[axis] = dict(value=fmt(x), label=label, base=name, lower=metric == 'bpb', change=100*(x/ref-1),
                               detail=f'{label} · {name} {fmt(ref)} → {fmt(x)} · 2시드 · {report}')
        seconds = {a: mean(sources[f'{a}/{s}']['step_s'] for s in (0, 1)) for a in (arm, base)}
        ratio = seconds[arm] / seconds[base]
        cells['cost'] = dict(value=f'{ratio:.3f}×', label='공유 학습 걸음', base='표준 LoRA', lower=True,
                             change=100*(ratio-1), detail=f'표준 {seconds[base]:.3f}초 → 후보 {seconds[arm]:.3f}초 · {report}')
        output[tag] = cells
    return output
