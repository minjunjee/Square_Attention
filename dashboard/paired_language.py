"""Read the preregistered comparisons for Qwen's memory and query interventions."""
import hashlib
import json
from pathlib import Path
from statistics import mean


def paired_language_cells(note, root, cell):
    tag, digest = note['version'], note.get('nb_sha256', '')
    folders = {'0.17_A': 'spectral', '0.17_D': 'sft', '0.17_E': 'oblique',
               '0.17_F': 'sft', '0.17_G': 'sft'}
    if tag not in folders or len(digest) != 64:
        return {}
    mirror = root / 'backup/cs103'
    folder = mirror / 'results' / (folders[tag] + '_' + tag)
    report = folder / (f'paired_{digest[:8]}.json' if tag in ('0.17_F', '0.17_G') else 'paired.json')
    try:
        data = json.loads(report.read_bytes())
        if data['sha'] != digest:
            return {}
        if tag in ('0.17_A', '0.17_E'):
            manifests = [(data[k], 8) for k in ('qa_sources', 'wiki_sources')]
        else:
            manifests = [(data['sources'], 14 if tag == '0.17_D' else 10)]
        for manifest, expected in manifests:
            if len(manifest) != expected:
                return {}
            for src in manifest.values():
                rel = Path(src['path'])
                if rel.parts[:1] != ('results',) or '..' in rel.parts:
                    return {}
                if hashlib.sha256((mirror / rel).read_bytes()).hexdigest() != src['sha']:
                    return {}

        questions = 128 if tag == '0.17_F' else 256
        source = f'{questions}문항·2시드 · {report}'
        def metric(x, ref, label, base, detail=source, percent=True, lower=False):
            fmt = (lambda v: f'{100*v:.2f}%') if percent else (lambda v: f'{v:.4f}')
            return cell(fmt(x), label, f'{base} {fmt(ref)} → {fmt(x)} · {detail}',
                        100 * (x / ref - 1), lower, base)

        def compare(record, label, base):
            return metric(record['candidate'], record['reference'], label, base)

        if tag in ('0.17_A', '0.17_E'):
            natural = data['natural']['standard']
            comparison = 'neutral' if tag == '0.17_E' else 'sharpen'
            label = '같은 커널 λ=0' if tag == '0.17_E' else '반대 방향 강화'
            out = {
                'language': metric(natural['candidate_ppl'], natural['reference_ppl'],
                                   'WikiText-2 PPL', '원 GDN',
                                   f"{natural['eligible_documents']}문서·시드당 {natural['targets_per_seed']:,}토큰 · {report}",
                                   percent=False, lower=True),
                'accuracy': compare(data['qa']['standard']['f1'], 'Hotpot F1', '원 GDN'),
                'structure': compare(data['qa']['rotated']['f1'], 'Hotpot F1', '회전 대조'),
            }
            if tag == '0.17_E':
                out['ablation'] = compare(data['qa'][comparison]['f1'], 'Hotpot F1', label)
            return out

        if tag == '0.17_D':
            comparisons = data['comparisons']
            out = {
                'language': compare(comparisons['before/standard']['f1'], 'Hotpot F1', '정상 SFT 원 GDN'),
                'accuracy': compare(comparisons['new/standard']['em'], 'Hotpot EM', '가림 SFT 원 GDN'),
                'structure': compare(comparisons['new/aligned_one']['f1'], 'Hotpot F1', '독립 1회'),
                'ablation': compare(comparisons['new/frozen_one']['f1'], 'Hotpot F1', '동결 1회'),
            }
            step = lambda arm: mean(data['secondary'][f'{arm}/{s}']['step_s'] for s in (0, 1))
            ratio = step('aligned_two') / step('standard')
            base = '가림 SFT 원 GDN'
        else:
            if data['training_rows'] != 10 or data['questions'] != questions:
                return {}
            scores = data['scores']
            def arm(key, ref, label, base):
                return metric(scores['two'][key]['mean'], scores[ref][key]['mean'], label, base)
            base = '원 GDN 계속 학습' if tag == '0.17_F' else '근거 교사 원 GDN'
            out = {'language': arm('f1', 'native', 'Hotpot F1', base),
                   'accuracy': arm('em', 'native', 'Hotpot EM', base),
                   'structure': arm('f1', 'one', 'Hotpot F1', '독립 1회'),
                   'ablation': arm('f1', 'frozen_one', 'Hotpot F1', '동결 1회')}
            step = lambda arm: mean(data['costs'][f'{arm}_{s}']['step_time_s'] for s in (0, 1))
            ratio = step('two') / step('native')
        out['cost'] = cell(f'{ratio:.3f}×', '공유 GPU 학습 걸음',
                           f'{base} 1.000× → {ratio:.3f}× · 2시드 · {report}',
                           100 * (ratio - 1), True, base)
        return out
    except (KeyError, OSError, ValueError, TypeError, ZeroDivisionError):
        return {}
