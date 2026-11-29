"""Direct comparisons for role-blind Qwen inference after covariance-corrected writes."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def finished(mirror, tag, mode, row, seed):
    books = list(Path('code', tag.split('_')[0]).glob(tag + ' *.ipynb'))
    if len(books) != 1:
        return None
    sha = hashlib.sha256(books[0].read_bytes()).hexdigest()
    path = mirror / 'results' / ('sft_' + tag) / mode / f'{row}_s{seed}_e00f3ace_{sha[:8]}.json'
    if not path.is_file():
        return None
    d = json.loads(path.read_bytes())
    identity = (sha, tag, row, seed, 'aiclass', 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 'train', 64, 51252, 0)
    if tuple(d.get(k) for k in ('notebook_sha','tag','row','seed','host','gpu','mode','steps','total_train_tokens','train_word_overlap')) != identity:
        return None
    if d.get('write_mode' if tag == '0.14_F' else 'objective') != mode:
        return None
    return d


def answers(record, suffix=''):
    """Each graph edit supplies two questions with one shared 128-word answer bank."""
    first = record.get('same_start' + suffix, [])
    second = record.get('recall' + suffix, [])
    if len(first) != 256 or len(second) != 512:
        return None
    x = {(r['graph'], r['variant']): r for r in first if r['size'] == 64}
    y = {(r['graph'], r['variant']): r for r in second if (r['size'], r['hops']) == (64, 2)}
    if set(x) != set(y) or set(x) != {(g,v) for g in range(64) for v in (0,1)}:
        return None
    order, closed, opened = [], [], []
    for key in sorted(x):
        a, b = x[key], y[key]
        if a['id'] != b['id'] + '/same_start' or (a['target'], b['target']) != (b['mid'], a['end_target']):
            return None
        order.append((b['id'], a['target'], b['target']))
        closed.append(a['combined_guess'] == a['target'] and b['combined_guess'] == b['target'])
        opened.append(a['open_guess'] == a['target'] and b['open_guess'] == b['target'])
    return order, mean(closed), mean(opened)


def ridge_scores(mirror):
    comparisons = [('0.13_H','answer','all_lora','', '같은 그래프 표준 LoRA'),
                   ('0.14_F','aligned','one','', '별도 학습 1회'),
                   ('0.14_F','misaligned','two','', '공분산 회전 2회'),
                   ('0.14_F','aligned','two','_one', '같은 가중치 1회'),
                   ('0.14_E','roles','two','', '같은 역할 선택기 델타 2회')]
    results = {}
    candidates = [finished(mirror, '0.14_F', 'aligned', 'two', seed) for seed in (0, 1)]
    if not any(candidates):
        return results
    for tag, mode, row, suffix, label in comparisons:
        by_seed = []
        for seed, cand in enumerate(candidates):
            if cand is None:
                continue
            ref = cand if suffix else finished(mirror, tag, mode, row, seed)
            if ref is None or any(cand.get(k) != ref.get(k) for k in ('revision','weight_sha','train_manifest','dev_manifest',
                'j_manifest','j_sha','answer_bank','bridge_bank','order_sha','standard_lora_initial_sha')):
                continue
            ca, rb = answers(cand), answers(ref, suffix)
            qa_ids = lambda d: [(x['id'],x['answer'],x['answer_bytes']) for x in d['items']]
            if not ca or not rb or ca[0] != rb[0] or len(cand.get('items', [])) != 128 or qa_ids(cand) != qa_ids(ref):
                continue
            by_seed.append((ca, rb, cand, ref))
        if not by_seed:
            continue
        standard = tag == '0.13_H'
        n = len(by_seed)
        for key, metric in ((1,'128선택'), (2,'전체 어휘')):
            name = '두 단계 합성 Qwen ' + metric + ' 동시 정답' if standard else label + ' 대비 ' + metric + ' 동시 정답'
            results[2 if standard else 4, name] = (n, 'acc', mean(v[0][key] for v in by_seed), mean(v[1][key] for v in by_seed), 64, '그래프', label)
        if standard:
            for name, field, col in [('HotpotQA F1','f1',3), ('HotpotQA EM','em',3), ('HotpotQA 정답 bpb','bpb',5)]:
                results[col,name] = (n, field, mean(v[2][field] for v in by_seed), mean(v[3][field] for v in by_seed), 128, '문항', label)
            results[1,'전체 업데이트 시간(공유)'] = (n, 'time_ratio', mean(v[2]['step_time_s'] for v in by_seed), mean(v[3]['step_time_s'] for v in by_seed), 64, '걸음', label)
    books = list(Path('code/0.14').glob('0.14_N *.ipynb'))
    if len(books) == 1:
        sha = hashlib.sha256(books[0].read_bytes()).hexdigest()
        timing = mirror/'results/cost_0.14_N'/f'time_{sha[:8]}.json'
        if timing.is_file():
            d = json.loads(timing.read_bytes())
            if (d['sha'],d['host'],d['gpu'],len(d['rows']),len(d['quiet'])) == (sha,'aiclass','NVIDIA RTX PRO 6000 Blackwell Server Edition',160,10):
                shared = '단독' if all(d['quiet']) else '공유'
                for phase,title in [('prefill','문서 입력'),('decode','캐시 생성')]:
                    groups = [[r for r in d['rows'] if (r['phase'],r['label'])==(phase,label)] for label in ('ridge','standard')]
                    keys = lambda rows:{(r['question'], r['length'], r['rep']) for r in rows}
                    if len(groups[0])!=40 or keys(groups[0])!=keys(groups[1]):continue
                    for metric,unit in [('full_ms','전체'),('selected_ms','선택 두 층')]:
                        v,ref=[median(r['full_ms'] if metric=='full_ms' else sum(r['layers_ms']) for r in g) for g in groups]
                        if abs(v/ref-d['summary'][phase]['ratio'][metric])<1e-7:
                            results[1,unit+' '+title+' 시간('+shared+')']=(1,'time_ratio',v,ref,40,'회','동일 장치 표준 LoRA')
    return results
