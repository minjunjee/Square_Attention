"""Rebuild the period 0.4..0.7 inventory and source-linked evidence tables."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'notes/인수인계/agent_reports'
PERIODS = ('0.4', '0.5', '0.6', '0.7')
MIRRORS = ('backup/cs103/results', 'backup/penguin/results', 'results')
METRICS = ('val_loss', 'val_ppl', 'val_loss_cut', 'val_ppl_cut', 'deep_d12', 'deep_d56',
           'deep_extrap', 'deep_train_d12', 'deep_train_d56', 'deep_train_cut_d12',
           'deep_train_cut_d56', 'acc_train', 'acc_hard', 'val_acc', 'metrics', 'acc_deep',
           'acc_in_dist', 'deep_train_by_depth', 'deep_train_cut_by_depth', 'acc_val',
           'acc_deep_by_squarings', 'acc_in_dist_by_squarings', 'test_reads', 'test_ns',
           'hop1', 'hop2', 'deep_by_depth', 'deep_train_extrap', 'deep_train_cut_extrap',
           'peak_mem_gb', 'step_s', 'step_s_shared', 'eval_counts')


def compact(v):
    return json.dumps(v, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def source(path, line):
    return f'{path.relative_to(ROOT)}:{line}'


def records(suffix):
    seen = set()
    for directory in MIRRORS:
        for path in sorted((ROOT / directory).glob(suffix)):
            for i, line in enumerate(path.open(), 1):
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                sig = hashlib.sha256(line.strip().encode()).digest()
                if sig not in seen:
                    seen.add(sig)
                    yield obj, source(path, i)


def write_tsv(name, fields, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(fields)
        w.writerows(rows)


def tabular_evidence(lines, start, path, tag):
    header, heading = '', ''
    for i in range(start, len(lines)):
        line = lines[i]
        if line.startswith('#') or line.startswith('**분석') or line.startswith('**결과'):
            heading = line.split('**')[-1][:130] if line.startswith('**') else line.strip('# ')
        if not line.startswith('|'):
            header = ''
            continue
        if not header:
            header = line
        elif re.fullmatch(r'[\s|:\-]+', line) is None:
            yield tag, heading, header.strip('| '), line.strip('| '), source(path, i + 1)


def main():
    official = {}
    for v in PERIODS:
        docs = sorted((ROOT / 'notes' / v).glob(v + '_* *.md'))
        codes = {p.name.split()[0] for p in (ROOT / 'code' / v).glob(v+'_*.ipynb')}
        assert {p.name.split()[0] for p in docs} == codes
        official.update({p.name.split()[0]: p for p in docs})
    raw_count = Counter()
    arms = defaultdict(set)
    run_rows, note_tables = [], []
    for r, ref in records('res_*.jsonl'):
        tag = r.get('tag')
        if tag not in official or r.get('smoke'):
            continue
        ids = {k:r[k] for k in ('label', 'arm', 'variant', 'name', 'setting', 'read',
                                 'model', 'preset', 'config', 'kind', 'problem', 'task', 'layout',
                                 'code_init','state_mode','column_fix','cleanup','aux_hop','hops_r',
                                 'hops_sample','tie_kv', 'sq_heads', 'shift_heads','plain_shift')
               if k in r and r[k] is not None}
        controls = {k: r[k] for k in METRICS if k in r and r[k] is not None}
        # Preserve the exact grouped denominators supplied by the original final evaluation.
        test = r.get('test') or {}
        if isinstance(test, dict):
            groups = {k:v['by_group'] for k,v in test.items() if isinstance(v,dict) and 'by_group' in v}
            if groups: controls['test_counts'] = groups
        raw_count[tag] += 1
        arms[tag].add(r.get('arm') or r.get('label') or r.get('variant') or r.get('read') or '원본 설정')
        run_rows.append([tag, r.get('seed',''), r.get('lr',''),r.get('steps',''),r.get('code_hash',''),
                         compact(ids), compact(controls), ref])
    result_rows, by_tag = [], defaultdict(list)
    for r, ref in records('result_0.*.jsonl'):
        tag = r.get('version') or r.get('tag')
        if tag not in official: continue
        result_rows.append([tag,r.get('interim',''),r.get('seeds',''),r.get('metric',''),
                            r.get('value',''),r.get('compare',''),r.get('target',''),r.get('setting',''),
                            r.get('verdict',''),ref])
        by_tag[tag].append((r,ref))
    main_rows = []
    for tag, path in official.items():
        lines = path.read_text().splitlines()
        d = dict(line.split(': ',1) for line in lines[1:lines[1:].index('---') + 1] if ': ' in line)
        info = lambda k: d.get(k,'').strip('"\'')
        starts = [i for i,line in enumerate(lines) if re.match(r'^\*\*결과|^##+ (결과|판정 결과)',line)]
        start = starts[0] if starts else len(lines)
        note_tables.extend(tabular_evidence(lines,start,path,tag))
        evidence = [r for r in by_tag[tag] if r[0].get('interim') is False]
        refs = ' / '.join(x[1] for x in evidence[-3:])
        main_rows.append([tag, path.stem.split(' ',1)[1], info('verdict') or info('status'),
                          info('gain_s') or info('headline'),info('analysis_s'),info('seeds'),
                          raw_count[tag], ', '.join(sorted(arms[tag])), refs,source(path,min(start+1,len(lines)))])
    write_tsv('0.4-0.7_후보전수.tsv', ['후보','제목','기록 판정','후보 노트의 원점수·비교','교란·해석','계획 시드',
                                '원 실행 기록 수','보존된 실행 행','최종 기계기록','판정 노트 줄'], main_rows)
    write_tsv('0.4-0.7_실험원행.tsv',['후보','seed','학습률','step','코드지문','실행 정의','실측 원값·분모','원본 줄'],run_rows)
    write_tsv('0.4-0.7_최종중간판정.tsv',['후보','중간','실제 seed 수','지표','후보 원값','기준 원값','목표','설정','판정','원본 줄'],result_rows)
    write_tsv('0.4-0.7_노트결과행.tsv',['후보','결과 절','열 설명','표 한 행 원문','원본 줄'],note_tables)
    print(len(main_rows),len(run_rows),len(result_rows),len(note_tables))


if __name__ == '__main__':
    main()
