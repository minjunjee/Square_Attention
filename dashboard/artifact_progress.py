"""Discover revision-matched raw measurements, even when their remaining arms are queued."""
import hashlib
import json
import re
from pathlib import Path


# Each group names the primary contrasts fixed in the candidate note before its results.
# This describes a within-experiment decision only. The research ranking is editorial.
PRIMARY_F1 = {
    '0.15_A': ('직접 1:3 교체', ('spread7-vs-none','spread7-vs-once7'), 'spread7-vs-none', 14),
    '0.15_D': ('동결 출력의 채널 정렬', ('aligned-vs-shifted','aligned-vs-spread7'), 'aligned-vs-none', 4),
    '0.15_E': ('창 밖 장기 기억의 두 번째 읽기', ('twice-vs-local','twice-vs-once','twice-vs-none'), 'twice-vs-none', 6),
    '0.15_F': ('첫 읽기의 질의 좌표 복원', ('aligned-vs-shifted','aligned-vs-direct'), 'aligned-vs-none', 4),
    '0.15_G': ('토큰별 출력 크기 복원', ('rms-vs-perm',), 'rms-vs-none', 6),
    '0.15_H': ('단일층 손실에 따른 위치 선택', ('protected-vs-damaged','protected-vs-direct'), 'protected-vs-none', 4),
}


def paired_decision(folder,version,digest,completed):
    if version not in PRIMARY_F1 or folder.name != 'sft_'+version:
        return None
    name,primary,standard,expected=PRIMARY_F1[version]
    if completed!=expected:
        return None
    try:
        data=json.loads((folder/'paired.json').read_bytes())
        if data.get('sha')!=digest:
            return None
        if version=='0.15_E':
            replay=json.loads((folder.parent/'cache_0.15_E'/'paired_generation.json').read_bytes())
            for condition in ('native','local','once','twice'):
                for seed in (0,1):
                    key=f'{condition}/s{seed}'
                    source=replay['sources'][key]
                    if replay['trained_replay'][key]['original_disagreements']!=0:
                        return None
                    if not source['path'].endswith('_05840d3c.json') or not re.fullmatch('[a-f0-9]{64}',source['sha256']):
                        return None
            observed=replay['arm_comparisons']['trained/twice-vs-native']['cached']['f1']
            primary_scores=data['comparisons']['twice-vs-none']['f1']
            if any(abs(observed[k]-primary_scores[k])>1e-9 for k in ('candidate','reference')):
                return None
        comparisons=data['comparisons']
        flags=[comparisons[key]['f1']['pass_preregistered'] for key in primary]
        if any(type(value) is not bool for value in flags):
            return None
        ref=comparisons[standard]['f1']
        delta=ref['relative_percent']
        summary=f"표준 Qwen3 SFT 대비 생성 F1 {ref['reference']*100:.2f}% → {ref['candidate']*100:.2f}% ({abs(delta):.2f}% {'나음' if delta>0 else '나쁨' if delta<0 else '동률'})."
        return dict(confirmed=all(flags),label=name,summary=summary,standard_pass=ref['pass_preregistered'],
                    source='results/'+folder.name+'/paired.json',contrasts=list(primary))
    except (OSError,ValueError,TypeError,KeyError):
        return None


def raw_progress(result_root):
    results=Path(result_root)
    summary=[]
    for folder in results.glob('*_*'):
        match=re.search(r'_(\d+\.\d+_[A-Z])$',folder.name)
        if not match or not folder.is_dir():
            continue
        version=match.group(1)
        if tuple(map(int,version.split('_')[0].split('.'))) < (0,11):
            continue
        notebooks=list((Path('code')/version.split('_')[0]).glob(version+' *.ipynb'))
        if len(notebooks)!=1:
            continue
        digest=hashlib.sha256(notebooks[0].read_bytes()).hexdigest()
        count=0;probes=0
        for f in folder.rglob('*.json'):
            if f.stat().st_size==0 or f.name.startswith(('paired','summary','progress')):
                continue
            if f.stem.endswith('_'+digest[:8]):
                valid=True
            elif f.name.startswith('probe_') or re.fullmatch(r's[0-9]+\.json',f.name):
                try:
                    data=json.loads(f.read_bytes())
                    if not isinstance(data,dict):continue
                    meta=data.get('info') or data
                    valid=any(meta.get(k)==digest for k in ('evaluator','evaluator_sha','notebook_sha','sha','code_hash'))
                except (OSError,ValueError):
                    continue
            else:
                continue
            if valid:
                if f.name.startswith('probe_'):probes+=1
                else:count+=1
        if count or probes:
            decision=paired_decision(folder,version,digest,count)
            summary.append(dict(tag=version,part='raw_'+folder.name[:52],label='완료한 측정',kind='measurement_artifact',
                                code_hash=digest,source='results/'+folder.name,completed_outputs=count,completed_probes=probes,registered_decision=decision,report_only=True))
    return summary
