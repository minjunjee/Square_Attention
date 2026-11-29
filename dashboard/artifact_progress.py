"""Discover revision-matched raw measurements, even when their remaining arms are queued."""
import hashlib
import json
import re
from pathlib import Path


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
            summary.append(dict(tag=version,part='raw_'+folder.name[:52],label='완료한 측정',kind='measurement_artifact',
                                code_hash=digest,source='results/'+folder.name,completed_outputs=count,completed_probes=probes,report_only=True))
    return summary
