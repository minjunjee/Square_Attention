"""Show end-to-end frozen-model cleanup beside the earlier role-provided diagnostic."""
import hashlib
import json
from pathlib import Path


def cleanup_scores(mirror):
    books=list(Path('code/0.14').glob('0.14_Knative *.ipynb'))
    if len(books)!=1:return {}
    sha=hashlib.sha256(books[0].read_bytes()).hexdigest();scores={}
    for letter in ('E','F','H'):
        parent='0.14_'+letter;folder=mirror/'results/cleanup_native_0.14_K'/parent;path=folder/'paired.json'
        if not path.is_file():continue
        data=json.loads(path.read_bytes())
        if (data.get('parent'),data.get('evaluator'),data.get('seeds'),data.get('graphs'),data.get('words'))!=(parent,sha,[0,1],64,29200):continue
        hashes=[]
        for seed in (0,1):
            p=folder/f'{seed}_{sha[:8]}.json'
            if not p.is_file():break
            blob=p.read_bytes();d=json.loads(blob)
            if (d.get('phase'),d.get('evaluator'),d.get('host'),d.get('parent'),d.get('seed'),len(d.get('rows',[])))!=('eval',sha,'aiclass',parent,seed,256):break
            hashes.append(hashlib.sha256(blob).hexdigest())
        if len(hashes)!=2 or data.get('sources')!=hashes:continue
        baseline='같은 '+parent+' 연속 읽기'
        for key,field,col in [('joint_open','전체 어휘 동시 정답',2),('joint_combined','128선택 동시 정답',2),('both_edits_open','편집 전후 네 답 모두',3)]:
            rec=data['contrasts']['predicted_vs_continuous'][key]
            scores[col,'두 단계 '+letter+' Qwen '+field]=(2,'acc',rec['candidate'],rec['reference'],64,'그래프',baseline)
        rec=data['contrasts']['predicted_vs_permuted']['joint_open']
        scores[4,letter+' 단어 순열 대비 전체 어휘 동시 정답']=(2,'acc',rec['candidate'],rec['reference'],64,'그래프',parent+' 단어 순열')
    return scores
