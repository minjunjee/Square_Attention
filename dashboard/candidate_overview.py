"""Compact measured cells for the per-version overview. Keep each candidate's controls and units."""
import json
import math
import re
from pathlib import Path
from statistics import mean

AXES=('language','accuracy','structure','capacity','cost')

def cell(value,metric,detail,change=None,lower=False,base=""):
    return dict(value=value,label=metric,detail=detail,change=change,lower=lower,base=base)


def from_rank(record, origin):
    fields=[str(v).split(' / ') for v in record]
    axes={}
    for axis,columns,patterns in (
        ('language',(3,5),(r'HotpotQA F1',r'WikiText.*PPL',r'PPL',r'bpb',r'검증 손실')),
        ('accuracy',(3,),(r'HotpotQA EM',r'2Wiki F1',r'정답률',r'F1',r'EM')),
        ('structure',(4,),(r'외부|Transformer|객관식',r'독립 한 번|별도 학습 1회',r'대비|PPL|F1|정답')),
        ('ablation',(4,),(r'같은 가중치.*(?:F1|동시 정답|PPL)',r'동결.*(?:1회|제거|끄기|끔)')),
        ('capacity',(2,),(r'두 단계.*정답|MQAR',r'정답|회상')),
        ('cost',(1,),(r'전체 문서 입력 시간',r'전체 CUDA 업데이트|전체 학습 걸음 시간|전체 업데이트 시간',r'전체.*시간',r'전체.*FLOPs',r'걸음 시간',r'step 시간',r'학습 시간',r'층.*시간'))):
        choices=[raw for i in columns for raw in fields[i] if re.match(r'^[+−–-]?\d',raw.strip())]
        raw=next((raw for pat in patterns for raw in choices if re.search(pat,raw)),None)
        if not raw:continue
        parts=raw.split(' · ')
        if len(parts)<2:continue
        value,label=parts[:2];delta=re.search(r'\(([+−-][\d.]+)%\)\s*$',label)
        change=float(delta[1].replace('−','-')) if delta else None
        if change is None and axis=='cost' and value.endswith('×'):
            try:change=100*(float(value[:-1])-1)
            except ValueError:pass
        label=re.sub(r'\s*\([^)]*\)','',label).strip();label=label.replace('HotpotQA ','Hotpot ').replace('두 단계 합성 Qwen 128선택 동시 정답','합성 128선택').replace('두 단계 문맥 회상 64선택 정답률','두 단계 64선택').replace('별도 학습 1회 대비 128선택 동시 정답','독립 1회 대조').replace('전체 문서 입력 시간','문서 입력').replace('전체 CUDA 업데이트 시간','학습 걸음').replace('전체 학습 걸음 시간','학습 걸음');axes[axis]=cell(value,'GDN 대비 PPL' if '검증 손실' in label else label,raw+' · '+origin,change,axis=='cost' or (bool(re.search(r'PPL|bpb|손실|순위',label,re.I)) and '검증 손실' not in label),re.sub(r'\s+[-+−]?\d[\d.,]*(?:[%×])?$', '', parts[-1]) if len(parts)>2 else '')
    return axes


def from_standard(record):
    x,ref,metric=record.get('value'),record.get('compare'),record.get('metric','')
    if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x):return None
    if re.search('무효|제외|잘못된|폐기',str(record.get('verdict',''))):return None
    limit=record.get('limit');delta=None;scale=1;unit='';lower=record.get('better')=='lower'
    if '최종 검증 손실' in metric:axis,label='language','검증 NLL'
    elif re.search('^실제 다단계 QA로 미세조정.*F1',metric):axis,label,unit='accuracy','QA F1','%'
    elif limit in ('표현 용량','다른 구조와 비교') and '쌍' in metric and '정답률' in metric and 0<=x<=1:axis,label,scale,unit=('capacity' if limit=='표현 용량' else 'structure'),'MQAR',100,'%'
    elif limit=='학습 비용' and re.search('시간 비|시간의 비',metric):axis,label,unit='cost','전체 학습 시간' if '전체' in metric else '층 시간','×'
    elif limit=='배운 깊이 정답률' and '정답률' in metric and '문장 틀' in metric and 0<=x<=1:axis,label,scale,unit='accuracy','합성 정답',100,'%'
    else:return None
    if isinstance(ref,(float,int)) and ref>0:delta=100*(x/ref-1)
    if axis=='language' and isinstance(ref,(float,int)):   # perplexity against the same-seed comparison: 100·(1−exp(Δ)), + = better (audit 11:25)
        delta=100*(1-math.exp(x-ref));lower=False;label='GDN 대비 PPL' if re.search(r'gdn|기존 층',metric,re.I) else 'PPL 비교 대비'
    detail=metric+' · '+str(record.get('part',''))+' · '+str(record.get('host',''))+' · '+str(record.get('seeds',''))+'시드';
    if ref is not None:detail+=f' · 기준 {ref*scale:.3f}{unit} → 후보 {x*scale:.3f}{unit}'
    result=cell(f'{x*scale:.2f}{unit}',label,detail,delta,lower)
    if record.get('interim'):
        result['interim']=True
    return axis,result


def paired_hotpot(note,mirror,reports):
    tag=note['version'];sha=note.get('nb_sha256','');out={}
    if not sha or not re.fullmatch(r'\d+\.\d+_[A-Z]',tag):return out
    paths=list((mirror/('sft_'+tag)).glob('paired*json'))+list(reports.glob(tag+'*문항짝.json'))+list(reports.glob(tag+'*실문서_두시드_짝비교.json'))
    for p in paths:
        try:d=json.loads(p.read_bytes())
        except (ValueError,OSError):continue
        if d.get('notebook_sha')!=sha:continue
        base=d.get('contrasts',{}).get('0.11_C/all_lora',{});f=base.get('f1');em=base.get('em');bpb=base.get('bpb')
        if not all(isinstance(v,dict) and isinstance(v.get('ci95'),list) and len(v['ci95'])==2 and all(isinstance(v.get(k),(int,float)) for k in ('candidate','reference','relative_pct')) for v in (f,em,bpb)):continue
        if not d.get('train') or not d.get('dev') or not d.get('sources'):continue
        origin=str(p);base_name='표준 LoRA'
        def metric(v,label):
            return cell(f'{100*v["candidate"]:.2f}%',label,f'{label} · {base_name} {100*v["reference"]:.2f}% → {100*v["candidate"]:.2f}% · 128문항·2시드 · {origin}',v['relative_pct'],base=base_name)
        out['language']=metric(f,'Hotpot F1');out['accuracy']=metric(em,'Hotpot EM');one=d['contrasts'].get('frozen/one',{}).get('f1');
        if one:
            out['structure']=cell(f'{100*one["candidate"]:.2f}%','동결 1회 대조',f'Hotpot F1 · 같은 최종 가중치 1회 {100*one["reference"]:.2f}% → 2회 {100*one["candidate"]:.2f}% · {origin}',one['relative_pct'],base='동결 1회')
        times=d.get('cost',{});bases=[v['step_time_s'] for k,v in times.items() if k.startswith('0.11_C/all_lora') and v.get('step_time_s')];others={re.sub(r'/?s?[01]$','',key) for key in times if not key.startswith('0.11_C/')};comparators=set(d['contrasts']);arms=others-comparators
        if len(arms)==1 and len(bases)==2:
            arm=arms.pop();vals=[v['step_time_s'] for key,v in times.items() if re.sub(r'/?s?[01]$','',key)==arm and v.get('step_time_s')]
            if len(vals)==2:
                x=mean(vals)/mean(bases);out['cost']=cell(f'{x:.3f}×','학습 걸음',f'공유 GPU · 표준 LoRA {mean(bases):.3f}초 → {arm} {mean(vals):.3f}초 · {origin}',100*(x-1),True,'표준 LoRA')
        break
    return out


# These are the registered arms. Sorting candidate scores never selects a row here.
QWEN_COMPARISONS = {
    '0.16_J': ('twice', 'standard', 'same_weight_once', '같은 가중치·한 번 읽기'),
    '0.16_I': ('rare', 'standard', 'items_off', '같은 가중치·포인터 끔'),
    '0.16_G': ('aligned_two', 'standard', 'rotated_two', '회전한 질문 주소·2회'),
    '0.16_F': ('split_two', 'standard', 'split_one', '분리 쓰기·독립 1회'),
    '0.16_A': ('selected_two', 'none', 'selected_one', '같은 층 1회'),
    '0.15_A': ('spread7', 'none', 'once7', '같은 7층 1회'),
    '0.15_C': ('two', 'standard', 'independent_one', '독립 1회'),
    '0.15_D': ('aligned', 'none', 'shifted', '교란 교사'),
    '0.15_E': ('twice', 'none', 'once', '독립 1회'),
    '0.15_F': ('aligned', 'none', 'shifted', '좌표 교란'),
    '0.15_G': ('rms', 'none', 'perm', '크기 순열'),
    '0.15_H': ('protected', 'none', 'direct', '균등 배치'),
    '0.15_I': ('twice', 'none', 'once', '주소 1회'),
    '0.15_J': ('protectedW', 'native', 'balancedW', '균등 배치+창'),
    '0.15_K': ('normalized', 'standard', 'fixed', '고정 혼합'),
}


def public_qwen_cells(note, root):
    import hashlib
    tag = note['version']
    digest = note.get('nb_sha256')
    if tag not in QWEN_COMPARISONS or not digest:
        return {}
    candidate, standard, alternate, alt_label = QWEN_COMPARISONS[tag]
    base_label = 'Qwen3.5 2단계 SFT' if tag in ('0.15_C','0.16_F','0.16_G','0.16_I') else 'Qwen3 표준 SFT'
    questions = 256 if tag == '0.16_G' else 128
    mirrors = [root / 'backup/cs103', root]
    report_name = f'paired_{digest[:8]}.json' if tag == '0.16_I' else 'paired.json'
    reports = [m / 'results' / ('sft_' + tag) / report_name for m in mirrors]
    for path in sorted((p for p in reports if p.is_file()),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        try:
            report = json.loads(path.read_bytes())
            if report.get('sha',digest) != digest:
                continue
            if tag == '0.15_K':
                # This study stores paired arm means under its notebook revision.
                metrics = report['metrics']
                for arm in (candidate,standard,alternate):
                    for seed in (0,1):
                        if not isinstance(metrics[f'{arm}/{seed}']['f1'],(int,float)):
                            raise ValueError('incomplete seed')
                def kmean(arm,key):
                    return mean(metrics[f'{arm}/{seed}'][key] for seed in (0,1))
                out={}
                for axis,key,arm,name in (('language','f1',standard,base_label),('accuracy','em',standard,base_label),('structure','f1',alternate,alt_label)):
                    own,base=kmean(candidate,key),kmean(arm,key)
                    label='Hotpot '+key.upper()
                    out[axis]=cell(f'{own*100:.2f}%',label,f'{name} {base*100:.2f}% → {own*100:.2f}% · 답 bpb {kmean(arm,"bpb"):.5f} → {kmean(candidate,"bpb"):.5f} · {path}',100*(own/base-1),base=name)
                own,base=kmean(candidate,'step_time_s'),kmean(standard,'step_time_s')
                out['cost']=cell(f'{own/base:.3f}×','SFT 걸음',f'공유 GPU 표준 {base:.3f}초 → {own:.3f}초 · {path}',100*(own/base-1),True,base_label)
                return out
            sources = report['sources']
            rows = {}
            for arm in (candidate,standard,alternate):
                if arm in ('same_weight_once','items_off'):
                    if candidate in rows and all(arm in r for r in rows[candidate]):
                        rows[arm] = [dict(r, items=r[arm]) for r in rows[candidate]]
                    continue
                result = []
                for seed in (0,1):
                    source_key = f'{arm}_{seed}' if tag == '0.16_I' else f'{arm}/{seed}'
                    src = sources.get(source_key,{})
                    relative = Path(src.get('path',''))
                    if relative.is_absolute() or '..' in relative.parts or relative.parts[:1] != ('results',):
                        break
                    for mirror in mirrors:
                        raw = mirror / relative
                        if not raw.is_file():
                            continue
                        contents = raw.read_bytes()
                        if hashlib.sha256(contents).hexdigest() != (src.get('sha256') or src.get('sha')):
                            continue
                        data = json.loads(contents)
                        if data.get('seed') != seed or (arm == candidate and data.get('notebook_sha') != digest):
                            continue
                        items = data.get('items',[])
                        if len(items) == questions and len({v['id'] for v in items}) == questions:
                            result.append(data)
                        break
                if len(result) == 2:
                    rows[arm] = result
            if candidate not in rows or standard not in rows:
                continue
            reference = rows[standard]
            signature = lambda x: (x['train_manifest'],x['dev_manifest'],x['order_sha'],[(v['id'],v['answer']) for v in x['items']])
            aligned = {k:r for k,r in rows.items() if all(signature(a)==signature(b) for a,b in zip(r,reference))}
            if candidate not in aligned:
                continue
            def metric(arm,key):
                return mean(v[key] for data in aligned[arm] for v in data['items'])
            def measured(key,label,arm,base_name):
                own,base = metric(candidate,key),metric(arm,key)
                detail=f'{label} · {base_name} {base*100:.2f}% → {own*100:.2f}% · {questions}문항·2시드 · {path}'
                if key=='f1':
                    detail+=f' · 답 bpb {metric(arm,"bpb"):.5f} → {metric(candidate,"bpb"):.5f}'
                return cell(f'{own*100:.2f}%',label,detail,100*(own/base-1) if base else None,base=base_name)
            output={'language':measured('f1','Hotpot F1',standard,base_label),'accuracy':measured('em','Hotpot EM',standard,base_label)}
            if alternate in aligned:
                output['structure']=measured('f1','대조 F1',alternate,alt_label)
            if all(r.get('step_time_s',0)>0 for arm in (candidate,standard) for r in aligned[arm]):
                own,base=[mean(r['step_time_s'] for r in aligned[arm]) for arm in (candidate,standard)]
                ratio=own/base
                if tag in ('0.16_F','0.16_G','0.16_I','0.16_J'):
                    output['cost']=cell(f'{own:.3f}초','공유 SFT 걸음',f'{base_label} {base:.3f}초 · 서로 다른 시각·동시 작업. 속도 우위 미판정 · {path}',base=base_label)
                    return output
                output['cost']=cell(f'{ratio:.3f}×','SFT 걸음',f'공유 GPU 전체 SFT 걸음 · {base_label} {base:.3f}초 → {own:.3f}초 · {path}',100*(ratio-1),True,base_label)
            return output
        except (KeyError,ValueError,TypeError,OSError):
            continue
    return {}


def frozen_copy_cells(note,root):
    tag=note['version']
    digest=note.get('nb_sha256','')
    folders={'0.15_L':'copy_read_0.15_L','0.15_Lword':'copy_word_0.15_Lword'}
    if tag not in folders or not re.fullmatch('[a-f0-9]{64}',digest):
        return {}
    for mirror in (root,root/'backup/cs103'):
        folder=mirror/'results'/folders[tag]
        try:
            report=json.loads((folder/f'paired_{digest[:8]}.json').read_bytes())
            if (report['sha'],report['questions'],report['seeds'])!=(digest,128,2):
                continue
            rows=[]
            for seed in (0,1):
                raw=json.loads((folder/f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json').read_bytes())
                if raw['identity'][0]!=digest or raw['seed']!=seed or len(raw['items'])!=128:
                    raise ValueError('unmatched replay')
                rows.extend(raw['items'])
            out={}
            for axis,key,arm,base_name in (('language','f1','standard','Qwen3.5 2단계 SFT'),('accuracy','em','standard','Qwen3.5 2단계 SFT'),('structure','f1','one','같은 가중치 1회')):
                own,base=[mean(row['arms'][condition][key] for row in rows) for condition in ('two',arm)]
                out[axis]=cell(f'{100*own:.2f}%','Hotpot '+key.upper(),f'{base_name} {100*base:.2f}% → {100*own:.2f}% · 128문항·두 시드 · {folder}',100*(own/base-1),base=base_name)
            return out
        except (KeyError,ValueError,OSError,TypeError):
            continue
    return {}


def completed_answer_cells(note,root):
    tag,digest=note['version'],note.get('nb_sha256','')
    if tag not in ('0.15_M','0.15_B') or not re.fullmatch('[a-f0-9]{64}',digest):
        return {}
    early = tag == '0.15_B'
    name = 'answer_path_0.15_B' if early else 'bridge_0.15_M'
    for mirror in (root,root/'backup/cs103'):
        folder=mirror/'results'/name
        path=folder/(f'paired_{digest[:8]}.json' if early else 'paired.json')
        try:
            data=json.loads(path.read_bytes())
            if data['sha']!=digest:
                continue
            if early:
                if data.get('complete') is not True:
                    continue
                stats=data['summary']
                base='Qwen3.5 표준 SFT'
                metrics={axis:(stats[key]['early_two'],stats[key]['all_lora'],label,base)
                         for axis,key,label in [('language','f1','Hotpot F1'),('accuracy','em','Hotpot EM')]}
            else:
                primary=data['comparisons']['two_ordered--standard_ordered']
                contrast=data['comparisons']['two_ordered--two_reversed']['f1']
                base='표준의 같은 재조회'
                metrics={axis:(primary[key]['candidate'],primary[key]['reference'],label,base)
                         for axis,key,label in [('language','f1','Hotpot F1'),('accuracy','em','Hotpot EM')]}
                metrics['structure']=(contrast['candidate'],contrast['reference'],'대조 F1','역순 사실')
            out={}
            for axis,(own,ref,label,base_name) in metrics.items():
                out[axis]=cell(f'{own*100:.2f}%',label,f'{base_name} {ref*100:.2f}% → {own*100:.2f}% · 128문항·2시드 · {path}',100*(own/ref-1),base=base_name)
            if not early:
                cost=[data['details'][f'two/s{seed}']['variants']['ordered'] for seed in (0,1)]
                ratio=sum(x['total_seconds'] for x in cost)/sum(x['direct_seconds'] for x in cost)
                out['cost']=cell(f'{ratio:.3f}×','전체 응답 시간',f'중간 사실 생성 및 두 번째 답 시간 합계 · 같은 Square 직접 답 1.000× · 공유 GPU · {path}',100*(ratio-1),True,'직접 답')
            return out
        except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError):
            continue
    return {}


def recent_language_cells(note, root):
    tag, digest = note['version'], note.get('nb_sha256', '')
    if tag not in ('0.16_A', '0.16_B') or not re.fullmatch('[a-f0-9]{64}', digest):
        return {}
    for mirror in (root/'backup/cs103/results', root/'results'):
        try:
            if tag == '0.16_A':
                held_sha = 'edf0f0f4b1172dd2cc6a892cbaa23e709f67e284df0eb129e21dd3eb0444024c'
                folder = mirror/'held_0.16_Aheld'
                report = json.loads((folder/'paired.json').read_bytes())
                frozen = json.loads((folder/'frozen.json').read_bytes())
                if not report['complete_replay'] or report['sha'] != held_sha or frozen['sha'] != held_sha:
                    continue
                groups, n, dataset = {}, 512, '독립 Hotpot'
                for arm in ('selected_two', 'standard', 'selected_one'):
                    group = []
                    for seed in (0,1):
                        r = json.loads((folder/f'rows_{arm}_{seed}_{held_sha[:8]}.json').read_bytes())
                        ident = r['identity']
                        if (ident[0],ident[2],ident[-2:]) != (held_sha,frozen['token_and_gold_sha'],[seed,arm]):
                            raise ValueError('held-out identity')
                        if arm != 'standard' and ident[3] != digest:
                            raise ValueError('training checkpoint revision')
                        items = [q for q in r['items'] if q['part']=='heldout']
                        if len(items)!=n or [q['id'] for q in items] != frozen['ids']:
                            raise ValueError('held-out question mismatch')
                        group.extend(items)
                    groups[arm] = group
                candidate, alternate, base_name = 'selected_two', 'selected_one', 'Qwen3 표준 SFT'
                resources = {}
                cap_sha = 'a6d22f8b969dff61dcda8a7ba5e2357d75e3b475c9cdee04d7379483c0d64d2e'
                cap_path = mirror/'capacity_0.16_Acapacity'/f'paired_{cap_sha[:8]}.json'
                if cap_path.is_file():
                    cap = json.loads(cap_path.read_bytes())
                    if (cap['sha'],cap['primary'],cap['graph_clusters']) == (cap_sha,'64/compose',64):
                        condition = cap['conditions']['64/compose']
                        own = condition['selected_two']['accuracy']
                        ref = condition['standard']['accuracy']
                        details = f'64사실·두 연결·64그래프·2시드 · 표준 {ref*100:.2f}% → 두 번 {own*100:.2f}% · {cap_path}'
                        resources['capacity'] = cell(f'{own*100:.2f}%','64사실 조합 정답률',details,100*(own/ref-1),base=base_name)
            else:
                folder = mirror/'sft_0.16_B'
                report = json.loads((folder/f'paired_{digest[:8]}.json').read_bytes())
                if report['sha'] != digest:
                    continue
                groups = {name:[] for name in ('two','one','standard')}
                step_times = {name:[] for name in groups}
                n, dataset = 128, 'Hotpot'
                for seed in (0,1):
                    standard = json.loads((mirror/'sft_0.15_C/standard'/f'all_lora_s{seed}_e00f3ace_6facf072.json').read_bytes())
                    if standard['notebook_sha'] != '6facf072d4534475f8daadc1cbb2e211be3576aa71790b099ef4fc946828a17f':
                        raise ValueError('standard checkpoint revision')
                    for arm in groups:
                        r = standard if arm=='standard' else json.loads((folder/arm/f'{arm}_s{seed}_e00f3ace_{digest[:8]}.json').read_bytes())
                        if arm!='standard' and (r['notebook_sha'],r['row'])!=(digest,arm):
                            raise ValueError('candidate revision')
                        if r['seed']!=seed or r['steps']!=64 or len(r['items'])!=n or any(r[k]!=standard[k] for k in ('stage1_sha','order_sha','train_manifest','dev_manifest','weight_sha','total_train_tokens')):
                            raise ValueError('unmatched training')
                        if [q['id'] for q in r['items']]!=[q['id'] for q in standard['items']]:
                            raise ValueError('unmatched questions')
                        groups[arm].extend(r['items'])
                        step_times[arm].append(r['step_time_s'])
                candidate, alternate, base_name = 'two','one','Qwen3.5 2단계 SFT'
                ratio = mean(step_times[candidate])/mean(step_times['standard'])
                resources = {'cost':cell(f'{ratio:.3f}×','전체 학습 걸음','두 시드 · 공유 GPU · '+str(folder),100*(ratio-1),True,base_name)}
            for axis, field, ref, label in (('language','f1','standard',base_name),('accuracy','em','standard',base_name),('structure','f1',alternate,'같은 층 독립 1회')):
                own, base = [100*mean(q[field] for q in groups[g]) for g in (candidate,ref)]
                description = f'{label} {base:.2f}% → {own:.2f}% · {n}문항·두 시드 · {folder}'
                resources[axis] = cell(f'{own:.2f}%',dataset+' '+field.upper(),description,100*(own/base-1),base=label)
            return resources
        except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError,IndexError):
            continue
    return {}


def overview_cells(notes,top,standards,costs,root=Path('.')):
    from candidate_notes import enrich_notes
    enrich_notes(notes, root)
    output={n['version']:{} for n in notes if n['type']=='candidate'}
    for row in sorted(standards,key=lambda t:(not bool(t.get('interim')),str(t.get('time','')))):
        parsed=from_standard(row)
        if parsed and row['version'] in output:output[row['version']][parsed[0]]=parsed[1]
    # Preserve the measured range if the ledger contains different candidate arms or batches.
    from collections import defaultdict
    speed=defaultdict(list)
    for row in costs:
        tag,val=row.get('tag'),row.get('ratio');arm=str(row.get('row',''))
        if tag in output and isinstance(val,(int,float)) and val>0 and row.get('kind')=='probe' and arm not in ('gdn','tf','transformer','all_lora','zero_shot'):
            speed[tag].append(row)
    for tag,measurements in speed.items():
        if 'cost' in output[tag]:continue
        ratios=[r['ratio'] for r in measurements];lo,hi=min(ratios),max(ratios)
        value=f'{lo:.3f}×' if lo==hi else f'{lo:.2f}–{hi:.2f}×'
        labels=sorted({f'{r.get("row")} · {r.get("host")} · {r.get("gpu")} · 배치 {r.get("bs")} · 공유 {r.get("busy")}' for r in measurements})
        detail='대조군 1.000× · '+' / '.join(labels)+' · model_cost'
        output[tag]['cost']=cell(value,'걸음 실측' if lo==hi else '걸음 실측 범위',detail,100*(lo-1) if lo==hi else None,True)
    for n in notes:
        if n.get('version') in output and n.get('type')=='candidate':output[n['version']].update(paired_hotpot(n,root/'backup/cs103/results',root/'notes/인수인계/agent_reports'))
    for n in notes:
        if n.get("version") in QWEN_COMPARISONS:
            output[n["version"]].update(public_qwen_cells(n,root))
        elif n.get("version") in ("0.15_L","0.15_Lword"):
            output[n["version"]].update(frozen_copy_cells(n,root))
        elif n.get("version") in ("0.15_M","0.15_B"):
            output[n["version"]].update(completed_answer_cells(n,root))
    if top:
        current={row[0].split(' · ')[1].split()[0] for row in top.get('rows',[]) if len(row[0].split(' · '))>1}
        for row in reversed(top.get('archive',[])):
            parts=row[0].split(' · ');name=parts[1];tag=name.split()[0]
            if tag in output and tag not in current:output[tag].update(from_rank(row,name+' · '+str(top.get('source',''))))
        for tag in current:   # a candidate on the current leaderboard shows that board's values only (audit 11:25)
            if tag in output:output[tag]={}
        judged={}
        for r in sorted(standards,key=lambda t:str(t.get('time',''))):   # the row a candidate's record names before its results: that leaderboard row fills the candidate's cells
            m=re.search(r'판정 행 ([\w-]+)',str(r.get('metric','')))
            if m:judged[r.get('version')]=m.group(1)
        ordered=sorted(reversed(top.get('rows',[])),key=lambda row:row[0].split(' · ')[1].split()[1:2]==[judged.get(row[0].split(' · ')[1].split()[0])] if len(row[0].split(' · '))>1 else False)
        for row in ordered:
            parts=row[0].split(' · ');name=parts[1];tag=name.split()[0]
            if tag in output:output[tag].update(from_rank(row,name+' · '+str(top.get('source',''))))
    for n in notes:
        if n['version'] in ('0.16_A','0.16_B') and n['version'] in output:
            output[n['version']].update(recent_language_cells(n,root))
    # The same 128 question strings and answer bytes were passed through different tokenizers.
    m=root/'backup/cs103/results/sft_0.14_M/paired.json'
    if m.is_file():
        import hashlib
        d=json.loads(m.read_bytes());sources=d.get('sources',{});pairs=d.get('comparisons',{})
        expected=[sources.get('Transformer++/all_lora/'+str(seed),{}) for seed in (0,1)]
        def matches(rec):
            path=root/'backup/cs103'/rec.get('path','')
            return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==rec.get('sha256')
        if '0.11_D/square' in pairs and all(matches(src) for src in expected):
            def external(metric,label,comp,reverse=False):
                s=pairs[comp][metric];a,b=(s['reference'],s['candidate']) if reverse else (s['candidate'],s['reference']);base='Transformer++ 1.3B' if reverse else ('Transformer++ 원본' if comp.startswith('Transformer++') else 'Qwen3.5 표준 LoRA');return cell(f'{a*100:.2f}%',label,f'{label} · {base} {b*100:.2f}% → {a*100:.2f}% · 동일 문항·모델별 토크나이저 · {m}',100*(a/b-1),base=base)
            if '0.14_M' in output:
                output['0.14_M'].update(language=external('f1','Hotpot F1','Transformer++/zero_shot'),accuracy=external('em','Hotpot EM','Transformer++/zero_shot'),structure=external('f1','Qwen3.5 대조','0.11_C/all_lora'))
            for tag,comp in [('0.11_C','0.11_C/all_lora'),('0.11_D','0.11_D/square'),('0.11_I','0.11_I/all_lora')]:
                if tag in output and comp in pairs:output[tag]['structure']=external('f1','Transformer++ 대조',comp,True)
    from role_metrics import role_metrics
    output.update(role_metrics(root, notes))
    from paired_language import paired_language_cells
    for n in notes:
        if n['version'] in output:
            output[n['version']].update(paired_language_cells(n,root,cell))
    return output
