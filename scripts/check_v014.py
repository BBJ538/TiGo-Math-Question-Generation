"""Read-only checks of data lineage, arithmetic, training and paired evaluation."""
import sys,math,json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from experiment_v014 import ROOT,MODELS,RUN,AD,OUT,GROUPS,NEW
from build_v014 import D,TRAIN,VALID,tasks,replay,bank
from import_v013 import read,sha
from score_v005_probe import judge
from generate_v010 import probes
from overlap_v013 import normalize
def load(p):return json.loads(p.read_text('utf8'))
def check_answer(b):
    k=b['kind']
    p=b['params']
    a=b['answer']
    if k=='buy':
        x,y,n,lo,hi=p
        sols=lambda t:[(i,lo-n*i) for i in range(1,lo+1) if lo-n*i>0 and (n+2)*i+lo-n*i==t]
        assert sols(hi)==[(x,y)] and x!=y and not sols(hi+1)
        assert a==f'甲{x}元，乙{y}元。'
    elif k=='bus':
        x,y,s,n,total=p
        assert (total-n*s)%10==0 and (total-n*s)//10==x and y==n-x
        assert (total+3-n*s)%10!=0
        assert a==f'甲{x}辆，乙{y}辆。'
    elif k=='stats':
        cnt=Counter(p)
        m=sorted(p)[len(p)//2]
        d=cnt.most_common(1)[0][0]
        assert sorted(cnt.values())[-2:]==[1,2] and m!=d
        assert a==f'中位数{m}分钟，众数{d}分钟。'
    elif k=='draw':
        x,y,diff=p
        assert min(x,y)>=2 and x!=y
        hits=sum((l!=r)==diff for l,r in combinations('A'*x+'B'*y,2))
        assert Q(a)==Q(hits,math.comb(x+y,2))
    elif k=='bags':
        x,y,u,v,diff=p
        q=Q(x,x+y)*Q(u,u+v)+Q(y,x+y)*Q(v,u+v)
        assert Q(a)==(1-q if diff else q) and (Q(a)==Q(1,2))==diff
    elif k=='line':
        slope,x,y=p
        assert x==Q(y,slope)>0 and a==f'({x},0)，(0,{y})。'
    elif k=='arc':
        h,w,l,r,t=p
        assert h<l or h>r
        assert t==min((l,r),key=lambda x:abs(h-x))
        assert a==f'（1）x={h}。（2）最大高度{w*w-(h-t)**2}米，此时x={t}。'
    elif k=='profit':
        c,v,top,s=p
        assert v==Q(c+top,2) and c<v<top
        assert a==f'（1）P={s}(x−{c})({top}−x)。（2）售价{v}元，最大日利润{(v-c)*(top-v)*s}元。'
    else: raise ValueError(k)
def data():
    m=load(OUT/'manifest.json')
    for name,path in [('bank',OUT/'bank.jsonl'),('train',TRAIN),('validation',VALID),('new',OUT/'new.json'),('raw',D/'v013/raw.jsonl')]:
        assert m[name+'_sha']==sha(path)
    assert load(OUT/'new.json')==NEW and sha(VALID)==sha(D/'validation/hunan_v013.jsonl')
    tr=read(TRAIN); val=read(VALID); items=read(OUT/'bank.jsonl')
    reserve={r['id']:r for r in read(D/'v013/index.jsonl') if r['use']=='reserve'}
    assert len(items)==len(bank())==64 and len({b['source_id'] for b in items})==12
    assert len(tr)==368 and len(val)==40 and len({r['parent'] for r in tr})==96
    assert Counter(r['task'] for r in tr)==m['tasks']
    for item,base in zip(items,bank()):
        assert all(item[k]==v for k,v in base.items())
        source=reserve[item['source_id']]
        assert source['source']==item['source'] and source['line']==item['line']
        check_answer(item)
    added=read(OUT/'new_tasks.jsonl')
    assert added==tasks(items) and len(added)==256
    assert sorted(added+replay(),key=lambda r:r['id'])==tr
    assert {r['family_id'] for r in tr}.isdisjoint(r['family_id'] for r in val)
    assert len({r['id'] for r in tr+val})==408
    assert len({r['messages'][1]['content'] for r in tr+val})==408
    for version in ('v005','v012','v013','v014'):
        texts={normalize(r['messages'][1]['content']) for r in read(D/f'train/hunan_{version}.jsonl')}
        assert texts.isdisjoint(map(normalize,NEW))
    assert set(normalize(r['messages'][1]['content']) for r in tr+val).isdisjoint(map(normalize,sum(GROUPS.values(),[])))
    held={normalize(r['stem']) for r in read(D/'v013/raw.jsonl') if r['hold']}
    assert not held & {normalize(b['stem']) for b in items}
    print('PASS: hashes, 12 source references, 64 independent math checks, 368+40 rows, held sets')
def training():
    from export_v003 import convert
    t,r,e=[load(RUN/(s+'.json')) for s in ('train','reload','export')]
    m=load(OUT/'manifest.json')
    for d in (t,r,e):
        assert d['complete'] and d['dataset']=='hunan_v014'
        assert d['adapter_sha256']==sha(AD/'adapter_model.safetensors')
        assert all(d[k]==m[k] for k in ('train_sha','validation_sha'))
    assert r['max_loss_difference']<1e-4 and t['after']==t['validation_by_epoch'][-1]
    assert t['trainable_parameters']==7667712 and t['max_train_tokens']<=1024
    assert t['epochs']==1 and len(t['steps'])==46 and len(t['after']['per_question'])==40
    assert Counter(i for s in t['steps'] for i in s['ids'])==Counter(b['id'] for b in read(TRAIN))
    assert all(math.isfinite(s['loss']) and 0<s['grad_norm']<math.inf and s['first_lora_B_max_delta']>0 for s in t['steps'])
    for v in ('v012','v013'):
        hist=load(ROOT/f'experiments/hunan_{v}/train.json')
        for k in ['base','revision','weight_sha256','validation_sha','rank','alpha','target_modules','lr','seed','epochs','train','gradient_accumulation']:
            assert t[k]==hist[k],k
    w=MODELS['v014']
    assert e['gguf_sha256']==sha(w)
    convert(AD,w)
    print('PASS: 46 updates, 368 rows, reload, export',t['before']['mean'],t['after']['mean'],r['max_loss_difference'])
def records(group,v):
    folder={'new':'v014','fresh':'v013','transfer':'v010','probes':('v005' if v=='v009' else 'v012')}[group]
    if v in ('v013','v014') and group!='new':folder=v
    return load(ROOT/f'experiments/hunan_{folder}/{group}/{v}_normal.json')
def matched():
    for g,prompts in GROUPS.items():
        ds={v:records(g,v) for v in MODELS}
        ref=ds['v009']
        for v,d in ds.items():
            for k in ('server_sha256','base_sha256','options','system','thinking','lora_scale'):
                assert d[k]==ref[k],k
            rows=d['outputs']
            assert [o['prompt'] for o in rows]==prompts
            assert [o['input_sha256'] for o in rows]==[o['input_sha256'] for o in ref['outputs']]
            assert d['adapter_sha256']==sha(MODELS[v]) and not d['thinking']
            print(g,v,round(sum(o['seconds'] for o in rows),2),Counter(o['stop_type'] for o in rows))
            if g=='probes':print('Mechanical only',Counter(judge(r,o)[0] for r,o in zip(probes(),rows)))
        yield g,ds
if __name__=='__main__':
    data()
    if '--data-only' not in sys.argv:
        training()
        list(matched())
        print('PASS: 192 matched answers')
