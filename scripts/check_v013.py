"""Read-only validation of the training split, math spot checks, weights and paired evaluations."""
import json, math, sys
from collections import Counter
from fractions import Fraction as Q
from itertools import permutations,combinations
from experiment_v013 import OUT,ROOT,RUN,AD,FRESH
from import_v013 import read,sha
from generate_v010 import NEW,DEST,ADAPTERS,MODEL,probes,TRANSFER
from score_v005_probe import judge
W=AD/'TiGo-v0.13-f32.gguf'
D=ROOT/'data'
def load(p):return json.loads(p.read_text('utf8'))
def spot(bank):
    answers={r['id']:r['answer'] for r in bank}
    checked=set()
    def expect(k,*tokens):
        assert all(str(x).replace('-','−') in answers[k] for x in tokens),(k,tokens,answers[k])
        checked.add(k)
    expect('CS2015-23',str(math.ceil(Q(10)*Q(11,10)**3/Q(6,10))-21)+'人')
    pairs=[f'({i},{20-i})' for i in range(19) if 8*i+5*(20-i)>=148]
    expect('CS2016-23',*pairs)
    def optimum(k,values,func,method=max):
        y,x=method((func(t),t) for t in values)
        expect(k,y)
        assert str(x) in answers[k]+next(r['solution'] for r in bank if r['id']==k)
    optimum('CS2017-24',range(80,126),lambda x:(240-160)*x+(220-150)*(250-x))
    optimum('WH2019-22',range(50,91),lambda x:(x-40)*(100-2*(x-50)))
    optimum('WH2020-22',range(101),lambda x:x*x+30*x+70*(100-x),min)
    optimum('WH2021-22',range(60,101),lambda x:(x-30)*(500-10*(x-60)))
    optimum('XY2021-23',range(80,121),lambda x:Q(3,2)*x+min(200,300-x)*2+max(0,100-x))
    optimum('HG2021-23',range(40,101),lambda x:(x-40)*(5-max(0,x-50)*Q(1,10)))
    expect('WH2019-07',Q(sum(16>=4*a*c for a,c in permutations(range(1,5),2)),12))
    xy=list(combinations([2,3,4,6],2))
    expect('XY2019-13',Q(sum(y==2*x for x,y in xy),6),Q(sum(y>2*x for x,y in xy),6))
    expect('WH2022-22',str(min(70+2*t-10*t+Q(t*t,4) for t in range(21)))+'厘米')
    expect('WH2023-22',*(t*t/2-12*t if t%2 else t*t//2-12*t for t in [25,26]))
    # Compute signed double area from the coordinates rather than using PD and similar triangles.
    for k,b,c,f in [('WH2023-24',4,-8,lambda x:x*x-2*x-8),
                    ('XY2019-25',6,3,lambda x:3+x/4-x*x/8),
                    ('XY2022-25',2,-4,lambda x:2-(x-2)**2)]:
        area=lambda x:(b*f(x)+c*x-b*c)/2
        C=area(Q(0)); A=(area(Q(2))-2*area(Q(1))+C)/2; B=area(Q(1))-C-A
        x=-B/(2*A)
        assert 0<x<b and abs(area(x))>max(abs(area(Q(0))),abs(area(Q(b))))
        expect(k,abs(area(x)),f'P({x},{f(x)})')
    # Hyperbola / line, two roots from sum and product.
    disc=9**2-4*2*(4+2*3)
    roots=[Q(9+d*math.isqrt(disc),4) for d in (-1,1)]
    assert all(Q(1,2)<=t<=4 and t*abs(9-2*t-4/t)/2==3 for t in roots)
    expect('HG2023-21',*(f'({x},{9-2*x})' for x in roots))
    print('PASS: numerical spot checks on',len(checked),'adapted questions')
def data():
    m=load(OUT/'manifest.json')
    for key,path in [('train',D/'train/hunan_v013.jsonl'),('validation',D/'validation/hunan_v013.jsonl'),
                     ('previous',D/'train/hunan_v012.jsonl'),('bank',OUT/'bank.jsonl'),('raw',OUT/'raw.jsonl'),('fresh',OUT/'fresh.json')]:
        assert sha(path)==m[key+'_sha']
    assert sha(D/'validation/hunan_v012.jsonl')==m['validation_sha']
    assert load(OUT/'fresh.json')==FRESH
    src=read(OUT/'raw.jsonl')
    idx=read(OUT/'index.jsonl')
    bank=read(OUT/'bank.jsonl')
    tr=read(D/'train/hunan_v013.jsonl')
    va=read(D/'validation/hunan_v013.jsonl')
    prev=read(D/'train/hunan_v012.jsonl')
    added=read(OUT/'new_tasks.jsonl')
    assert len(src)==len(idx)==438 and len({r['sha'] for r in src})==18
    assert [r['id'] for r in src]==[r['id'] for r in idx]
    assert Counter(i['use'] for i in idx)=={'hold':43,'train':88,'reserve':307}
    assert all((r['paper'] in ['CS2018','HG2024'])==(i['use']=='hold') for r,i in zip(src,idx))
    assert {r['id'] for r in bank}=={i['id'] for i in idx if i['use']=='train'}=={t['parent'] for t in added}
    assert len(bank)==88 and len({r['paper'] for r in bank})==16
    assert Counter(r['task'] for r in added)==dict(compose=88,stem=24,solve=48,reverse=24)
    assert len(added)==sum(t in prev for t in tr)==184 and all(t in tr for t in added)
    assert len(tr)==368 and len(va)==40 and len({r['id'] for r in tr+va})==408
    assert len({r['parent'] for r in tr})==139 and not {r['parent'] for r in tr}&{r['parent'] for r in va}
    texts=[r['messages'][1]['content'] for r in tr+va]
    assert len(set(texts))==408 and not set(texts)&set(TRANSFER+FRESH+[q['prompt'] for q in probes()])
    spot(bank)
    print('PASS: source split, hashes, new and replay tasks, distinct requests')
def train():
    from export_v003 import convert
    t,r,e=[load(RUN/(a+'.json')) for a in ('train','reload','export')]
    m=load(OUT/'manifest.json')
    for rec in (t,r,e):
        assert rec['complete'] and rec['dataset']=='hunan_v013'
        assert rec['adapter_sha256']==sha(AD/'adapter_model.safetensors')
        for key in ['train_sha','validation_sha']:assert m[key]==rec[key]
    assert r['max_loss_difference']<1e-4 and t['after']==t['validation_by_epoch'][-1]
    assert t['trainable_parameters']==7667712 and t['max_train_tokens']<=1024
    assert t['epochs']==1 and len(t['steps'])==46 and len(t['after']['per_question'])==40
    assert Counter(i for s in t['steps'] for i in s['ids'])==Counter(b['id'] for b in read(D/'train/hunan_v013.jsonl'))
    assert all(math.isfinite(s['loss']) and 0<s['grad_norm']<math.inf and s['first_lora_B_max_delta']>0 for s in t['steps'])
    assert e['gguf_sha256']==sha(W)
    convert(AD,W)
    print('PASS: 46 steps, saved, reloaded, exported',t['before']['mean'],t['after']['mean'],r['max_loss_difference'])
def matched():
    for name,folders,prompts in [
        ('fresh',[RUN/'fresh']*3,FRESH),
        ('transfer',[DEST/'transfer',DEST/'transfer',RUN/'transfer'],TRANSFER),
        ('probes',[ROOT/'experiments/hunan_v005/probes',NEW/'probes',RUN/'probes'],[p['prompt'] for p in probes()])]:
        records=[load(f/(v+'_normal.json')) for f,v in zip(folders,['v009','v012','v013'])]
        for rec,model in zip(records,[ADAPTERS['v009'],MODEL,W]):
            for field in ('server_sha256','base_sha256','options','system','thinking','lora_scale'):
                assert records[0][field]==rec[field],field
            rows=rec['outputs']
            assert [x['input_sha256'] for x in rows]==[x['input_sha256'] for x in records[0]['outputs']]
            assert [x['prompt'] for x in rows]==prompts and rec['adapter_sha256']==sha(model)
            assert not rec['thinking']
            print(name,model.name,len(rows),round(sum(o['seconds'] for o in rows),2),Counter(o['stop_type'] for o in rows))
            if name=='probes':print('Mechanical only',Counter(judge(r,o)[0] for r,o in zip(probes(),rows)))
        yield name,records
if __name__=='__main__':
    data()
    if '--data-only' not in sys.argv:
        train()
        list(matched())
        print('PASS: 40 matched prompts across all three adapters')
