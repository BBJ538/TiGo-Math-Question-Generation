"""Offline, paired verification for TiGo v0.18."""
import sys,math,statistics,re
from collections import Counter
from fractions import Fraction as F
from experiment_v018 import ROOT,D,TRAIN,VALID,PRIOR,VAL0,OUT,RUN,REF,AD,W,TESTS,MODELS,load,read,sha,make,normalize
from check_v017 import paired as historic,versions as historic_versions,check_numbers

def data():
    meta=load(OUT/'manifest.json')
    for name,digest in meta['files'].items():assert sha(ROOT/name)==digest,name
    assert sha(TRAIN)==meta['train_sha'] and sha(VALID)==meta['validation_sha']==sha(VAL0)
    assert sha(PRIOR)==meta['prior_sha']==load(REF/'train.json')['train_sha']
    prior=read(PRIOR)
    train,changes,usage=make(prior)
    assert usage==meta['usage'] and read(OUT/'changes.jsonl')==changes and train==read(TRAIN)
    assert len(train)==len({r['id'] for r in train})==512 and len(read(VALID))==40
    assert len({r['parent'] for r in train})==144
    assert sum(a==b for a,b in zip(train,prior))==464
    assert len(changes)==48 and len({c['position'] for c in changes})==48
    assert set(Counter((c['mode'],c['group']) for c in changes).values())=={4}
    for c,p in zip(changes,read(D/'v017/pairs.jsonl'),strict=True):
        i=c['position']-1
        assert train[i]['parent']==prior[i]['parent']==p['id'] and prior[i]['task']=='contrast'
        assert train[i]['id']==c['new'] and prior[i]['id']==c['old']
        g,row=c['group'],c['values']
        q,ans=c['query'],c['answer']
        assert check_numbers(g,row)==(p['good'],p['bad'])
        assert ans.count('【验算】')==1 and ans.index('【验算】')<ans.index('【答案】')
        if c['mode']=='reverse':
            assert ans.startswith('【反推】') and ans.split('【题目】')[1].split('【解析】')[0].strip()==p['stem']
            assert ans.endswith(p['answer'])
            continue
        assert ans.startswith('【判断】错误') and '【修正】' in ans
        if g in ('count','price'):
            delta=1 if '减少1元' in q else -1
            assert ('增加1元' in q)==(delta==-1)
            bad=row[-2]+delta
            assert str(bad)+'元' in q
            if g=='count':
                a,b,x,y,n,t,_=row
                assert all(a*i+b*(n-i)!=bad for i in range(1,n))
            else:
                a,b,C,d,x,y,s,t,_=row
                assert not any(a*i+b*j==s and C*i+d*j==bad for i in range(1,s+1) for j in range(1,s+1))
        elif g=='mean':
            a,b,C,d,_=row
            w=int(re.search(r'、(\d+)(?:中|，)',q)[1])
            assert w!=d and statistics.mean([a,b,b,C,w])!=b and d>C
        elif g=='balls':
            a,b,P,Q,r,s=row
            assert f'{r}/{s}' in q and F(P,Q)+F(a*(a-1)+b*(b-1),(a+b)*(a+b-1))==1
        elif g=='axis':
            h,k,L,R,m,M,w=row
            assert f'[{L},{w}]' in q and L<R<h<w and k-(L-h)**2==m and k-(R-h)**2==M
        elif g=='sim':
            a,b,C,x,w=row
            assert f'DE={w}' in q and a*C==x*(a+b)!=w*(a+b)
    assert load(OUT/'evaluation.json')==TESTS
    held={normalize(q) for q in sum(TESTS.values(),[])}
    assert len(held)==84 and held.isdisjoint(normalize(r['messages'][1]['content']) for r in train+read(VALID))
    print('PASS: 144 parent IDs, 464 kept, 48 replaced and verified, 84 test prompts',usage)
def weights():
    from export_v003 import convert
    t,r,e=[load(RUN/(s+'.json')) for s in ('train','reload','export')]
    for rec in (t,r,e):
        assert rec['complete'] and rec['dataset']=='hunan_v018'
        assert rec['adapter_sha256']==sha(AD/'adapter_model.safetensors')
        assert rec['train_sha']==sha(TRAIN) and rec['validation_sha']==sha(VALID)
    prev=load(REF/'train.json')
    for k in ('base','revision','weight_sha256','seed','train','validation','epochs','lr','batch_size','gradient_accumulation','rank','alpha','target_modules','dropout','training_thinking','chunk_size','embedding_device','quantization','nf4_layers','trainable_parameters','before'):
        assert t[k]==prev[k],k
    renaming={c['old']:c['new'] for c in read(OUT/'changes.jsonl')}
    assert len(t['steps'])==64 and t['epochs']==1
    assert Counter(r['id'] for r in read(TRAIN))==Counter(i for step in t['steps'] for i in step['ids'])
    for a,b in zip(prev['steps'],t['steps'],strict=True):
        assert [renaming.get(x,x) for x in a['ids']]==b['ids']
        assert all(x==y for k,x,y in zip(a['ids'],a['tokens'],b['tokens']) if k not in renaming)
        assert math.isfinite(b['loss']) and 0<b['grad_norm']<math.inf and b['first_lora_B_max_delta']>0
    assert len(t['after']['per_question'])==40 and r['max_loss_difference']<1e-4
    assert W.exists() and e['gguf_sha256']==sha(W)
    convert(AD,W)
    print('PASS: 64 matched batches, weights and export',t['train_seconds'],sum(sum(s['tokens']) for s in t['steps']),t['resource_use'],t['before']['mean'],t['after']['mean'],r['max_loss_difference'])
    print('lower validation loss',sum(v<prev['after']['per_question'][k] for k,v in t['after']['per_question'].items()))
def versions(g):
    return ['v009','v015','v017','v018'] if g=='cycle18' else historic_versions(g)+['v018']
def paired(g):
    ds={} if g=='cycle18' else historic(g)
    for v in versions(g):
        if v not in ds:ds[v]=load(RUN/g/(v+'_normal.json'))
    ref=ds['v017']
    for v,d in ds.items():
        for k in ('server_sha256','base_sha256','system','options','thinking','lora_scale'):
            assert d[k]==ref[k],(g,v,k)
        assert not d['thinking'] and d['adapter_sha256']==sha(MODELS[v])
        assert [o['prompt'] for o in d['outputs']]==TESTS[g]
        assert [o['input_sha256'] for o in d['outputs']]==[o['input_sha256'] for o in ref['outputs']]
        if v=='v018' or g=='cycle18':print(g,v,Counter(o['stop_type'] for o in d['outputs']))
        if v=='v018' and g=='probes':
            from score_v005_probe import judge
            from generate_v010 import probes
            auto=[judge(r,o)[0] for r,o in zip(probes(),d['outputs'],strict=True)]
            print('v018 fixed automatic',Counter(auto),[i for i,x in enumerate(auto,1) if x=='pass'])
    return ds
if __name__=='__main__':
    data()
    if '--data-only' not in sys.argv:
        weights()
        if '--weights-only' not in sys.argv:
            assert sum(len(d['outputs']) for g in TESTS for d in paired(g).values())==556
            print('PASS: 556 records')
