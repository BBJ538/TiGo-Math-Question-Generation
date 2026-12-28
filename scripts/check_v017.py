"""Offline provenance, independent checks, weights and paired comparisons."""
import sys,math,statistics,itertools
from fractions import Fraction as F
from collections import Counter
from experiment_v017 import ROOT,D,TRAIN,VALID,PRIOR,VAL0,OUT,RUN,AD,W,TESTS,MODELS,load,read,sha,build_pairs,materialize
from check_v016 import records as historical
from overlap_v013 import normalize

def check_numbers(g,row):
    if g=='count':
        a,b,x,y,n,t,w=row
        solve=lambda cost:[(j,n-j) for j in range(1,n) if a*j+b*(n-j)==cost]
        assert solve(t)==[(x,y)] and x!=y and not solve(w)
        return f'{t}元',f'{w}元'
    if g=='price':
        a,b,c,d,x,y,s,t,w=row
        possible=[(i,j) for i in range(1,s//a+1) for j in range(1,s//b+1) if a*i+b*j==s]
        solve=lambda k:[(i,j) for i,j in possible if c*i+d*j==k]
        assert solve(t)==[(x,y)] and x!=y and not solve(w)
        return f'{t}元',f'{w}元'
    if g=='balls':
        a,b,p,q,r,s=row
        pool=[0]*a+[1]*b
        def different(ps):
            values=[x!=y for x,y in ps]
            return F(sum(values),len(values))
        assert F(p,q)==different(itertools.combinations(pool,2))
        assert F(r,s)==different(itertools.product(pool,repeat=2))
        return str(F(p,q)),str(F(r,s))
    if g=='axis':
        h,k,L,R,m,M,w=row
        assert L<R<h<w and R-L>=2
        f=lambda x:-x*x+2*h*x+(k-h*h)
        assert f(L)==m<f(R)==M and f(h)==k
        return f'[{L},{R}]',f'[{L},{w}]'
    if g=='mean':
        a,b,c,d,w=row
        seq=lambda x:[a,b,b,c,x]
        valid=lambda s:statistics.mean(s)==statistics.median(s)==b and statistics.multimode(s)==[b]
        assert valid(seq(d)) and not valid(seq(w)) and d>max(seq(d)[:-1])
        return str(d),str(w)
    assert g=='sim'
    a,b,c,x,w=row
    assert x*b==a*(c-x) and w*b!=a*(c-w) and x+w==c
    return str(x),str(w)

def data():
    manifest=load(OUT/'manifest.json')
    for p,h in manifest['files'].items():assert sha(ROOT/p)==h,p
    assert manifest['prior_sha']==sha(PRIOR) and manifest['train_sha']==sha(TRAIN)
    assert manifest['validation_sha']==sha(VAL0)==sha(VALID)
    assert load(OUT/'evaluation.json')==TESTS
    audit,pairs,usage=build_pairs()
    rows=materialize(pairs)
    assert usage==manifest['usage'] and read(OUT/'audit.jsonl')==audit and read(OUT/'pairs.jsonl')==pairs
    assert read(TRAIN)==read(PRIOR)+rows
    assert len(read(TRAIN))==manifest['train']==512 and len(read(VALID))==40
    for j,(p,rec) in enumerate(zip(pairs,[r for r in audit if r['used']],strict=True)):
        assert (rec['group'],rec['index'])==(p['group'],p['index'])
        ok,bad=check_numbers(p['group'],rec['verified'])
        assert (ok,bad)==(p['good'],p['bad'])
        a,b,c=rows[j*3:j*3+3]
        assert a['messages'][-1]['content']==p['stem'] and p['stem'] in b['messages'][-1]['content']
        assert p['answer'] in b['messages'][-1]['content']
        option=p['correct']; other='甲' if option=='乙' else '乙'
        question=c['messages'][1]['content']
        assert f'{option}：{ok}。' in question and f'{other}：{bad}。' in question
        assert f'选{option}。' in c['messages'][-1]['content']
    assert Counter((p['group'],p['correct']) for p in pairs)==Counter({(g,k):4 for g in {r['group'] for r in pairs} for k in '甲乙'})
    held={normalize(s) for s in sum(TESTS.values(),[])}
    assert len(held)==76 and held.isdisjoint(normalize(r['messages'][1]['content']) for r in read(TRAIN)+read(VALID))
    for v in ('v005','v012','v013','v014'):
        known={normalize(r['messages'][1]['content']) for r in read(D/f'train/hunan_{v}.jsonl')}
        assert known.isdisjoint(normalize(p) for p in TESTS['logic17'])
    print('PASS: files, 12 cached calls, independent math on 48 pairs, 144 tasks, 76 held-out prompts',usage)

def train():
    from export_v003 import convert
    t,r,e=[load(RUN/(s+'.json')) for s in ('train','reload','export')]
    for rec in (t,r,e):
        assert rec['complete'] and rec['dataset']=='hunan_v017'
        assert rec['adapter_sha256']==sha(AD/'adapter_model.safetensors')
        assert rec['train_sha']==sha(TRAIN) and rec['validation_sha']==sha(VALID)
    prev=load(ROOT/'experiments/hunan_v015/train.json')
    for k in ('base','revision','weight_sha256','seed','validation','epochs','lr','batch_size','gradient_accumulation','rank','alpha','target_modules','dropout','training_thinking','chunk_size','embedding_device','quantization','nf4_layers','trainable_parameters','before'):
        assert t[k]==prev[k],k
    assert len(t['steps'])==64 and t['epochs']==1
    assert Counter(r['id'] for r in read(TRAIN))==Counter(i for s in t['steps'] for i in s['ids'])
    assert all(len(s['ids'])==8 and math.isfinite(s['loss']) and 0<s['grad_norm']<math.inf and s['first_lora_B_max_delta']>0 for s in t['steps'])
    assert len(t['after']['per_question'])==40 and r['max_loss_difference']<1e-4
    assert e['gguf_sha256']==sha(W) and W.exists()
    convert(AD,W)
    print('PASS: training, reload, GGUF',t['train_seconds'],sum(sum(s['tokens']) for s in t['steps']),t['resource_use'],t['before']['mean'],t['after']['mean'],r['max_loss_difference'])

def versions(g):
    return dict(extra=['v014','v015','v016','v017'],stem16=['v009','v015','v016','v017'],logic17=['v009','v015','v016','v017']).get(g,list(MODELS))
def paired(g):
    ds={v:load(RUN/g/(v+'_normal.json')) if v=='v017' or g=='logic17' else historical(g,v) for v in versions(g)}
    ref=ds['v015']
    for v,d in ds.items():
        for k in ('server_sha256','base_sha256','system','options','thinking','lora_scale'):
            assert d[k]==ref[k],(g,v,k)
        assert not d['thinking'] and d['adapter_sha256']==sha(MODELS[v])
        assert [o['prompt'] for o in d['outputs']]==TESTS[g]
        assert [o['input_sha256'] for o in d['outputs']]==[o['input_sha256'] for o in ref['outputs']]
        if v=='v017' or g=='logic17':print(g,v,Counter(o['stop_type'] for o in d['outputs']))
        if v=='v017' and g=='probes':
            from score_v005_probe import judge
            from generate_v010 import probes
            auto=[judge(r,o)[0] for r,o in zip(probes(),d['outputs'],strict=True)]
            print('Diagnostic only, fixed 24:',Counter(auto),'pass IDs',[i for i,x in enumerate(auto,1) if x=='pass'])
    return ds
if __name__=='__main__':
    data()
    if '--data-only' not in sys.argv:
        train()
        if '--weights-only' not in sys.argv:
            assert sum(len(d['outputs']) for g in TESTS for d in paired(g).values())==448
            print('PASS: 448 records')
