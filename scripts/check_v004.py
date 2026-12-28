"""Read-only verification of the v0.04 dataset, training run and matched ordinary probes."""
import argparse, json, math
from collections import Counter
from data_v004 import ROOT, DATA, OUT, SYS, read, sha, HASH
from construct_v004 import generate

RUN=ROOT/'experiments/hunan_v004'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.04'
def obj(p):return json.loads(p.read_text('utf8'))

def dataset():
    m=obj(OUT/'manifest.json')
    train=DATA/'train/hunan_v004.jsonl'
    valid=DATA/'validation/hunan_v004.jsonl'
    assert sha(valid)==m['validation_sha']==sha(DATA/'validation/hunan_v002.jsonl')
    assert sha(train)==m['train_sha'] and sha(OUT/'tasks.jsonl')==m['task_sha'] and sha(OUT/'bank.jsonl')==m['bank_sha']
    index=read(OUT/'source_index.jsonl')
    assert len({q['id'] for q in index})==len(index)==200
    assert Counter(r['v004_split'] for r in index)==dict(train=167,review=5,validation=4,test=24)
    assert all((r['year']==2026)==(r['v004_split']=='test') for r in index)
    for y in HASH:
        group=read(OUT/f'raw/cs{y}.jsonl')
        assert len(group)==(26 if y==2019 else 25) and sha(ROOT/group[0]['source'])==HASH[y]
    bank={r['id']:r for r in read(OUT/'bank.jsonl')}
    assert len(bank)==207 and len({q['stem'] for q in bank.values()})==207
    for r in index:
        if r['v004_split'] in ('train','validation'):
            assert bank[r['id']]['split']==r['v004_split']
        else:
            assert r['id'] not in bank
    assert {r['id'] for r in read(valid)}=={k for k,b in bank.items() if b['split']=='validation'}
    for b,_ in generate():assert bank[b['id']]==b
    pool=read(OUT/'tasks.jsonl')
    by_id={r['id']:r for r in pool}
    assert len(by_id)==len(pool)==len({r['messages'][1]['content'] for r in pool})==1413
    for r in pool:
        b=bank[r['parent']]
        assert r['family_id']==b['family_id'] and r['split']==b['split']=='train'
        assert [v['role'] for v in r['messages']]==['system','user','assistant']
        assert r['messages'][0]['content']==SYS and all(v['content'].strip() for v in r['messages'])
        if r['task']=='stem':assert r['messages'][2]['content']==b['stem']
    rows=read(train)
    assert len({q['id'] for q in rows})==len(rows)==303 and all(by_id[q['id']]==q for q in rows)
    assert Counter(q['task'] for q in rows)==m['selected']
    counts=Counter(q['parent'] for q in rows)
    assert set(counts)=={k for k,b in bank.items() if b['split']=='train'} and max(counts.values())==2
    for x in range(0,303,101):assert len({q['parent'] for q in rows[x:x+101]})==101
    print('PASS: sources, partitions, 36 generated examples, 1413 candidate tasks, 303 selected')
    return rows,m

def training(rows,m):
    from export_v003 import convert
    t=obj(RUN/'train.json')
    r=obj(RUN/'reload.json')
    old=obj(ROOT/'experiments/hunan_v003/train.json')
    assert t['complete'] and r['complete'] and t['schedule']=='three_disjoint_blocks'
    assert t['adapter_sha256']==r['adapter_sha256']==sha(AD/'adapter_model.safetensors')
    for k in ['train_sha','validation_sha']:assert m[k]==t[k]==r[k]
    for k in ['base','weight_sha256','revision','lr','seed','rank','alpha','target_modules','validation_sha','before']:
        assert t[k]==old[k]
    assert len(t['steps'])==39 and len(t['validation_by_epoch'])==3
    for n in range(3):
        block=[s for s in t['steps'] if s['epoch']==n+1]
        assert [len(s['ids']) for s in block]==[8]*12+[5]
        assert Counter(k for s in block for k in s['ids'])==Counter(q['id'] for q in rows[n*101:n*101+101])
    assert all(math.isfinite(s['loss']) and 0<s['grad_norm']<math.inf and s['first_lora_B_max_delta']>0 for s in t['steps'])
    assert t['after']==t['validation_by_epoch'][-1] and r['max_loss_difference']<1e-4
    gg=AD/'TiGo-v0.04-f32.gguf'
    assert gg.exists()
    convert(AD,gg)
    print('PASS: matched baseline, 39 updates, independent reload',r['max_loss_difference'])
    for item in [old,t]:
        print('Tokens, loss, seconds, peak MiB:',sum(sum(s['tokens']) for s in item['steps']),item['after']['mean'],item['train_seconds'],item['training_card_peak_mib'])

def matched(folder, prompts, thinking=False):
    ref=obj(ROOT/'experiments/parabola_8b/control_7680.json')
    groups=[]
    for i in (3,4):
        mode='thinking' if thinking else 'normal'
        d=obj(RUN/'probes'/folder/f'v00{i}_{mode}.json')
        assert d['system']==SYS and d['options']==ref['options'] and d['thinking']==thinking
        assert d['adapter_sha256']==sha(ROOT/f'models/adapters/TiGo-Math-ZK-8B-v0.0{i}/TiGo-v0.0{i}-f32.gguf')
        assert [q['prompt'] for q in d['outputs']]==prompts
        assert all('<think>' not in q['response'] for q in d['outputs'])
        groups.append((d['base_sha256'],d['server_sha256'],[q['input_sha256'] for q in d['outputs']]))
    assert groups[0]==groups[1]
    print('PASS: matched inputs, model base, decoding settings and server',folder,len(prompts))

def probes():
    from compare_v004 import EXTRA, SUPPLEMENT
    import sympy as sp
    ref=obj(ROOT/'experiments/parabola_8b/control_7680.json')
    prompts=[q['prompt'] for q in ref['outputs']]+list(EXTRA)
    matched('',prompts)
    matched('supplement',list(SUPPLEMENT))
    matched('fixed_solve',list(SUPPLEMENT[-1:]),True)
    # Verify the independent mathematical references, not the model's wording.
    x=sp.Symbol('x',real=True)
    f=sp.interpolate([(-1,0),(3,0),(0,3)],x)
    area=sp.Matrix([[3,0,1],[0,3,1],[x,f,1]]).det()/2
    assert sp.expand(-area-sp.Rational(3,2)*x*(3-x))==0
    assert sp.expand(-area-sp.Rational(27,8)+sp.Rational(3,2)*(x-sp.Rational(3,2))**2)==0
    assert f.subs(x,sp.Rational(3,2))==sp.Rational(15,4)
    assert sp.limit(-2*f,x,sp.oo)==sp.oo
    g=sp.interpolate([(-1,0),(5,0),(0,5)],x)
    assert sp.expand(3*g-27+3*(x-2)**2)==0
    assert (2*x).subs(x,3)==6 and (10-x*x).subs(x,3)==1
    assert sp.expand(x*(48-2*x)-288+2*(x-12)**2)==0
    print('PASS: independent area and optimization references')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['data','train','all'],default='all')
    mode=ap.parse_args().stage
    rows,m=dataset()
    if mode!='data':training(rows,m)
    if mode=='all':probes()
