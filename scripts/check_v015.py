"""Verify controls and artifacts independently of the transformation function."""
from experiment_v015 import ROOT,D,TRAIN,VALID,ORIG,VAL0,OUT,AD,W,RUN,BASELINE,MODELS,GROUPS,load
from import_v013 import read,sha
from check_v014 import records as historic
from extra_v015 import prompts
from collections import Counter
from itertools import chain
from generate_v010 import probes
from score_v005_probe import judge
import sys,re,math,random
def control():
    m=load(OUT/'manifest.json')
    ref=load(BASELINE/'train.json')
    assert m['original_sha']==sha(ORIG)==ref['train_sha']
    assert sha(VALID)==m['validation_sha']==sha(VAL0)==ref['validation_sha']
    assert sha(TRAIN)==m['train_sha'] and sha(ROOT/'scripts/verify_v005_qlora.py')==m['trainer_sha']
    assert sha(OUT/'evaluation.json')==m['evaluation_sha'] and load(OUT/'evaluation.json')==GROUPS
    assert sha(OUT/'extra.json')=='c87274800cf0dc55b23c165062a84d37bc484814ca04c60b436b04e08c6d1732'
    original=read(ORIG); changed=read(TRAIN)
    assert len(original)==len(changed)==368 and len(read(VALID))==40
    changed_ids=[]; counts=Counter()
    for old,new in zip(original,changed):
        before=old['messages'][-1]['content']
        after=new['messages'][-1]['content']
        assert old['messages'][:-1]==new['messages'][:-1]
        assert old['messages'][-1]['role']==new['messages'][-1]['role']=='assistant'
        if before==after:
            assert old==new
            assert '【答案】' not in before or '【解析】' not in before or '依次用【题目】【答案】【解析】输出' in old['messages'][1]['content']
            continue
        assert old['task'] in ('compose','reverse','solve')
        assert '依次用' not in old['messages'][1]['content']
        assert after.count('【答案】')==before.count('【答案】')==1
        assert after.count('【解析】')==before.count('【解析】')==1
        # Invert the change by moving the last block back in front of the analysis.
        left,answer=after.rsplit('\n【答案】',1)
        assert '【验算】' not in answer and '【解析】' not in answer
        prefix,work=left.split('【解析】',1)
        restored=prefix+'【答案】'+answer+'\n【解析】'+work
        new['messages'][-1]['content']=restored
        assert old==new,old['id']
        changed_ids.append(old['id'])
        counts[old['task']]+=1
    assert changed_ids==[c['id'] for c in read(OUT/'changed.jsonl')]
    assert counts==dict(compose=80,solve=48,reverse=32)==m['changes']
    order=[r['id'] for r in original]
    random.Random(ref['seed']).shuffle(order)
    assert order==list(chain.from_iterable(r['ids'] for r in ref['steps']))
    alltests=sum(GROUPS.values(),[])+prompts()
    assert len(set(alltests))==56 and not set(alltests)&{r['messages'][1]['content'] for r in original+read(VALID)}
    print('PASS: 160 invertible block moves; 208 identical records; all 368 inputs fixed; validation SHA and historical order verified')
def tokens():
    from check_v005 import TOK_PATH,Tokenizer
    tok=Tokenizer.from_file(str(TOK_PATH))
    deltas={}; changes=Counter()
    for a,b in zip(read(ORIG),read(TRAIN)):
        x,y=[tok.encode(row['messages'][-1]['content'],add_special_tokens=False).ids for row in (a,b)]
        deltas[a['id']]=len(y)-len(x)
        if len(x)!=len(y):
            removed=tuple(sorted(tok.decode([k]) for k in (Counter(x)-Counter(y)).elements()))
            added=tuple(sorted(tok.decode([k]) for k in (Counter(y)-Counter(x)).elements()))
            changes[(removed,added)]+=1
    print('Length changes',Counter(deltas.values()),changes.most_common(4))
    return deltas
def train():
    from export_v003 import convert
    t,r,e=[load(RUN/(s+'.json')) for s in ('train','reload','export')]
    old=load(BASELINE/'train.json')
    for record in [t,r,e]:
        assert record['complete'] and record['dataset']=='hunan_v015'
        assert record['train_sha']==sha(TRAIN) and record['validation_sha']==sha(VALID)
        assert record['adapter_sha256']==sha(AD/'adapter_model.safetensors')
    for key in ('base','revision','weight_sha256','gpu','seed','validation','train','schedule','epochs','steps_per_epoch',
                'lr','batch_size','gradient_accumulation','rank','alpha','target_modules','dropout','training_thinking',
                'chunk_size','embedding_device','quantization','nf4_layers','trainable_parameters','before'):
        assert old[key]==t[key],key
    assert len(old['steps'])==len(t['steps'])==46
    assert [s['ids'] for s in t['steps']]==[s['ids'] for s in old['steps']]
    assert all(s['first_lora_B_max_delta']>0 and 0<s['grad_norm']<math.inf and math.isfinite(s['loss']) for s in t['steps'])
    assert t['after']==t['validation_by_epoch'][-1] and len(t['after']['per_question'])==40
    assert r['max_loss_difference']<1e-4 and t['max_train_tokens']<=1024
    assert e['gguf_sha256']==sha(W)
    convert(AD,W)
    totals=lambda run:list(chain.from_iterable(x['tokens'] for x in run['steps']))
    sizes=totals(t); base=totals(old)
    deltas=tokens()
    for before,after in zip(old['steps'],t['steps']):
        assert [y-x for x,y in zip(before['tokens'],after['tokens'])]==[deltas[k] for k in before['ids']]
    print('PASS: pre-train, hyperparameters, batch order, reload, export',r['max_loss_difference'])
    print('Tokens before/after, rows with changed length',sum(base),sum(sizes),sum(a!=b for a,b in zip(base,sizes)))
    print('Validation loss v014/v015',old['after']['mean'],t['after']['mean'])
def records(g,v):
    if v=='v015' or g=='extra':return load(RUN/g/(v+'_normal.json'))
    return historic(g,v)
def matched(group,ps,versions):
    ds={v:records(group,v) for v in versions}
    ref=ds['v014']
    for v,d in ds.items():
        for key in ('server_sha256','base_sha256','system','options','thinking','lora_scale'):
            assert d[key]==ref[key],(group,v,key)
        rows=d['outputs']
        assert not d['thinking'] and d['adapter_sha256']==sha(MODELS[v])
        assert [o['prompt'] for o in rows]==ps
        assert [o['input_sha256'] for o in rows]==[o['input_sha256'] for o in ref['outputs']]
        if v=='v015' or group=='extra':
            print(group,v,round(sum(o['seconds'] for o in rows),2),Counter(o['stop_type'] for o in rows))
            if group=='probes':print('Mechanical',Counter(judge(r,o)[0] for r,o in zip(probes(),rows)))
    return ds
if __name__=='__main__':
    control()
    if '--data-only' in sys.argv:tokens()
    if '--data-only' not in sys.argv:
        train()
        for g,ps in GROUPS.items():matched(g,ps,MODELS)
        print('PASS: matched 5 x 48 responses')
        if '--main-only' not in sys.argv:
            matched('extra',prompts(),['v014','v015'])
            print('PASS: matched 2 x 8 additional responses')
