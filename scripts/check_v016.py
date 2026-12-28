"""Verify the v0.16 experiment and paired model outputs from disk only."""
import sys,math,re,statistics
from collections import Counter
from experiment_v016 import ROOT,D,TRAIN,VALID,GROUPS,MODELS,OUT,RUN,REF,AD,W,TESTS,NEW,WEIGHT,stems,load,read,sha
from check_v015 import records as old_records
from check_v014 import check_answer
from generate_v010 import probes
from score_v005_probe import judge
from overlap_v013 import normalize

def data():
    m=load(OUT/'manifest.json')
    assert m['trainer_sha']==sha(ROOT/'scripts/verify_v005_qlora.py')
    assert m['loss_sha']==sha(ROOT/'scripts/loss_v016.py')
    assert m['evaluation_sha']==sha(OUT/'evaluation.json') and load(OUT/'evaluation.json')==TESTS
    for k,p in [('train',TRAIN),('validation',VALID)]:
        assert m[k+'_sha']==sha(p)==sha(D/k/'hunan_v016.jsonl')==load(REF/'train.json')[k+'_sha']
    rows=read(TRAIN); val=read(VALID); ss=stems()
    assert len(rows)==368 and len(val)==40 and len({r['id'] for r in rows+val})==408
    assert len(ss)==48 and sorted(ss)==m['ids'] and m['eos_weight']==WEIGHT==12
    assert len(set(normalize(r['messages'][-1]['content']) for r in ss.values()))==48
    assert all(len({s['id'] for s in rows if s['parent']==r['parent'] and s['task']=='compose'})==1 for r in ss.values())
    source={r['id']:r for r in read(D/'v014/bank.jsonl')}
    flags=[]
    for key,r in ss.items():
        reply=r['messages'][-1]['content']
        request=r['messages'][1]['content']
        if r['parent'] in source:
            b=source[r['parent']]
            check_answer(b)
            assert reply==b['stem']
        paired=next(s for s in rows if s['parent']==r['parent'] and s['task']=='compose')
        assert reply in paired['messages'][-1]['content']
        if '配方' in request and '配方' not in reply:flags.append(key)
    print('48 unique stems, matched to full tasks. Missing explicit completing-square directive:',flags)
    assert set(normalize(t) for t in sum(TESTS.values(),[])).isdisjoint(normalize(r['messages'][1]['content']) for r in rows+val)
    for ver in ['v005','v012','v013','v014']:
        assert set(map(normalize,NEW)).isdisjoint(normalize(r['messages'][1]['content']) for r in read(D/f'train/hunan_{ver}.jsonl'))
    old=load(D/'v015/evaluation.json')
    assert old==GROUPS and load(D/'v015/extra.json')==TESTS['extra']
    api=[load(RUN/'gateway'/f'{n}.json') for n in ('ping','rubric')]
    assert api[0]['answer'].strip()=='83' and api[1]['answer'].strip()
    assert all(r['model']==r['returned']=='deepseek-v4.1-flash-1214' for r in api)
    print('PASS: stored API responses, reported tokens',sum(r['usage']['total_tokens'] for r in api))
    print('PASS: unchanged training and validation, no duplicate normalized test prompts against these sets')

def train():
    from export_v003 import convert
    from loss_v016 import unit_test
    unit_test()
    t,r,e=[load(RUN/(stage+'.json')) for stage in ('train','reload','export')]
    prior=load(REF/'train.json')
    for rec in [t,r,e]:
        assert rec['complete'] and rec['dataset']=='hunan_v016'
        assert rec['adapter_sha256']==sha(AD/'adapter_model.safetensors')
        assert rec['train_sha']==sha(TRAIN) and rec['validation_sha']==sha(VALID)
    for k in ['base','revision','weight_sha256','gpu','seed','validation','train','schedule','epochs','steps_per_epoch',
              'lr','batch_size','gradient_accumulation','rank','alpha','target_modules','dropout','training_thinking',
              'chunk_size','embedding_device','quantization','nf4_layers','trainable_parameters','before','max_train_tokens']:
        assert prior[k]==t[k],k
    assert len(t['steps'])==len(prior['steps'])==46
    for a,b in zip(t['steps'],prior['steps']):
        assert a['ids']==b['ids'] and a['tokens']==b['tokens']
        assert 0<a['grad_norm']<math.inf and math.isfinite(a['loss']) and a['first_lora_B_max_delta']>0
    assert Counter(x for s in t['steps'] for x in s['ids'])==Counter(v['id'] for v in read(TRAIN))
    log=read(RUN/'eos.jsonl')
    assert [v['id'] for v in log]==[i for s in t['steps'] for i in s['ids'] if i in set(load(OUT/'manifest.json')['ids'])]
    assert len(log)==48 and all(v['eos']==151645 and v['weight']==WEIGHT and math.isfinite(v['terminal_ce']) for v in log)
    assert t['after']==t['validation_by_epoch'][-1] and len(t['after']['per_question'])==40 and r['max_loss_difference']<1e-4
    assert e['gguf_sha256']==sha(W)
    convert(AD,W)
    print('PASS: parameters, seed, validation before training, all 46 batches, 48 EOS labels, reload and GGUF')
    print('Median training probability at reference EOS',statistics.median(math.exp(-v['terminal_ce']) for v in log))
    print('Validation losses',prior['after']['mean'],t['after']['mean'],'max reload difference',r['max_loss_difference'])

def versions(g):
    return {'extra':['v014','v015','v016'],'stem16':['v009','v015','v016']}.get(g,list(MODELS))

def records(g,v):
    if v=='v016' or g=='stem16':return load(RUN/g/(v+'_normal.json'))
    return old_records(g,v)
def paired(g):
    ds={v:records(g,v) for v in versions(g)}
    ref=ds['v015']
    for v,d in ds.items():
        for k in ('server_sha256','base_sha256','system','options','thinking','lora_scale'):
            assert d[k]==ref[k],(g,v,k)
        ans=d['outputs']
        assert not d['thinking'] and d['adapter_sha256']==sha(MODELS[v])
        assert [o['prompt'] for o in ans]==TESTS[g]
        assert [o['input_sha256'] for o in ans]==[o['input_sha256'] for o in ref['outputs']]
        if v=='v016' or g=='stem16':
            print(g,v,round(sum(o['seconds'] for o in ans),2),Counter(o['stop_type'] for o in ans))
            if g=='probes':print('Automatic only',Counter(judge(r,o)[0] for r,o in zip(probes(),ans)))
    return ds
if __name__=='__main__':
    data()
    if '--data-only' not in sys.argv:
        train()
        if '--weights-only' not in sys.argv:
            n=sum(len(d['outputs']) for g in TESTS for d in paired(g).values())
            assert n==336
            print('PASS:',n,'paired records')
