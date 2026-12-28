"""Read-only validation for the corrected examples, hybrid run and independently trained adapter."""
import argparse, json, math, re
from fractions import Fraction as Q
from collections import Counter
from check_v005 import check_math,check_planted,ref_fence
from build_v012 import OUT,DATA,ROOT,check,sha,read,DEST,TRANSFER
from generate_v010 import NEW,MODEL,ADAPTERS,probes
from verify_math_v005 import area_problem, reference
from gen_v005_probe import finalize
from score_v005_probe import judge

def load(path):return json.loads(path.read_text('utf8'))

def verify_added(rows):
    for b in rows:
        v=b['verify']
        k=b.get('kind')
        spec=b['params']
        pp=list(spec.values()) if type(spec)==dict else spec
        if k=='弦面积':
            u,n,c=pp
            z=area_problem(dict(A=[-u,0],B=[n,0],C=[0,c]))
            assert v['smax']==z['smax'] and [v['px'],v['py']]==z['point']
            assert v['a']==z['a'] and v['attained']
            assert 'PD' in b['solution'] and '公共底' in b['solution']
        elif k in ('围栏','fence_wall'):
            r,s,w=pp
            if type(w)==str:w=r+s
            for name,value in ref_fence(dict(r1=r,r2=s,W=w)).items():assert value==v[name]
        elif k=='相似':
            ad,db,bc=pp
            assert Q(v['DE'])*(ad+db)==bc*ad and Q(v['DE'])<bc
        elif k in ('摸球','prob_replace'):
            r,blue,mode=pp
            balls='R'*r+'B'*blue
            pairs=[a==b for i,a in enumerate(balls) for j,b in enumerate(balls) if mode in ('放回',True) or i!=j]
            assert Q(v['answer'])==Q(sum(pairs),len(pairs))
        else:raise ValueError(k)
    print('PASS: independent checks of added designs',len(rows))

def data():
    m=load(OUT/'manifest.json')
    assert sha(DATA/'train/hunan_v005.jsonl')==m['old_sha']==load(ROOT/'experiments/hunan_v005/chain_steps_328x1/train.json')['train_sha']
    assert sha(DEST/'transfer.json')==m['transfer_sha'] and load(DEST/'transfer.json')==TRANSFER
    allrows=read(OUT/'tasks.jsonl')
    bank=read(OUT/'bank.jsonl')
    train,valid=check(bank,allrows)
    for name,path,rows in [('train',DATA/'train/hunan_v012.jsonl',train),('validation',DATA/'validation/hunan_v012.jsonl',valid),
                           ('tasks',OUT/'tasks.jsonl',allrows),('bank',OUT/'bank.jsonl',bank)]:
        assert sha(path)==m[name+'_sha'] and read(path)==rows
    assert len({r['id'] for r in bank})==60
    assert set(r['parent'] for r in train)==set(b['id'] for b in bank if b['split']=='train')
    assert len({r['messages'][1]['content'] for r in allrows})==len(allrows)
    check_math(bank[:40])
    check_planted(bank[:40])
    verify_added(bank[40:])
    plans=read(DEST/'selected.jsonl')
    assert len(plans)==44 and all(len(r.get('rejected',[]))<=2 for r in plans)
    designs=read(DEST/'designs.jsonl')
    assert len(designs)==20 and len({d['stem'] for d in designs})==20
    verify_added(designs)
    h=read(DEST/'hybrid.jsonl')
    assert len(h)==24
    for r,p,o in zip(probes(),plans[20:],h):
        assert r['prompt']==o['prompt'] and r['id']==p['id']==o['id']
        assert finalize(r,reference(r))==r['expect'],r['id']
        v=o['computed']; ref=r['expect']
        if r['topic']=='T1':
            assert [v['px'],v['py']]==ref['point'] and v['smax']==ref['smax']
            if r['form']!='stem':assert ref['eq'] in o['response']
        if r['form']=='stem':assert not re.search('【答案】|【解析】',o['response'])
        if r['form']=='repair':assert '【判断】错误' in o['response']
        if r['form']=='audit':assert '【判断】正确' in o['response']
    print('PASS: 24 hybrid records, original prompts and six T1 numeric checks')
    print('Hybrid mechanical only',Counter(judge(r,o)[0] for r,o in zip(probes(),h)))
    # Existing training and evaluation prompts must be disjoint from the transfer questions.
    for path in [DATA/'train/hunan_v004.jsonl',DATA/'train/hunan_v005.jsonl',OUT/'tasks.jsonl']:
        assert not set(TRANSFER)&{r['messages'][1]['content'] for r in read(path)}
    print('PASS: transfer split, task labels, adapter input provenance, number of training parents',len({r['parent'] for r in train}))

def train():
    from export_v003 import convert
    t,r,e=[load(NEW/(a+'.json')) for a in ('train','reload','export')]
    m=load(OUT/'manifest.json')
    assert all(a['complete'] and a['dataset']=='hunan_v012' for a in [t,r,e])
    assert all(a['adapter_sha256']==sha(MODEL.parent/'adapter_model.safetensors') for a in [t,r,e])
    assert m['train_sha']==t['train_sha']==r['train_sha']==e['train_sha']
    assert m['validation_sha']==t['validation_sha']==r['validation_sha']==e['validation_sha']
    assert r['max_loss_difference']<1e-4 and t['after']==t['validation_by_epoch'][-1]
    assert t['trainable_parameters']==7667712 and t['max_train_tokens']<=1024
    assert t['epochs']==1 and len(t['steps'])==46 and len(t['after']['per_question'])==40
    assert Counter(i for s in t['steps'] for i in s['ids'])==Counter(b['id'] for b in read(DATA/'train/hunan_v012.jsonl'))
    assert all(math.isfinite(s['loss']) and 0<s['grad_norm']<math.inf and s['first_lora_B_max_delta']>0 for s in t['steps'])
    assert e['gguf_sha256']==sha(MODEL)
    convert(MODEL.parent,MODEL)
    print('PASS: training coverage, adapter, reload, export',t['before']['mean'],t['after']['mean'],r['max_loss_difference'])

def matched():
    for folder,old,prompts in [(NEW/'probes',ROOT/'experiments/hunan_v005/probes',[p['prompt'] for p in probes()]),
                             (DEST/'transfer',DEST/'transfer',TRANSFER)]:
        a,b=load(old/'v009_normal.json'),load(folder/'v012_normal.json')
        for field in ('server_sha256','base_sha256','options','system','thinking','lora_scale'):
            assert a[field]==b[field],field
        assert [x['input_sha256'] for x in a['outputs']]==[x['input_sha256'] for x in b['outputs']]
        for d,model in [(a,ADAPTERS['v009']),(b,MODEL)]:
            assert [x['prompt'] for x in d['outputs']]==prompts and d['adapter_sha256']==sha(model)
            print(model.name,len(prompts),'seconds',round(sum(o['seconds'] for o in d['outputs']),2),
                  'incomplete',sum(not o['stopped'] for o in d['outputs']))
            if len(prompts)==24:print('Mechanical only',Counter(judge(r,o)[0] for r,o in zip(probes(),d['outputs'])))
    print('PASS: 24 + 8 matched prompts and generation settings')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-only',action='store_true')
    args=ap.parse_args()
    data()
    if not args.data_only:
        train()
        matched()
