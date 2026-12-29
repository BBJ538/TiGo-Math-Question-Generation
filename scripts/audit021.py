"""Supplementary diagnostics. No changes to frozen primary metrics."""
from report021 import *
def data():
    xa,xb=[read(paths(a)[0]) for a in 'SP']
    key_counts=Counter();positions=Counter();duplicates=Counter()
    val=read(paths('S')[1])
    old=read(TRAIN)
    prompts={normalize_before(r) for r in old}
    seen={normalize_before(r) for r in xa if 'contract' in r}
    for i,(x,y) in enumerate(zip(xa,xb,strict=True)):
        assert x['id']==y['id'] and x['messages'][-1]==y['messages'][-1]
        if i<112:assert x==y
        if 'contract' not in x:continue
        t=x['contract'];f=t['f']
        vs=variants(f,'D',int(t['id']))
        gold=json.loads(x['messages'][-1]['content'])
        rr=inspect(t,'D',gold)
        assert rr['pass_math']
        if i>=112:
            pr=inspect(t,'D',y['previous'])
            assert pr['pass_math'] and pr['key']!=rr['key']
            key_counts[str(f)+' '+rr['key']]+=1
        branch=next(v for v in vs if list(v)==list(gold) and all(val in v[k] for k,val in gold.items()))
        for k,v in branch.items():
            if len(v)>1:positions[f'{len(v)}选{v.index(gold[k])+1}']+=1
    assert len(xa)==192 and len(val)==40
    assert not {int(x['contract']['id']) for x in xa+val if 'contract' in x}&{int(t['id']) for t in tasks()}
    for r in val:
        if normalize_before(r) in seen:duplicates['validation_same_description']+=1
    for r in xa:
        if normalize_before(r) in prompts:duplicates['old_same_description']+=1
    audit=dict(actions=key_counts,positions=positions,description_overlap=duplicates)
    put(D/'data_audit.json',dump(audit));print(audit)
def normalize_before(r):return r['messages'][1]['content'].split('\n')[0].strip()
def diagnostics():
    out={}
    for n in NAMES:
        for idx in range(1+(n[0]=='D')):
            c=Counter();ids=[]
            for t in tasks()[120:]:
                first,second=[load(file(n,t,j)) for j in (1,2)]
                x,y=[z['results'][idx] for z in (first,second)]
                c['exact_repeat']+=first['response']==second['response']
                if not x['pass_math']:c['first_fail']+=1
                elif not y['pass_math']:c['second_fail']+=1
                elif x['key']==y['key']:c['same_key']+=1
                else:
                    c['changed']+=1;ids.append(t['qid'])
                    if t['f'] not in (0,4):c['exclude_curve']+=1
            assert sum(c[k] for k in ('first_fail','second_fail','same_key','changed'))==40
            out[n+'+'*idx]=dict(metrics=c,success=ids)
            print(n+'+'*idx,c)
    put(D/'diagnostics.json',dump(out))
if __name__=='__main__':
    data()
    if sys.argv[1]=='all':diagnostics()
