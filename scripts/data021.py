"""Matched supervision with no dependency on inference or scores."""
from tasks021 import *
from import_v013 import read
from overlap_v013 import normalize
from teacher021 import jobs
from data020 import CLAUSES
from copy import deepcopy
import re
def teaching():
    phrases=[];usage=Counter()
    for tag,q,_ in jobs():
        r=load(RUN/'gateway'/(tag+'.json'))
        assert r['prompt']==q and r['model']==r['returned']=='deepseek-v4.1-flash-1214'
        usage.update(r['usage'])
        if tag.startswith('stem'):
            lines=json.loads(r['answer'])
            assert len(lines)==4
            phrases.append(lines)
        if tag=='second':
            variants2=json.loads(r['answer'])
            assert len(variants2)==8
    return phrases,variants2,usage
def pack(t,kind,text,vs,ref,**extra):
    return dict(id='pair21-'+t['id'],task=kind,contract=t,**extra,messages=[dict(role='system',content=SYS),dict(role='user',content=prompt(text,'D',vs)),dict(role='assistant',content=render(ref))])
def intro(bases,f,k,i):
    ix=4 if f==3 and k>=3 else 5 if f==4 else f
    s=bases[ix][i%4]
    if f==2:s='要求长严格大于宽。'+s
    return s
def standard(f,i,bases):
    val=i>=32
    fix=8<=i<16
    seed=(86000 if val else 81000)+f*100+i
    rng=random.Random(seed)
    k=(i+f)%5
    ks=[k];e=''
    t=dict(id=str(seed),f=f,ks=ks,extra=e)
    text=intro(bases,f,k,i)+CLAUSES[f][k]+'。'
    if f==2 and not val:
        e=['菜园','运动场'][i%2]
        t['extra']=e;text+='背景用'+e+'。'
    if f==1 and not val and k in (0,1,2):
        t['extra']='AE和EC';text+='以AE与EC为求比条件。'
    if f==3 and k<3 and i%2:
        t['extra']='直接';text+='两种颜色各有几球要直接给出。'
    vs=variants(f,'D',seed)
    pool=list(choices(vs));rng.shuffle(pool)
    good=[p for p in pool if inspect(t,'D',p)['pass_math']]
    assert good
    target=good[0]
    lead=['请构造数学条件。','为九年级校考做命题设计。','构思一题，拟定各项。','为课堂检测命一道新题。'][i//4%4]
    if val:lead='独立拟定一题。' if i<36 else '请为周测筛选合适的设计。'
    meta={}
    if fix:
        options=[]
        for p in pool:
            if set(p)==set(target) and sum(p[k]!=target[k] for k in p)==1 and not assess(t,'D',p)['pass_math']:
                options.append(p)
        wrong=options[0]
        lead='核查下列设计。找出唯一冲突项，修正后只返回完整方案。'
        text+='拟议方案'+render(wrong)
        meta['wrong']=wrong
    return pack(t,'valid' if val else 'repair' if fix else 'select',lead+text,vs,target,**meta)
def double(f,i,bases,second):
    seed=83000+f*100+i
    rng=random.Random(seed)
    ks=[];extra=''
    if f==1:ks=[[0,1,3],[2,3,4],[0,1,4],[1,2,4]][i//4]
    if f==2:
        ks=[[0,1,3],[2,3,4],[0,2,4],[1,2,4]][i//4]
        extra=['菜园','运动场'][i%2]
    if f==3:ks=[[0,1,2],[3,4],[1,2],[3,4]][i//4]
    if f in (0,4):ks=[([0],[1],[],[4]) if f==0 else ([2],[3],[],[4])][0][i//4]
    t=dict(id=str(seed),f=f,ks=ks,extra=extra)
    vs=variants(f,'D',seed)
    candidates=list(choices(vs));rng.shuffle(candidates)
    legal={}
    for p in candidates:
        r=inspect(t,'D',p)
        if r['pass_math']:legal.setdefault(r['key'],p)
    keys=sorted(legal)
    assert len(keys)>=2
    take=(i%4+i//4+f)%len(keys)
    wanted=keys[take];prior=keys[(take+1+(i//4)%(len(keys)-1))%len(keys)]
    gold=legal[wanted];old=legal[prior]
    text=['为课后练习做一道备选题。','设计一道可独立解决的测试题。','出一道复习自测题。','请为月考设计一道题。'][i//4]+intro(bases,f,ks[0] if ks else 0,i)
    if ks:text+=('只需选以下一种。' if len(ks)>1 else '')+'或'.join(CLAUSES[f][k] for k in ks)+'。'
    if extra:text+='情境选'+extra+'。'
    inst=['已有设计','此前选用','先前采用','第一次方案'][i%4]+render(old)+'。'+second[(i+f)%8]
    return (pack(t,'design',text,vs,gold,key=wanted),pack(t,'design',text+'\n'+inst,vs,gold,key=wanted,previous=old,prior=prior))
def build21():
    confirm(D/'freeze.json')
    bases,second,usage=teaching()
    common=[standard(f,i,bases) for f in range(5) for i in range(16)]
    replay=[r for r in read(TRAIN) if r['task']=='retain']
    assert len(replay)==32
    common+=replay
    val=[standard(f,i,bases) for f in range(5) for i in range(32,40)]
    pairs=[double(f,i,bases,second) for f in range(5) for i in range(16)]
    historic=load(ROOT/'data/v018/evaluation.json')
    blocked=[t['text'] for t in tasks()+questions()]+sum(historic.values(),[])+[r['task'] for r in load(ROOT/'data/co19/tasks.json')]
    taboo={normalize(x) for x in blocked}
    held=[(t['f'],t['ks'],t['extra']) for t in tasks() if t['hold']]
    source=[D/'freeze.json',TRAIN,*sorted((RUN/'gateway').glob('*.json'))]+[ROOT/'scripts'/(s+'.py') for s in 'data021 teacher021 train021 train020 data020 verify_v005_qlora verify_8b_qlora pilot export_v003'.split()]
    for j,a in enumerate('SP'):
        rows=common+[p[j] for p in pairs]
        assert len(rows)==192 and len(set(r['id'] for r in rows+val))==232
        assert Counter(r['task'] for r in rows)==dict(retain=32,design=80,select=40,repair=40)
        inputs=[r['messages'][1]['content'] for r in rows+val]
        assert len(set(normalize(s) for s in inputs))==232
        assert all(normalize(s.split('\n')[0]) not in taboo for s in inputs)
        for r in rows+val:
            if 'contract' not in r:continue
            t=r['contract']
            assert (t['f'],t['ks'],t['extra']) not in held
            ans=inspect(t,'D',json.loads(r['messages'][-1]['content']))
            assert ans['pass_math']
            if 'previous' in r:
                assert inspect(t,'D',r['previous'])['key']!=ans['key']
        tr,va=paths(a)
        for path,data in [(tr,rows),(va,val)]:put(path,''.join(render(r)+'\n' for r in data))
        m=dict(train=192,validation=40,train_sha=sha(tr),validation_sha=sha(va),files=hashes(source),seed=2023,usage=usage)
        put(D/a/'manifest.json',dump(m))
    left,right=[read(paths(a)[0]) for a in 'SP']
    assert left[:112]==right[:112] and sha(paths('S')[1])==sha(paths('P')[1])
    for r,s in zip(left[112:],right[112:]):
        x,y=r['messages'],s['messages']
        assert x[0]==y[0] and x[2]==y[2] and r['id']==s['id'] and r['contract']==s['contract']
        assert x[1]['content'].splitlines()==y[1]['content'].splitlines()[:1]+y[1]['content'].splitlines()[2:]
    print('Matched',len(left),len(val),usage)
if __name__=='__main__':build21()
