from core023 import *
import tasks022 as tt
import random
def task(qid,kind,f,ks,e,j,seed,order,lead,m='D'):
    idx=5 if f==3 and min(ks)>=3 else f
    s=lead+tt.B[idx][j]
    if e:s+=dict(花圃='以花圃为背景。',菜园='地块是菜园。',运动场='情境限定为运动场。',直接='直接给出两色球各自的个数。',和差='只给出两色球个数的和与差。',AD和DB='给出AD与DB以确定相似比。',AE和EC='给出AE与EC以确定相似比。',DE和BC='给出DE与BC以确定相似比。')[e]
    opts=[(tt.K,tt.L)[j][f][k] for k in ks]
    if j:opts.reverse()
    s+=('其余条件自行决定' if not opts else '，且'.join(opts) if f in (0,4) or len(opts)==1 else '下面的要求选一项即可（'+' 或 '.join(opts)+'）')+'。'
    return proof23(dict(qid=qid,kind=kind,f=f,ks=ks,extra=e,id=str(seed),order=order,m=m,text=s))
def dev():
    ts=[]
    for f,li in enumerate([[0,2,4],[1,2,4],[0,3,4],[0,1,3],[1,3,5]]):
        for h,i in enumerate(li):
            ks,e=tt.clauses(f,True)[i]
            for j in range(2):
                for m in ('DFH' if f==2 else 'D'):
                    z=f*6+h*2+j
                    t=task('V%02d%s'%(z,m),'dual',f,ks,e,j,102300+z//2,1850+z,['为九年级数学原创一道练习题，要求题干与设问完整，答案和推导由程序另行完成。','为初三年级的课堂训练选题，完整设问，程序负责后续验算。'][j],m)
                    if f==2:
                        pools=[set(render(plan23(p)) for p in choices(options(2,g,t['order']))) for g in 'DFH']
                        assert pools[0]==pools[1]==pools[2] and len(pools[0])==30
                    ts.append(t)
    return ts
def decide(ts):
    scores={}
    for a in MODELS:
        confirm(D/('dev_'+a+'.json'))
        scores[a]={}
        for m in 'DFH':
            rows=[(t,trial(RUN/'dev'/a,t)) for t in ts if t['m']==m and t['f']==2]
            ms=[changed(r,t,b) for t,r in rows for b in ARMS]
            scores[a][m]=dict(first=sum(x['first'] for x in ms)//4,**{k:sum(x[k] for x in ms) for k in ['changed','both','second']})
    # Prioritize paired success, then both, then second. Exact ties retain original D, then F, H.
    best=max('DFH',key=lambda m:tuple(sum(scores[a][m][k] for a in MODELS) for k in ['changed','both','second']))
    result=dict(selected=best,scores=scores,files=hashes([D/'dev_lock.json',*[D/('dev_'+a+'.json') for a in MODELS]]))
    put(D/'decision.json',dump(result));print(result)
if __name__=='__main__':
    ts=dev()
    lock('dev',ts,[*sorted((RUN/'gateway').glob('*.json')),*sourcehash('teacher023 tasks022')])
    for a in MODELS:
        if not (D/('dev_'+a+'.json')).exists():run23('dev',a,ts)
    decide(ts)
