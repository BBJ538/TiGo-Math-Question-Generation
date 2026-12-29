"""Matched inputs and secondary flat rectangle sensitivity check."""
from tasks022 import *
def configs(a):
    g=load(D/'decision.json')['chosen']
    return [(a+'plain',g,False),(a+'split',g,True),(a+'C','C',False),(a+'alt','F' if g=='D' else 'D',False)]
def subset(n):
    return [t for t in load(D/'tasks.json') if not n.endswith('alt') or t['f']==2]
def counts(n,g,sp,a):
    ts=subset(n);confirm(D/(n+'.json'))
    assert load(D/(n+'.json'))['sha']==sha(weight(a))
    main=[];double=[];fixed=[];strict=[];by=[0]*5;keys=[0]*5;held=0;unique=set();errors=Counter();raw=0;raw2=0;math=0;rejects=0
    for t,rows in zip(ts,verify22(n,g,sp,ts),strict=True):
        f=t['f']
        before=[]
        for row in rows:
            r=row['result']
            if r['pass_math']:math+=1
            else:
                errors[r['reason']]+=1
                if r['reason']=='格式错误':rejects+=1
            if g!='C':
                ori=inspect(t,'D',decode(json.loads(row['response']))) if r.get('reason')!='格式错误' else r
                assert not ori['pass_math'] or ori==r
                before.append(dict(result=ori))
            else:before.append(row)
        if len(rows)==1:
            r=rows[0]['result'];s=int(r['pass_math'])
            main.append(s);by[f]+=s;held+=s*t['hold'];raw+=int(before[0]['result']['pass_math'])
            if s:unique.add(r['item']['stem'])
        else:
            w=dual(rows,t.get('key'));double.append(w[:4]);keys[f]+=w[3]
            raw2+=dual(before,t.get('key'))[3]
            if len(w)==5:fixed.append(w[4])
            if f in (1,2,3):
                strict.append(int(w[3] and not (f==3 and {rows[0]['result']['k'],rows[1]['result']['k']}=={1,2})))
    summary=dict(main=sum(main),paired=sum(x*y for x,y in zip(main[::2],main[1::2])),held=held,by=by,double=list(map(sum,zip(*double))),fixed=sum(fixed),strict=sum(strict),keys=keys,raw=raw,raw2=raw2,unique=len(unique),math=math,format_errors=rejects)
    print(n,summary,flush=True)
    return dict(summary=summary,single=main,dual=[v[3] for v in double],fixed=fixed,details=double,strict=strict,errors=errors)
def runarm(a):
    confirm(D/'freeze.json')
    assert load(D/'freeze.json')['server']==sha(ll.SERVER)
    cs=configs(a)
    for prep in [cs[:3],cs[3:]]:
        run22(a,prep,subset(prep[0][0]))
        for n,g,sp in prep:put(D/(n+'_scores.json'),dump(counts(n,g,sp,a)))
def direct(a,kind):
    from data_v004 import SYS as system
    if kind=='history':
        qs=load(ROOT/'data/v018/evaluation.json')
        prompts=sum([qs[k] for k in ('new','fresh','transfer','probes')],[])
    else:
        assert kind=='free'
        prompts=load(D/'free.json')
    ll.ADAPTER=weight(a)
    ll.benchmark(True,RUN/kind,label='v022'+a,system=system,modes=(False,),custom=prompts)
if __name__=='__main__':
    if sys.argv[1]=='before':
        freeze()
        for a in 'SP':runarm(a)
    elif sys.argv[1]=='run':runarm(sys.argv[2])
    else:direct(sys.argv[2],sys.argv[1])
