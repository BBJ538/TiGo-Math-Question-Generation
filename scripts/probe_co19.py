"""Post-hoc diagnostics only. No regeneration or rewriting of original evidence."""
from co19 import *
from co19_math import build,fields
from check_co19 import verify,grade,norm
from collections import Counter
from itertools import product
def run():
    summary=load(DATA/'results.json')
    assert all(sha(ROOT/k)==val for k,val in summary['files'].items())
    retries=load(DATA/'retry.json')
    counts={}
    extra={}
    for g in 'ABCD':
        canonical=[];recovered=[];intent=[];same=[];plan_fail=[];repeat=[];sel=[]
        for t in tasks():
            i=t['id'];key=g+i
            first=load(path(g,i,1))
            last=load(path(g,i,2)) if key in retries else first
            code,note=grade(t,last)
            if key in retries:
                if code=='P':recovered.append(i)
                if norm(first['output']['response'])==norm(last['output']['response']):same.append(i)
            if code=='P':
                if g=='A':
                    families={'32':'31','34':'33','36':'35','40':'39','45':'41','49':'41'}
                    marker=families.get(i,i)
                else:
                    item=last['math']['item']
                    marker=dump([item['structure'],item['certificate']])
                canonical.append(marker)
            if g=='B':
                item=build(t,'B',{})
                verify(t,item)
                base=item['stem']
                if norm(base)!=norm(last['output']['response']):
                    assert norm(base.replace('请列一元二次方程',''))==norm(last['output']['response'])
                sel.append(norm(base))
            if g=='D':
                for n,r in enumerate([first,last],1):
                    p=json.loads(r['output']['response'])
                    if p.get('数据模型')=='五数缺一给均值':
                        p['抽样关系']='不抽球'
                    try:v=build(t,g,p)
                    except ValueError:continue
                    verify(t,v)
                    if 'error' in r['math']:intent.append([i,n])
            if g in 'CD':
                opts=fields(t,g)
                ok=0;total=0
                for values in product(*opts.values()):
                    total+=1
                    try:v=build(t,g,dict(zip(opts,values)))
                    except ValueError:continue
                    verify(t,v);ok+=1
                assert ok
                plan_fail.append([i,ok,total])
        counts[g]=dict(unique_data=len(set(canonical)),recovered=recovered,retry_unchanged=same)
        if sel:extra['python_drafts']=len(set(sel))
        if intent:extra['inapplicable_ignored']=intent
        if plan_fail:
            extra[g]=dict(uniform_mean=sum(a/b for _,a,b in plan_fail)/len(plan_fail),space=plan_fail)
    put(DATA/'posthoc.json',dump(dict(metrics=counts,review=extra)))
    print(counts,extra['python_drafts'],extra.get('inapplicable_ignored'),extra['C']['uniform_mean'],extra['D']['uniform_mean'])
if __name__=='__main__':run()
