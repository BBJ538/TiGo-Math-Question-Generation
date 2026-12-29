"""Audit shuffled positions at the development stage."""
from dev023 import *
def positions(t):
    vs=options(2,t['m'],t['order'])
    raw=[plan23(p) for p in choices(vs)]
    rels=[]
    for p in raw:
        rel=(p['已知量'],p.get('长减去宽的几倍'))
        if rel not in rels:rels.append(rel)
    def num(p):
        q=plan23(p)
        return rels.index((q['已知量'],q.get('长减去宽的几倍')))+1
    good=sorted({num(p) for p in raw if evaluate22(t,'D',p)['pass_math']})
    return good,num
def matrix(ts,models,folder):
    for m in dict.fromkeys(t['m'] for t in ts if t['f']==2):
        li=[t for t in ts if t['f']==2 and t['m']==m]
        valid=Counter();picked=Counter();keys=Counter()
        for t in li:
            good,num=positions(t)
            valid.update(good)
            for a in models:
                p=load(fname(folder/a,t,'first'))['p']
                if p:
                    picked[num(p)]+=1
                    keys[key23(p)]+=1
        print(m,[valid[j] for j in range(1,6)],[picked[j] for j in range(1,6)],dict(keys))
if __name__=='__main__':
    confirm(D/'dev_lock.json')
    for a in MODELS:confirm(D/('dev_'+a+'.json'))
    matrix(load(D/'dev.json'),MODELS,RUN/'dev')
