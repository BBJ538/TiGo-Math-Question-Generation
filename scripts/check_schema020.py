"""The sets of semantically distinct legal D outputs must match before and after branching."""
from eval020 import *
from pathlib import Path
from collections import Counter
def canonical(p):
    p=p.copy()
    if p.get('已知量') in ('周长','三边和且长边靠墙'):p.pop('长减去宽的几倍',None)
    if p.get('数据模型')=='五数缺一给均值':p.pop('抽样关系',None)
    return render(p)
def main():
    freeze()
    total=Counter()
    for t in questions():
        f=t['f'];legal={}
        for mode in ('old','D','C'):
            sol={}
            for p in choices(variants(f,mode)):
                r=assess(t,mode,p)
                if not r['pass_math']:continue
                assert r['item']['stem'] and r['item']['answer'] and r['item']['solution']
                if mode=='D':
                    if p.get('数据模型')=='五数缺一给均值':assert '抽样关系' not in p
                    if p.get('已知量') in ('周长','三边和且长边靠墙'):assert '长减去宽的几倍' not in p
                k=canonical(p)
                if k in sol:assert r==sol[k]
                sol[k]=r
            assert sol
            total[mode]+=len(sol)
            legal[mode]=sol
        assert legal['old']==legal['D'],t
    print('Legal 120-request mappings',total)
    put(D/'schema_check.json',dump(dict(legal=total,script=sha(Path(__file__).resolve()))))
if __name__=='__main__':
    from collections import Counter
    main()
