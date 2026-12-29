"""Exploratory matched change of only the arithmetic output instruction."""
from diagnosis_d19 import OUT,RUN,load,put,raw,ll,SYS,VERSIONS,dumped
import sys
def prompts():
    before=load(OUT/'prompts.json')['calc']
    suffix='只答结果，写成整数或最简分数，不写过程。'
    assert all(q.endswith(suffix) for q in before)
    return [q[:-len(suffix)]+'先逐步计算，写出必要的中间结果，最后给出整数或最简分数。' for q in before]
def freeze():
    put(OUT/'steps.json',dumped(dict(prompts=prompts(),rule='探索性补测。看到基座直接作答结果后追加。主指标为终值精确正确，另核对过程中的关键等式、是否展示中间结果，复读或截断不算完整通过。不替换原有结果。')))
if __name__=='__main__':
    freeze()
    if sys.argv[1]=='run':
        for v,w in VERSIONS.items():
            if w:ll.ADAPTER=w
            if not (RUN/'steps'/(v+'_normal.json')).exists() or len(raw(v,'steps')['outputs'])<12:
                ll.benchmark(bool(w),RUN/'steps',label=v,system=SYS,modes=(False,),custom=prompts())
            assert [r['prompt'] for r in raw(v,'steps')['outputs']]==prompts()
