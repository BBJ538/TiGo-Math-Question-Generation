"""Exploratory order / instruction sensitivity. Same statements, no feedback."""
from diagnosis_d19 import OUT,RUN,load,put,raw,ll,SYS,VERSIONS,dumped
def prompts():
    prefix='先用已知条件独立算出每项结论，写出简短验算，与原结论逐项比较。最后再判断，全部无误写“正确”，否则写“错误”并仅改正错误结论。保留所有已知条件。\n'
    return [prefix+q.split('\n',1)[1] for q in load(OUT/'prompts.json')['audit']]
if __name__=='__main__':
    put(OUT/'order.json',dumped(dict(prompts=prompts(),rule='看过全部主测和两组计算后探索性加测。原陈述、解码、参考值和完整通过标准不变，提示要求验算并比较后再作判断。对错方向和完整通过分列。判断必须明确且不自相矛盾。另记是否按先验后判的顺序。')))
    for v,w in VERSIONS.items():
        if w:ll.ADAPTER=w
        if not (RUN/'order'/(v+'_normal.json')).exists() or len(raw(v,'order')['outputs'])<8:
            ll.benchmark(bool(w),RUN/'order',label=v,system=SYS,modes=(False,),custom=prompts())
        assert [r['prompt'] for r in raw(v,'order')['outputs']]==prompts()
