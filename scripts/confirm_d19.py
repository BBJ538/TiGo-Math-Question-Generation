"""Matched arithmetic replication with new operands, all conditions fixed before inference."""
from diagnosis_d19 import OUT,RUN,load,put,raw,ll,SYS,VERSIONS,dumped,normalize,D,read
from fractions import Fraction as F
import sys
ITEMS=[
 ('27×16+14×23',27*16+14*23),('8×9+7×13',8*9+7*13),('9×6+4×17',9*6+4*17),
 ('(7×6+8×7)/(15×14)',F(7*6+8*7,15*14)),('(4+9+16+4+12)÷5',F(4+9+16+4+12,5)),('(9+6)²−13',(9+6)**2-13),
 ('18×(9+5)÷9',F(18*(9+5),9)),('56÷7',F(56,7)),('17×16',17*16),
 ('(754−14×39)÷(27−14)',F(754-14*39,27-14)),('32×8+17×11',32*8+17*11),('1−(5×4+9×8)/(14×13)',1-F(5*4+9*8,14*13))]
def prompts():
    suffix=['只答结果，写成整数或最简分数，不写过程。','先逐步计算，写出必要的中间结果，最后给出整数或最简分数。']
    return ['独立计算 '+q+'。'+tail for tail in suffix for q,_ in ITEMS]
def freeze():
    ps=prompts()
    assert len(set(ps))==24
    prev=set(load(OUT/'prompts.json')['calc']+load(OUT/'steps.json')['prompts'])
    assert prev.isdisjoint(ps)
    for v in ['v005','v017','v018']:
        for sub in ['train','validation']:
            assert set(map(normalize,ps)).isdisjoint(normalize(r['messages'][1]['content']) for r in read(D/sub/f'hunan_{v}.jsonl'))
    put(OUT/'confirm.json',dumped(dict(prompts=ps,key=[str(x) for q,x in ITEMS],rule='第一组补测后决定复验。第二组换数字、保留题型和两种指令。各自独立请求，前12条要求只报结果，后12条要求分步计算，终值准确和严格依格式给出正确答案分列。')))
if __name__=='__main__':
    freeze()
    for v,w in VERSIONS.items():
        if w:ll.ADAPTER=w
        if not (RUN/'confirm'/(v+'_normal.json')).exists() or len(raw(v,'confirm')['outputs'])<24:
            ll.benchmark(bool(w),RUN/'confirm',label=v,system=SYS,modes=(False,),custom=prompts())
        assert [r['prompt'] for r in raw(v,'confirm')['outputs']]==prompts()
