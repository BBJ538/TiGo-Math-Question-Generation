"""Branch only on model-generated fields. Do not pass the task key or test ID into the grammar."""
from co19_math import fields
from itertools import product
import random,json
SYS='你是初中数学命题教师。严格按要求完成命题，检查数学条件与结论。'
def variants(f,mode,shuffle=None):
    spec={k:list(v) for k,v in fields({'f':f},'C' if mode=='C' else 'D').items()}
    if shuffle is not None:
        rng=random.Random(shuffle)
        for v in spec.values():rng.shuffle(v)
    if mode!='D' or f not in (2,3):return [spec]
    head=next(iter(spec))
    result=[]
    for option in spec[head]:
        branch={**spec,head:[option]}
        if f==3 and option=='五数缺一给均值':del branch['抽样关系']
        if f==2 and option!='长减去宽的倍数为正整数':del branch['长减去宽的几倍']
        result.append(branch)
    return result
def expand(p):
    p=p.copy()
    if p.get('数据模型')=='五数缺一给均值':p.setdefault('抽样关系','不抽球')
    # Legacy dict literal eagerly reads the unused multiple even for a wall or perimeter.
    if p.get('已知量') in ('周长','三边和且长边靠墙'):p.setdefault('长减去宽的几倍','1')
    return p
def render(p):return json.dumps(p,ensure_ascii=False,separators=(',',':'))
def grammar(vs):
    def q(v):return json.dumps(v,ensure_ascii=False)
    def line(v):
        parts=[q('{')]
        for j,(key,options) in enumerate(v.items()):
            parts+=[q((',' if j else '')+q(key)+':'),'('+' | '.join(q(q(x)) for x in options)+')']
        return ' '.join(parts+[q('}')])
    return 'root ::= '+' | '.join('('+line(v)+')' for v in vs)+'\n'
def choices(vs):
    for v in vs:
        for vals in product(*v.values()):yield dict(zip(v,vals))
def prompt(text,mode,vs):
    tip='选一个题型及参数' if mode=='C' else '设计题目，逐项组合数学关系和所给条件，使各项互相兼容并符合要求，由程序另行求出具体数据'
    lead='从以下分支中选一个，只写该分支字段。' if len(vs)>1 else ''
    return text+'\n'+tip+'。仅返回JSON，每个字段从下列候选中选一个，字段顺序不变。'+lead+'\n'+json.dumps(vs if len(vs)>1 else vs[0],ensure_ascii=False)
if __name__=='__main__':
    for f in range(5):
        old=list(choices(variants(f,'old')));new=list(choices(variants(f,'D')))
        assert all('长减去宽的几倍' not in p for p in new if p.get('已知量') in ['周长','三边和且长边靠墙'])
        assert all('抽样关系' not in p for p in new if p.get('数据模型')=='五数缺一给均值')
        assert all('抽样关系' in p for p in new if p.get('数据模型')=='两色球')
        print(f,len(old),len(new))
