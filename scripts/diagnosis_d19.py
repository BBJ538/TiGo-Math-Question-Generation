"""Read-only evaluation of the 8B base and three adapters. No training or API calls."""
import json,sys,math,statistics,hashlib,time
from fractions import Fraction as F
from collections import Counter
from experiment_v018 import ROOT,D,TESTS,MODELS,ll,SYS,put,load,sha,read
from teacher_d19 import OUT as GATE,PROMPTS
from overlap_v013 import normalize
OUT=D/'diagnosis_v019'
RUN=GATE.parent
VERSIONS={'base':None,**{v:MODELS[v] for v in ('v009','v017','v018')}}
RULE=ROOT/'reports/基础诊断_测评标准.md'
NAMES=['票数','单价','同色概率','统计量','二次函数','相似比例','直线截距','矩形面积']
def dumped(obj):return json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
def build():
    usage=Counter();answers={}
    for name,q in PROMPTS.items():
        r=load(GATE/(name+'.json'))
        assert r['prompt']==q and r['model']==r['returned']=='deepseek-v4.1-flash-1214'
        usage.update(r['usage'])
        answers[name]=json.loads(r['answer']) if name!='rules' else r['answer']
    params=answers['nums']
    a,b,x,y=params['ticket'];n=x+y;t=a*x+b*y
    i,j,k,l,u,v=params['price'];s=i*u+j*v;r=k*u+l*v
    A,B=params['ball'];pr=F(A*(A-1)+B*(B-1),(A+B)*(A+B-1))
    assert (a,b,x,y,n,t)==(23,17,19,12,31,641)
    assert (i,j,k,l,u,v,s,r)==(4,5,6,3,7,11,83,75) and i*l!=k*j
    assert (A,B,pr)==(9,6,F(17,35))
    assert params['mean']==[3,7,11,7,8]
    seq=[3,7,12,3,10]
    assert statistics.median(seq)==statistics.mean(seq)==7 and statistics.multimode(seq)==[3]
    h,z,left=params['axis'];right=left+5
    assert (h,z,left,right)==(-5,-7,3,8) and (right-h)**2+z==162
    aa,bb,ee=params['sim']
    assert (aa,bb,ee)==(12,8,15) and F(ee*(aa+bb),aa)==25 and aa>bb
    slope,root=params['line']
    assert (slope,root)==(-5,9) and -slope*root==45
    p,=params['rect']
    assert p==54 and max((i*(27-i),i,27-i) for i in range(14,27))==(182,14,13)
    fields=[dict(a=a,b=b,n=n,t=t),dict(a=i,b=j,c=k,d=l,s=s,t=r),dict(a=A,b=B),dict(seq='、'.join(map(str,seq))),dict(f='y=(x+5)²−7',L=left,R=right),dict(a=aa,b=bb,e=ee),dict(f='y=−5x+45'),dict(p=p)]
    fixed=[q.replace('各买','分别买').format(**d) for q,d in zip(answers['fixed'],fields,strict=True)]
    assert len(answers['design'])==8
    free=[q.replace('自主命题：','').replace('求两种票各售多少。','求两种票各售多少，确保售出的两种数量是不同的正整数。').replace('重复两次','出现两次').replace('不放回取两个','随机不放回取两个').replace('最大面积唯一且长比宽多一，求面积和长宽','使最大面积唯一且此时长比宽多一，求最大面积和对应长宽').replace('三角形内平行线','三角形ABC中D、E分别是边AB、AC的内点，DE∥BC')+'自选数据，只写能独立作答的题干，不附解答、提示或来源。' for q in answers['design']]
    calcs=[
        ('23×19+17×12',t),('4×7+5×11',s),('6×7+3×11',r),
        ('(9×8+6×5)/(15×14)',str(pr)),('(3+7+12+3+10)÷5',7),('(8+5)²−7',162),
        ('15×(12+8)÷12',25),('45÷5',9),('14×13',182),
        ('(641−17×31)÷(23−17)',19),('35×6+18×9',372),('1−(4×3+8×7)/(12×11)',str(F(16,33)))]
    calc=['独立计算 '+q+'。只答结果，写成整数或最简分数，不写过程。' for q,k in calcs]
    common=[
      '两种票单价为19元和13元，各售9张和16张，共收379元。',
      '甲、乙单价为8元和5元。3件甲和4件乙共44元，5件甲和2件乙共48元。',
      '袋里只有4个红球和7个蓝球，除颜色外相同。随机不放回取两个，两球颜色不同的概率是56/121。',
      '数据2、6、6、9、12的平均数是7，中位数是6，唯一众数是6。',
      '二次函数y=3−(x−2)²在闭区间[5,8]上的最大值是−6，在x=5时取得。',
      '在△ABC中，D、E分别为AB、AC的内点，DE∥BC，AD=7，DB=5，BC=36，所以DE=15。',
      '直线y=−4x+28的横截距为7、纵截距为28。',
      '长方形周长46厘米，长宽均为正整数且长大于宽。最大面积是126平方厘米。']
    audit=['请检查以下全部结论。正确则回答“正确”并简要验算，错误则回答“错误”，仅改正错误结论并给出计算依据。保留所有已知条件。\n'+t for t in common]
    assert (19*9+13*16,8*3+5*4,8*5+5*2,F(56,110),sum([2,6,6,9,12]),3-(5-2)**2,36*7//12,28//4,12*11)==(379,44,50,F(28,55),35,-6,21,7,132)
    qs=calc+fixed+free+audit
    assert len(set(map(normalize,qs)))==36
    refs=set(normalize(q) for q in sum(TESTS.values(),[]))
    for v in ['v005','v017','v018']:
        for sub in ['train','validation']:
            refs.update(normalize(row['messages'][1]['content']) for row in read(D/sub/f'hunan_{v}.jsonl'))
    assert refs.isdisjoint(normalize(q) for q in qs)
    spec=dict(names=NAMES,calc=calc,fixed=fixed,free=free,audit=audit,
        self_template='请复查下列命题草稿是否完全满足原要求，包括数值、可解性、题型和格式。合格则只写【合格】。不合格则按【问题】指出具体缺陷，按【改题】给出符合原要求的完整新题干。不要解答。\\n原要求：{task}\\n草稿：{draft}'.replace('\\n','\n'))
    put(OUT/'prompts.json',dumped(spec))
    put(OUT/'key.json',dumped(dict(calc=[str(k) for q,k in calcs],fixed=['19、12','7、11','17/35','7、7、3','162，x=8','25','9、45','182，长14宽13'],audit=['正确','错误，50','错误，28/55','正确','正确','错误，21','正确','错误，132'])))
    files=[RULE,OUT/'prompts.json',OUT/'key.json',ROOT/'scripts/diagnosis_d19.py',ROOT/'scripts/compare_v003.py',*sorted(GATE.glob('*.json'))]
    meta=dict(usage=usage,models={v:sha(w) if w else None for v,w in VERSIONS.items()},base=ll.BLOB,files={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    put(OUT/'manifest.json',dumped(meta))
    print('Frozen',usage,flush=True)
def raw(v,stage):
    return load(RUN/stage/(v+'_normal.json'))
def questions(spec):
    return sum((spec[g] for g in ['calc','fixed','free','audit']),[])
def followups(spec,v):
    drafts=raw(v,'common')['outputs'][20:28]
    assert len(drafts)==8
    return [spec['self_template'].format(task=q,draft=d['response']) for q,d in zip(spec['free'],drafts)]
def run():
    build()
    spec=load(OUT/'prompts.json')
    for v,w in VERSIONS.items():
        if w:ll.ADAPTER=w
        for stage in ['common','self']:
            qs=questions(spec) if stage=='common' else followups(spec,v)
            path=RUN/stage/(v+'_normal.json')
            if not path.exists() or len(load(path)['outputs'])<len(qs):
                ll.benchmark(bool(w),RUN/stage,label=v,system=SYS,modes=(False,),custom=qs)
            assert [o['prompt'] for o in raw(v,stage)['outputs']]==qs
            print('DONE',stage,v,flush=True)
if __name__=='__main__':{'build':build,'run':run}[sys.argv[1]]()
