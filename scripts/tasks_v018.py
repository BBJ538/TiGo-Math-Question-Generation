"""Keep the 48 source configurations and replace just the multiple choice tasks."""
import re,json,copy
from collections import Counter
from fractions import Fraction as F
from teacher_v018 import OUT as GATE,SPECS,prompt
from check_v017 import check_numbers
from experiment_v017 import OUT as OLD,load,read,sha
from string import Formatter

def clean(t):
    t=re.sub(r'[；。]\{edit\}[^。]*。?$','。',t)
    return (t.replace('原型一：','').replace('原型二：','').replace('先各买','先分别买').replace('再各买','再分别买')
            .replace('原计划各买','原计划分别买').replace('以{d}为未知量','把末项写成未知量并给出均值')
            .replace('求{d}与中位数','求末项与中位数').replace('原解是否','原数据是否')
            .replace('让学生反求','让学生求').replace('末项未知','将末项设为未知数并给出均值')
            .replace('已知单价{a}元、{b}元','已知单价分别为{a}元、{b}元')
            .replace('；','，'))
def teacher():
    text={};usage=Counter()
    for g in SPECS:
        r=load(GATE/(g+'.json'))
        assert r['model']==r['returned']=='deepseek-v4.1-flash-1214' and r['prompt']==prompt(g)
        obj=json.loads(r['answer'])
        usage.update(r['usage'])
        assert set(obj)=={'reverse','repair','notes'} and all(len(items)==2 for items in obj.values())
        for k,z in enumerate(['reverse','repair']):
            obj[z]=[clean(t) for t in obj[z]]
            for t in obj[z]:
                assert sorted(re.findall(r'{\w+}',t))==sorted(re.findall(r'{\w+}',SPECS[g][k])),(g,z,t)
                assert all(f is None or f.isalpha() and not fmt and not conv for _,f,fmt,conv in Formatter().parse(t))
        text[g]=obj
    return text,dict(usage)

def generate(p,row,j,templates):
    g=p['group']
    assert check_numbers(g,row)==(p['good'],p['bad'])
    mode='reverse' if j%2==0 else 'repair'
    variant=(j//2)%2
    delta=1 if j<4 else -1
    edit='减少1元' if delta==1 else '增加1元'
    stem=p['stem'];sol=p['solution'];ans=p['answer']
    if g=='count':
        a,b,x,y,n,t,_=row
        w=t+delta
        assert (w-b*n)%(a-b) and n==x+y and a*x+b*y==t
        calc=f'总件数为{x}+{y}={n}，总金额为{a}×{x}+{b}×{y}={t}元。'
        bad=f'设第一种买X件，由{a}X+{b}({n}−X)={w}，得X={F(w-b*n,a-b)}，不是整数。'
        fix=f'总金额{edit}后为{t}元。'
        sol=sol.split('验算：')[0]
        verify=f'{x}+{y}={n}，{a}×{x}+{b}×{y}={t}，两种件数均为正整数。'
        if mode=='repair':
            ans=f'第一种{x}件，第二种{y}件。'
            sol=f'由{a}X+{b}({n}−X)={t}，解得X={x}，第二种有{n}−{x}={y}件。'
    elif g=='price':
        a,b,c,d,x,y,s,t,_=row
        w=t+delta
        z=a*d-b*c
        assert z>b and (d*s-b*w)%z and s==a*x+b*y and t==c*x+d*y
        calc=f'两笔金额依次为{a}×{x}+{b}×{y}={s}元、{c}×{x}+{d}×{y}={t}元。'
        bad=f'设两单价为X、Y元，由{a}X+{b}Y={s}和{c}X+{d}Y={w}得{z}X={d*s-b*w}，X={F(d*s-b*w,z)}，不符合整数条件。'
        fix=f'第二笔{edit}后是{t}元。'
        sol=sol.split('验算：')[0]
        verify=f'{a}×{x}+{b}×{y}={s}，{c}×{x}+{d}×{y}={t}，两笔金额都吻合。'
        if mode=='repair':ans=f'两种单价分别为{x}元、{y}元。'
    elif g=='balls':
        a,b,P,Q,r,s=row
        n=a+b
        u,v=re.findall(r'个(.)球',stem)[:2]
        assert F(P,Q)==F(2*a*b,n*(n-1)) and F(r,s)==F(2*a*b,n*n)
        calc=f'两种顺序合计{a}×{b}+{b}×{a}={2*a*b}种，异色概率为{2*a*b}/({n}×{n-1})={P}/{Q}。'
        bad=f'原计算把第二次可选的球数仍当成{n}，即按放回抽取计算。'
        fix=f'第一球取出后剩{n-1}个球。'
        sol=f'按抽出颜色的先后次序，异色概率为({a}/{n})×({b}/{n-1})+({b}/{n})×({a}/{n-1})={P}/{Q}。'
        verify=f'同色概率为({a}×{a-1}+{b}×{b-1})/({n}×{n-1})={F(Q-P,Q)}，与{P}/{Q}之和为1。'
    elif g=='axis':
        h,k,L,R,m,M,w=row
        d=R-L;f=f'y={k}−(x−{h})²'
        assert L+d==R<h<w and k-(L-h)**2==m<M==k-(R-h)**2
        calc=f'由顶点式得{f}，右端点为{L}+{d}={R}，小于{h}。'
        bad=f'对称轴是直线x={h}，{L}<{h}<{w}，原区间跨轴且长度为{w-L}，并非{d}。'
        fix=f'右端点改为{L}+{d}={R}，区间为[{L},{R}]。'
        verify=f'{R}−{L}={d}，{R}<{h}。右端函数值为{k}−({R}−{h})²={M}，大于左端的{m}。'
    elif g=='mean':
        a,b,c,d,_=row
        w=d+delta
        assert w>=c and a+2*b+c+d==5*b and d>c>b>a
        calc=f'总和为{a}+{b}+{b}+{c}+{d}={5*b}，平均数是{5*b}÷5={b}。'
        bad=f'原中位数是{b}，平均数是{5*b+delta}/5，两者不同。'
        fix=f'新末项必须大于{c}，所以中位数与唯一众数都是{b}，均值也须为{b}。'
        verify=f'({a}+{b}+{b}+{c}+{d})÷5={b}，且{d}>{c}。'
        if mode=='repair':ans=f'末项改为{d}，三个统计量都为{b}。'
    else:
        a,b,c,x,w=row
        assert a*c==x*(a+b) and b*c==w*(a+b) and x!=w
        calc=f'由平行线得相似比AD/AB=DE/BC，所以BC={x}×{a+b}÷{a}={c}。'
        bad=f'与DE/BC对应的是AD/AB，原解误用DB/AB，因而算成{b}×{c}÷{a+b}={w}。'
        fix='改用从顶点A起算的对应边。'
        verify=f'DE×AB={x}×{a+b}={x*(a+b)}，BC×AD={c}×{a}={a*c}，两积相等，且DE<BC。'
    ctx=locals().copy()
    ctx['bad']=p['bad']
    q=templates[g][mode][variant].format_map(ctx)
    if mode=='reverse':
        out=f'【反推】{calc}\n【题目】\n{stem}\n【解析】{sol}\n【验算】{verify}\n【答案】{ans}'
    else:
        out=f'【判断】错误。{bad}\n【修正】{fix}{sol}\n【验算】{verify}\n【答案】{ans}'
    assert not re.search(r'[{}]|原型|占位符|替换为调整',q+out)
    return dict(mode=mode,variant=variant,query=q,answer=out)

def make(original):
    templates,usage=teacher()
    pairs=read(OLD/'pairs.jsonl')
    configs=[a for a in read(OLD/'audit.jsonl') if a['used']]
    new=copy.deepcopy(original)
    changes=[]
    for i,r in enumerate(new):
        if r['task']!='contrast':continue
        idx=len(changes)
        p=pairs[idx];cfg=configs[idx]
        assert p['id']==r['parent'] and (p['group'],p['index'])==(cfg['group'],cfg['index'])
        obj=generate(p,cfg['verified'],idx%8,templates)
        q,ans=obj['query'],obj['answer']
        old_id=r['id']
        r.update(id=p['id'].replace('v17-','v18-')+'-'+obj['mode'],task=obj['mode'],source='teacher_v018',provenance='v017_verified_parameters_and_v018_teacher')
        r['messages'][1]['content']=q
        r['messages'][2]['content']=ans
        changes.append(dict(position=i+1,old=old_id,new=r['id'],group=p['group'],values=cfg['verified'],**obj))
    assert Counter(c['mode'] for c in changes)=={'reverse':24,'repair':24}
    assert len({c['query'] for c in changes})==48
    assert len({(c['group'],c['mode'],c['variant']) for c in changes})==24
    return new,changes,usage
if __name__=='__main__':
    from experiment_v017 import TRAIN
    a,b,c=make(read(TRAIN))
    print(len(a),len(b),c)
    for i in (1,10,17,25,34,41): print(b[i]['query'],b[i]['answer'])
