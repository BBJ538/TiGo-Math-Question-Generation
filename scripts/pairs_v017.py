"""Exact-arithmetic supervision for the six teacher-generated families."""
import json,re,random
from fractions import Fraction as F
from collections import Counter
from teacher_v017 import OUT,PROMPTS,prompt
from wording_v017 import prompt as wording
from data_v004 import SYS
def response(g,req):
    obj=json.loads((OUT/(g+'.json')).read_text('utf8'))
    assert obj['prompt']==req and obj['returned']==obj['model']=='deepseek-v4.1-flash-1214'
    return json.loads(obj['answer']),obj['usage']

def canonical(g,row):
    assert all(type(v)==int and abs(v)<10000 for v in row)
    if g=='count':
        a,b,x,y,n,t,w=row
        if not (a-b>=3 and min(a,b,x,y)>=2 and max(a,b,x,y)<=30 and x!=y):return
        n=x+y;t=a*x+b*y
        assert F(t-b*n,a-b)==x and (t+1-b*n)%(a-b)
        return [a,b,x,y,n,t,t+1]
    if g=='price':
        a,b,c,d,x,y,s,t,w=row
        z=a*d-b*c
        if not (min(a,b,c,d)>0 and max(a,b,c,d)<=6 and z>b and 2<=min(x,y)<max(x,y)<=15):return
        s=a*x+b*y;t=c*x+d*y
        assert s*d-b*t==z*x and a*t-c*s==z*y and (s*d-b*(t+1))%z
        return [a,b,c,d,x,y,s,t,t+1]
    if g=='balls':
        a,b,*_=row
        if not 3<=min(a,b)<max(a,b)<=16:return
        n=a+b
        p=F(2*a*b,n*(n-1));r=F(2*a*b,n*n)
        assert p==1-F(a*(a-1)+b*(b-1),n*(n-1)) and 0<r<p<1
        return [a,b,p.numerator,p.denominator,r.numerator,r.denominator]
    if g=='axis':
        h,k,L,R,m,M,w=row
        if not (2<=h<=12 and 5<=k<=40 and 0<=L<=R-2 and R<h):return
        vals=[k-(z-h)**2 for z in range(L,R+1)]
        assert vals[0]==min(vals)<max(vals)==vals[-1]
        return [h,k,L,R,vals[0],vals[-1],h+1]
    if g=='mean':
        a,b,c,d,w=row
        if not (1<=a<=b-3 and b<35):return
        if not b<c<3*b-a-c:c=b+1
        d=3*b-a-c
        if d>35:return
        assert a<b<c<d and a+b+b+c+d==5*b
        return [a,b,c,d,d+1]
    a,b,c,x,w=row
    if not (2<=min(a,b)<max(a,b)<=12 and 8<=c<=40 and a*c%(a+b)==0):return
    x=a*c//(a+b)
    assert F(x,c)==F(a,a+b) and x!=c-x
    return [a,b,c,x,c-x]

def make(g,row,tpl,u,v):
    fmt=lambda **kw:tpl.format(u=u,v=v,**kw)
    if g=='count':
        a,b,x,y,n,t,w=row
        stem=fmt(a=a,b=b,n=n,t=t)
        design=f'用{u}和{v}编购物应用题，单价分别是{a}元、{b}元，给出总件数和总金额，求各自数量，要求是不同的正整数。'
        ans=f'{u}{x}件，{v}{y}件。'
        why=f'设买了{u} X件，则{v}为({n}−X)件。由{a}X+{b}({n}−X)={t}，得X=({t}−{b}×{n})÷{a-b}={x}，另一种为{n}−{x}={y}件。验算：{x}+{y}={n}，{a}×{x}+{b}×{y}={t}。'
        ask=f'单价分别是{a}元和{b}元，共买{n}件。哪一个总金额能使两种商品的数量都是不同的正整数？'
        yes,no=f'{t}元',f'{w}元'
        check=f'第一种件数应为(总金额−{b}×{n})÷{a-b}。用{w}元算得{F(w-b*n,a-b)}，不是整数。用{t}元得到{x}件和{y}件，{a}×{x}+{b}×{y}={t}。'
    elif g=='price':
        a,b,c,d,x,y,s,t,w=row
        z=a*d-b*c
        stem=fmt(a=a,b=b,c=c,d=d,s=s,t=t)
        design=f'用{u}、{v}编两次购物求单价的方程组应用题。第一次分别买{a}件和{b}件，第二次分别买{c}件和{d}件。自定两笔金额，单价为不同正整数元。'
        ans=f'{u}每件{x}元，{v}每件{y}元。'
        why=f'设两种单价为X、Y元。由{a}X+{b}Y={s}，{c}X+{d}Y={t}，消去Y得{z}X={z*x}，故X={x}，代回得Y={y}。验算：{a}×{x}+{b}×{y}={s}，{c}×{x}+{d}×{y}={t}。'
        ask=f'两种商品单价固定，先分别买{a}件、{b}件共{s}元，再分别买{c}件、{d}件。第二次金额选哪个能使两种单价都是不同的正整数元？'
        yes,no=f'{t}元',f'{w}元'
        check=f'第二笔为{w}元时，消元得第一种单价为({d}×{s}−{b}×{w})÷{z}={F(d*s-b*w,z)}元，不合要求。第二笔为{t}元时，{why}'
    elif g=='balls':
        a,b,p,q,r,s=row;n=a+b
        stem=fmt(a=a,b=b)
        design=f'设计一道{u}球与{v}球不放回抽两球的概率填空题，总数为{n}，两色数量不同且各至少3个，求异色概率，留一个空。'
        ans=f'{p}/{q}'
        why=f'共{n}个球，按顺序不放回抽取有{n}×{n-1}={n*(n-1)}种等可能结果。两种颜色顺序各有{a}×{b}种，异色概率为{2*a*b}/{n*(n-1)}={p}/{q}。'
        ask=f'从{a}个{u}球和{b}个{v}球中随机不放回取两球，哪一项是异色概率？'
        yes,no=ans,f'{r}/{s}'
        check=why+f'另一结果{no}用的是放回抽取的分母{n}²。'
    elif g=='axis':
        h,k,L,R,m,M,w=row;f=f'y={k}−(x−{h})²'
        stem=fmt(f=f,L=L,R=R)
        design=f'设计一道开口向下的二次函数题，顶点为({h},{k})。给出一个长度为{R-L}且完全在对称轴左边的闭区间。先求对称轴，再求区间最小值及对应的x。'
        ans=f'对称轴为直线x={h}。x={L}时最小值为{m}。'
        why=f'由顶点式得对称轴为直线x={h}。因{R}<{h}，函数在[{L},{R}]上随x增大而增大，最小值在左端点取得，为{k}−({L}−{h})²={m}。'
        ask=f'函数{f}的图象上，哪个自变量区间严格位于对称轴左侧？求该区间的最小值。'
        yes,no=f'[{L},{R}]',f'[{L},{w}]'
        check=why+f'另一段含有轴上的点，因{L}<{h}<{w}。'
    elif g=='mean':
        a,b,c,d,w=row
        stem=fmt(a=a,b=b,c=c)
        design=f'设计一道统计题，五个数据中最小值为{a}，平均数和唯一众数都是{b}，把最大值记为x，求x和中位数。'
        ans=f'x={d}，中位数为{b}。'
        why=f'由平均数得x=5×{b}−({a}+{b}+{b}+{c})={d}。从小到大为{a}，{b}，{b}，{c}，{d}，第三项为{b}，只有{b}出现两次。'
        ask=f'数据{a}，{b}，{b}，{c}，x，哪个x能让平均数、中位数、唯一众数相等？'
        yes,no=str(d),str(w)
        check=f'两个候选均大于{c}，众数和中位数均为{b}。'+why+f'选{w}则平均数为{F(5*b+1,5)}。'
    elif g=='sim':
        a,b,c,x,w=row
        stem=fmt(a=a,b=b,c=c)
        design=f'编一道平行线截三角形的两问解答题，D、E分别在AB、AC上，DE∥BC，AB={a+b}，BC={c}。自定AD、DB的正整数长度，先证相似再求DE，要求DE为整数。'
        ans=f'△ADE∽△ABC，DE={x}。'
        why=f'由DE∥BC，得∠ADE=∠ABC，∠AED=∠ACB，故△ADE∽△ABC。AB={a}+{b}={a+b}，DE/BC=AD/AB，所以DE={c}×{a}/{a+b}={x}。'
        ask=f'在△ABC中，D、E分别在边AB、AC上，DE∥BC，AD={a}，DB={b}，BC={c}。哪个DE值正确？'
        yes,no=str(x),str(w)
        check=why+f'若误用DB/AB才会得到{w}。'
    return dict(stem=stem,design=design,answer=ans,solution=why,ask=ask,good=yes,bad=no,check=check)

def build_pairs():
    trace=[];pairs=[];usage=Counter()
    for g in PROMPTS:
        res,cost=response(g,prompt(g));usage.update(cost)
        texts,cost=response('text_'+g,wording(g));usage.update(cost)
        assert len(res['rows'])==12 and len(texts)==4
        selected=set()
        for i,row in enumerate(res['rows'],1):
            clean=canonical(g,row)
            rec=dict(group=g,index=i,raw=row,verified=clean,status='reject' if not clean else 'exact' if row==clean else 'repair',used=False)
            trace.append(rec)
            if not clean or len(selected)>=8 or tuple(clean) in selected:continue
            j=len(selected);selected.add(tuple(clean))
            rec['used']=True
            u,v=res['names'][j%4] if res['names'] else ('','')
            t=texts[(j+j//4)%4]
            t=t.replace('若干件','多少件').replace('开口向上','开口向下').replace('如图，','').replace('；','，')
            t=t.replace('在两个固定单价的商品种类{u}和{v}中','某店出售{u}和{v}').replace('某购物情形中','某店中')
            t=t.replace('问两球颜色不同的概率是多少，','则两球颜色不同的概率为').replace('求取到的两球异色的概率，','则两球异色的概率为').replace('求两球异色的概率，','则两球异色的概率为')
            item=make(g,clean,t,u,v)
            assert item['good']!=item['bad'] and not re.search('[{}]|开口向上|如图|答案|解析|提示',item['stem'])
            pairs.append(dict(id=f'v17-{g}-{i:02}',group=g,index=i,template=(j+j//4)%4+1,**item))
        assert len(selected)==8,(g,len(selected))
    assert len(set(item['stem'] for item in pairs))==48
    return trace,pairs,dict(usage)

def materialize(pairs):
    items=[]
    rng=random.Random(2023)
    for base in range(0,48,8):
        order=[0,1]*4;rng.shuffle(order)
        for j,p in enumerate(pairs[base:base+8]):
            def add(task,query,answer):
                items.append(dict(id=p['id']+'-'+task,parent=p['id'],family_id=p['id'],task=task,split='train',topic=p['group'],source='teacher_v017',provenance='teacher_local_checked',difficulty=3,messages=[dict(role=r,content=s) for r,s in zip(['system','user','assistant'],[SYS,query,answer])]))
            add('stem',['只写完整题干，不要解答或提示。','只出题，不附答案、解析或来源。','只输出题目。','请只给题干。'][j%4]+p['design'],p['stem'])
            add('compose',p['design']+'请给出完整题目、推导和答案。','【题目】\n'+p['stem']+'\n【解析】\n'+p['solution']+'\n【答案】\n'+p['answer'])
            opts=[p['good'],p['bad']];idx=order[j]
            if idx:opts.reverse()
            p['correct']='甲乙'[idx]
            add('contrast',p['ask']+f'\n甲：{opts[0]}。乙：{opts[1]}。请选择并说明依据，指出另一项的问题。',f"【判断】选{p['correct']}。\n【依据】{p['check']}")
    assert len(set(r['messages'][1]['content'] for r in items))==144
    return items
if __name__=='__main__':
    trace,pairs,usage=build_pairs()
    items=materialize(pairs)
    print(Counter((r['group'],r['status']) for r in trace),Counter(r['status'] for r in trace if r['used']),usage,len(items))
