"""Construct, solve and check deliberately paired feasible and broken math questions."""
from fractions import Fraction as Q
from collections import Counter
from statistics import median,multimode
from itertools import permutations,product
import json,random
from import_v013 import sha,read,dump,put
from experiment_v014 import OUT,ROOT,GROUPS,SYS
from check_v005 import check_tokens
D=ROOT/'data'
OLD=D/'v013'
TRAIN=D/'train/hunan_v014.jsonl'
VALID=D/'validation/hunan_v014.jsonl'
def bank():
    items=[]
    for i in range(8):
        def add(kind,source,brief,stem,answer,work,verify,fault,reason,params,form='解答题'):
            items.append(dict(id=f'v14-{kind}-{i+1}',kind=kind,source_id=source,brief=brief,stem=stem,
                answer=answer,work=work,verify=verify,fault=fault,reason=reason,params=params,form=form))
        # Two transactions. First plan integer prices, then construct independent totals.
        a,b=[(3,7),(6,4),(5,8),(7,2),(8,5),(4,9),(9,6),(5,3)][i]
        goods=['花盆','书签','收纳盒','果汁','挂件','毛巾','文创徽章','纸袋'][i]
        u=1+i%3
        s=u*a+b
        t=(u+2)*a+b
        assert (t-s)//2==a and s-u*a==b and (t+1-s)%2==1
        add('buy','HG2023-18',f'用两次购买甲乙两款{goods}的记录反求不同的正整数单价，乙的数量两次相同。',
            f'甲乙两款{goods}单价均为正整数。买甲{u}件和乙1件付{s}元，买甲{u+2}件和乙1件付{t}元。两款单价各多少元？',
            f'甲{a}元，乙{b}元。',f'第二次比第一次多买2件甲，多付{t}−{s}={2*a}元，故甲每件{2*a}÷2={a}元，乙每件{s}−{u}×{a}={b}元。',
            f'{u}×{a}+{b}={s}，{u+2}×{a}+{b}={t}，两价均为正整数且不同。',
            f'把第二次总价改为{t+1}元，其余数据不变。有人认为单价仍能同时为正整数。',
            f'相减得2倍甲价为{t+1-s}元，奇数除以2不是整数。仅把第二次总价减少1元至{t}元。',[a,b,u,s,t])
        # Capacity and integral feasibility.
        a,b=[(4,3),(2,7),(5,4),(3,6),(6,7),(8,5),(4,7),(7,5)][i]
        small=12+2*i; large=small+10; n=a+b; c=large*a+small*b
        assert [(x,n-x) for x in range(1,n) if large*x+small*(n-x)==c]==[(a,b)]
        assert not any(large*x+small*(n-x)==c+3 for x in range(n+1))
        add('bus','HG2021-22',f'设计共租{n}辆两种客车的满座问题，按总人数求各自数量，两种车都要用。',
            f'研学租车，甲车每辆载{large}人，乙车每辆载{small}人，共租{n}辆，恰好满载{c}人。两种各租几辆？',
            f'甲{a}辆，乙{b}辆。',f'全用乙车可坐{small*n}人，每换成一辆甲车多坐10人。故甲有({c}−{small*n})÷10={a}辆，乙有{n}−{a}={b}辆。',
            f'{a}+{b}={n}，{large}×{a}+{small}×{b}={c}，两数量均为正整数。',
            f'若满载人数改为{c+3}人，有人把求出的甲车数向下取整，说依然恰好满座。',
            f'比全用乙车多{c+3-small*n}人，不是10的倍数，取整会导致座位数与人数不等。把人数减3至{c}。',[a,b,small,n,c])
        # Statistics: the repeated pair must not straddle the median.
        m=[12,25,34,48,61,70,82,90][i]
        n=5 if i%2==0 else 7
        data=[m-3,m-3,m,m+1,m+3] if n==5 else [m-4,m-2,m-1,m,m+2,m+4,m+4]
        d=data[0] if n==5 else data[-1]
        random.Random(2023+i).shuffle(data)
        assert median(data)==m and multimode(data)==[d] and m!=d
        ordered='、'.join(map(str,sorted(data)))
        add('stats',['CS2016-10','XY2022-18','HG2023-13'][i%3],f'给出{n}名学生的阅读时长，算中位数和唯一众数，二者须不同。数据中包含{m}分钟。',
            '某班抽取的学生周末阅读时长（分钟）为'+'、'.join(map(str,data))+'。求中位数和众数。',
            f'中位数{m}分钟，众数{d}分钟。',f'排序为{ordered}。第{n//2+1}项为{m}，只有{d}出现两次。',
            f'{m}左右各有{n//2}项，{d}频数为2且其余各为1，{m}≠{d}。',
            f'有人因为{d}出现最多，就断定中位数也是{d}。',f'把频数最高的数当成了排序后的中间项。中位数应取第{n//2+1}项。',data)
        r,b=[(2,3),(4,2),(3,5),(5,2),(3,6),(6,4),(5,4),(7,3)][i]
        n=r+b
        col='黑'*r+'白'*b
        diff=i%2==0
        want='异色' if diff else '同色'
        good=r*b*2 if diff else r*(r-1)+b*(b-1)
        den=n*(n-1); q=Q(good,den)
        assert sum((col[x]!=col[y])==diff for x,y in permutations(range(n),2))==good
        a=f'{r}×{b}+{b}×{r}' if diff else f'{r}×{r-1}+{b}×{b-1}'
        add('draw','WH2019-03',f'用{n}个两色球设计一道连续两次不放回抽球题，两色均至少2个且数量不等，求{want}概率。',
            f'袋中有{r}个黑球、{b}个白球，除颜色外都相同。随机连续取两个球，不放回。求两球{want}的概率。',
            str(q),f'按次序共有{n}×{n-1}={den}种等可能结果。按第一个球的颜色分类，{want}共{a}={good}种，概率为{good}/{den}={q}。',
            f'另一事件有{den-good}种，{q}+{1-q}=1。',
            f'小明认为第二次仍有{n}个球可选，因此总数为{n*n}。',f'误用放回模型。第一次取出的球不能再次抽到，第二次只有{n-1}种。',[r,b,diff])
        r,b,u,v=[(2,2,3,1),(1,2,2,1),(3,2,3,3),(1,3,2,3),(4,1,1,1),(3,2,2,5),(2,4,2,2),(2,1,3,2)][i]
        diff=i%2==0
        den=(r+b)*(u+v)
        x,y=(r*v,b*u) if diff else (r*u,b*v)
        q=Q(x+y,den)
        assert sum((j!=k)==diff for j,k in product('红'*r+'白'*b,'红'*u+'白'*v))==x+y
        assert (q==Q(1,2))==diff
        tag='恰有一红' if diff else '同色'
        pairs=f'甲红乙白有{r}×{v}={x}种，甲白乙红有{b}×{u}={y}种' if diff else f'两红有{r}×{u}={x}种，两白有{b}×{v}={y}种'
        add('bags','WH2020-03',f'设计两袋各取一球的题，甲袋共{r+b}个球，乙袋共{u+v}个球，求{tag}的概率。'+('让结果等于一半。' if diff else '结果不能是一半。'),
            f'甲袋有{r}红{b}白，乙袋有{u}红{v}白，各球除颜色外完全相同。两袋各独立随机摸出一个球，求{tag}的概率。',
            str(q),f'共有{r+b}×{u+v}={den}种等可能组合。{pairs}，所以概率为({x}+{y})/{den}={q}。',
            f'有利组合数{q}×{den}={x+y}，与分类计数一致。',
            f'解答只计算了{pairs.split("，")[0]}，得到概率{Q(x,den)}。',f'少算了另一种符合条件的情形。{pairs.split("，")[1]}，两类互斥，应把分子相加。',[r,b,u,v,diff])
        k=i%3+1; h=i+2; c=k*h
        assert -k*h+c==0 and min(c,h)>0
        add('line',['CS2015-09','CS2016-26'][i%2],f'命制一次函数填空题，斜率为−{k}，两个截距均为正整数，求与两轴的交点。',
            f'直线y=−{k}x+{c}与x轴、y轴的交点坐标依次为____和____。',
            f'({h},0)，(0,{c})。',f'令y=0，得{k}x={c}，故x={h}。令x=0，得y={c}。',
            f'−{k}×{h}+{c}=0，−{k}×0+{c}={c}，两截距均为正整数。',
            f'有同学写出横截距为−{h}，纵截距为{c}。',f'移项符号错误，代入x=−{h}得到y={2*c}，不在x轴上。',[k,h,c],'填空题')
        h=3+i; w=4+i%3; left=i%2==0
        a,b=(h-3,h-1) if left else (h+1,h+3)
        t=b if left else a; other=a if left else b
        val=w*w-1
        assert 0<=a<b and max((w*w-(x-h)**2,x) for x in range(a,b+1))==(val,t)
        add('arc',['XY2021-14','XY2022-14'][i%2],f'以水柱高度为背景，用顶点式给出开口向下的抛物线，对称轴为x={h}。求对称轴及轴'+('左' if left else '右')+'侧闭区间上的最大高度，区间不含顶点。',
            f'某水柱在观测段内的高度y（米）与水平位置x（米）满足y={w*w}−(x−{h})²，{a}≤x≤{b}。（1）写出对称轴。（2）求该段最大高度和对应位置。',
            f'（1）x={h}。（2）最大高度{val}米，此时x={t}。',f'由顶点式可知对称轴为x={h}。区间在轴'+('左侧，函数递增。' if left else '右侧，函数递减。')+f'距轴最近的是x={t}，故最大值为{w*w}−1²={val}。',
            f'另一端x={other}时高度为{w*w}−3²={w*w-9}，低于{val}。顶点不在区间内。',
            f'小明说开口向下，直接取x={h}处高度{w*w}米。',f'漏检定义范围，x={h}不在[{a},{b}]内。',[h,w,a,b,t])
        c=4+i; v=c+4+i%3; top=2*v-c; k=2+i%3
        best=k*(v-c)**2
        assert max(((x-c)*k*(top-x),x) for x in range(c,top+1))==(best,v)
        add('profit','HG2020-24',f'某商品成本{c}元，日销量随售价每增加1元减少{k}件，设计整数定价题，要求列式、配方并求最大日利润。',
            f'商品每件进价{c}元，售价x元时日销量为{k}({top}−x)件。x取{c}至{top}之间的整数，含两端。（1）写出日利润P与x的关系式。（2）求最优售价和最大日利润。',
            f'（1）P={k}(x−{c})({top}−x)。（2）售价{v}元，最大日利润{best}元。',
            f'日利润等于单件利润乘以销量。令z=x−{v}，则P={k}({v-c}+z)({v-c}−z)={best}−{k}(x−{v})²。因{v}在范围内且为整数，故此时取最大值。',
            f'销量为{k*(top-v)}件，单件利润为{v-c}元，{k*(top-v)}×{v-c}={best}元。',
            f'有人把P写成{k}x({top}−x)，再对这个式子配方。',f'用销售额代替利润，漏减每件{c}元的进价。',[c,v,top,k])
    return items

def tasks(items):
    rows=[]
    for b in items:
        i=int(b['id'].split('-')[-1])-1
        st,ans,sol,v=[b[f] for f in ('stem','answer','work','verify')]
        desc=b['brief']
        if b['kind']=='line':desc+=f'纵截距取{b["params"][2]}。'
        if b['kind']=='bus':desc+=f'乙车限载{b["params"][2]}人。'
        if b['kind']=='draw':desc+=f'其中有{b["params"][0]}个黑球。'
        def row(task,prompt,out):
            rows.append(dict(id=b['id']+'-'+task,parent=b['id'],family_id=b['source_id'],kind=b['kind'],
                task=task,source_id=b['source_id'],split='train',provenance='synthetic_variant',
                messages=[dict(role=k,content=s) for k,s in zip(('system','user','assistant'),(SYS,prompt,out))]))
        full='【题目】\n'+st+'\n【答案】\n'+ans+'\n【解析】\n'+sol+'\n【验算】\n'+v
        row('compose',['请自选数据命题，附答案、初中解法并检查结果。','请命制一道中考数学题，给出完整题目、答案、推导和复核。','设计试题并解答，确保数据符合所有要求。','请编题并给出解答，最后用原条件验算。'][i%4]+desc,full)
        if i%2:
            row('stem','只写一道完整试题的题干，不给答案或解题提示。'+desc,st)
        else:
            row('reverse','请从目标答案反推试题，题干中不泄露待求结果，附解法和检验。'+b['brief']+'目标答案为'+ans,full)
        row('repair','审查以下说法，指出具体的错误，必要时只修改出错的条件或步骤，给出修正和复算。\n'+st+'\n'+b['fault'],
            '【判断】错误。\n【错误】'+b['reason']+'\n【修正】'+ans+'\n【复算】'+sol+v)
        if i in [1,2,4,7]:
            row('audit','核查题意、解法和结论。给出判断和检验依据。\n'+st+'\n所给解答：'+sol+ans,'【判断】正确。\n【依据】'+v)
        else:
            row('solve','独立解答并代回核对。\n'+st,'【答案】'+ans+'\n【解析】'+sol+'\n【验算】'+v)
    return rows
def replay():
    old=read(D/'train/hunan_v012.jsonl')
    parents='f1-b6 f1-b12 f1-b16 f2-b3 f2-b7 f3-a f3-e f4-a f4-b f5-a f6-1 f6-3 f7-2 f8-1 f8-2 f9-2'.split()
    out=[r for r in old if r['parent'] in parents and r['task'] in ('compose','solve','reverse','stem','repair','audit')]
    assert len(out)==96
    extra='CS2015-23 CS2016-23 CS2017-24 WH2019-07 WH2021-22 WH2023-24 XY2019-25 XY2022-25 HG2022-21 HG2023-21 WH2020-06 WH2021-06 CS2015-13 WH2019-12 WH2022-12 HG2021-11'.split()
    out.extend(r for r in read(OLD/'new_tasks.jsonl') if r['task']=='compose' and r['parent'] in extra)
    assert len(out)==112
    return out
def build():
    meta=json.loads((OLD/'manifest.json').read_text('utf8'))
    assert sha(OLD/'raw.jsonl')==meta['raw_sha']
    assert sha(D/'train/hunan_v012.jsonl')==meta['previous_sha']
    assert sha(D/'validation/hunan_v013.jsonl')==meta['validation_sha']
    assert sha(D/'train/hunan_v013.jsonl')==meta['train_sha']
    items=bank()
    assert len({b['stem'] for b in items})==64
    reserve={x['id']:x for x in read(OLD/'index.jsonl') if x['use']=='reserve'}
    for b in items:
        s=reserve[b['source_id']]
        b.update(source=s['source'],line=s['line'])
        assert s['paper'] not in ['CS2018','HG2024']
    new=tasks(items)
    old=replay()
    train=sorted(new+old,key=lambda r:r['id'])
    valid=read(D/'validation/hunan_v013.jsonl')
    assert len(train)==368 and len(valid)==40
    assert len({r['id'] for r in train+valid})==408
    assert {r['parent'] for r in train}.isdisjoint(r['parent'] for r in valid)
    assert {r['family_id'] for r in train}.isdisjoint(r['family_id'] for r in valid)
    prompts=[r['messages'][1]['content'] for r in train+valid]
    assert len(set(prompts))==408,[p for p,n in Counter(prompts).items() if n>1]
    assert not set(prompts)&set(sum(GROUPS.values(),[]))
    check_tokens(train,valid)
    put(OUT/'bank.jsonl',dump(items))
    put(OUT/'new_tasks.jsonl',dump(new))
    put(TRAIN,dump(train))
    put(VALID,(D/'validation/hunan_v013.jsonl').read_text('utf8'))
    m=dict(train=len(train),validation=40,train_sha=sha(TRAIN),validation_sha=sha(VALID),new_sha=sha(OUT/'new.json'),
           raw_sha=meta['raw_sha'],bank_sha=sha(OUT/'bank.jsonl'),tasks=Counter(r['task'] for r in train),
           sources=Counter(b['source_id'] for b in items),parents=len({r['parent'] for r in train}),replay=len(old),added=len(new))
    put(OUT/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2))
    print(m)
if __name__=='__main__':build()
