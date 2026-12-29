"""Closed finite design space with constructive solvers, independent arithmetic checks.
The common request affects design acceptance only, except in B (Python design)."""
from fractions import Fraction as F
import statistics,itertools,random
from collections import Counter

SIM=['求DE','求BC','求AD','求面积比','求小面积']
RECT=['周长','长宽差','长边靠墙','长为宽的两倍加常数','长为宽的三倍加常数']
BALL=['放回同色','不放回异色','不放回同色','缺项和中位数','缺项和唯一众数']
def fields(t,g):
    f=t['f']
    if g=='C':
        opt=[
        dict(题型=['上开水平弦','下开水平弦','上开斜弦','下开斜弦'],左端横坐标=[-4,-2,1,3],半跨度=[2,3,4],二次项绝对值=[1,2],左端纵坐标=[1,3,5]),
        dict(题型=SIM,小段=[2,3,4,5],余段=[2,4,5,7],比例倍数=[2,3,5]),
        dict(题型=RECT,宽=[3,4,5,7],增量=[1,3,5],场地=['花圃','球场','菜地']),
        dict(题型=BALL,第一参数=[2,4,6,8],第二参数=[3,5,7,9]),
        dict(题型=['上开递增直线','上开递减直线','下开递增直线','下开递减直线'],左交点横坐标=[-4,-2,1,3],右交点横坐标=[2,4,5,7],斜率绝对值=[1,2,3],截距=[1,3,6])][f]
    else:
        opt=[
        dict(抛物线方向=['开口向上','开口向下'],弦端点纵坐标关系=['相等','左高右低','左低右高'],横坐标位置=['均正','异号','均负'],定点给法=['给坐标','给横坐标求纵坐标']),
        dict(第二问=SIM,相似比来源=['AD和DB','AD和AB','DE和BC','AE和EC'],补充量=['BC','DE','AB','大三角形面积','无']),
        dict(已知量=['周长','三边和且长边靠墙','长减去宽的倍数为正整数'],长减去宽的几倍=['1','2','3'],额外限制=['长大于宽','长大于宽的两倍'],情境=['花圃','运动场','菜园']),
        dict(数据模型=['两色球','五数缺一给均值'],抽样关系=['独立放回','不放回','不抽球'],目标=['同色','异色','中位数','唯一众数'],给数方式=['直接给数','用总数与差还原球数或打乱统计数据']),
        dict(差函数二次项=['正开口向上','负开口向下'],一次函数变化=['正斜率','负斜率'],交点横坐标关系=['均正','均负','异号'],二次函数给法=['一般式','顶点式'])][f]
    return opt
def req(ok,why):
    if not ok:raise ValueError(why)
def fmt(a,b,c):
    s=''
    for v,u in [(a,'x²'),(b,'x'),(c,'')]:
        if v:
            s+=('−' if v<0 else '+' if s else '')+('' if u and abs(v)==1 else str(abs(v)))+u
    return s or '0'
def finish(stem,sol,ans,sig,**cert):
    return dict(stem=stem,solution=sol,answer=ans,structure=sig,certificate=cert)
def build(t,g,p):
    f,k,i=t['f'],t['k'],int(t['id'])
    rng=random.Random(19000+i)
    j=i%2
    b=g=='B';c=g=='C'
    if f==0:
        if b:
            a=(-1 if k==0 else 1 if k==1 else 1-2*j)
            m=0 if k==2 else 1 if k==3 else j
            d=2+i%3;l=(1+j if k==4 else -d);y=i+1;implicit=False
        elif c:
            h=p['题型'];a=(1 if h.startswith('上') else -1)*p['二次项绝对值']
            m=int('斜' in h);d=p['半跨度'];l=p['左端横坐标'];y=p['左端纵坐标'];implicit=False
        else:
            a=(1 if p['抛物线方向']=='开口向上' else -1)*rng.choice([1,2])
            m={'相等':0,'左高右低':-1,'左低右高':1}[p['弦端点纵坐标关系']]
            d=rng.randint(2,4);l={'均正':rng.randint(1,4),'均负':-2*d-2,'异号':-d}[p['横坐标位置']]
            y=rng.randint(2,12);implicit=p['定点给法']!='给坐标'
        req([a<0,a>0,m==0,m!=0,l>0][k],'抛物线方向、弦的方向或定点位置与指定条件不符')
        r=l+2*d;h=l+d;z=y+2*d*m
        # Solve f - line = a(x-l)(x-r)
        u=m-a*(l+r);v=y-m*l+a*l*r
        fun=lambda x:a*x*x+u*x+v
        assert fun(l)==y and fun(r)==z
        s=abs(a)*d**3
        # Determinant as a quadratic, recover coefficients by finite differences.
        det=lambda x:2*d*(fun(x)-y)-(z-y)*(x-l)
        aa=(det(2)-2*det(1)+det(0))//2
        assert F(-(det(1)-det(0)-aa),2*aa)==h and abs(det(h))==2*s and l<h<r
        giv=f'横坐标分别为{l}、{r}的两点A、B' if implicit else f'两点A({l},{y})、B({r},{z})'
        stem=f'在抛物线y={fmt(a,u,v)}上取{giv}。P在A、B之间的抛物线弧上运动。求△PAB的最大面积及此时P的坐标。'
        line=fmt(0,m,y-m*l)
        sol=f'A({l},{y})，B({r},{z})，直线AB为y={line}。设P横坐标为x，过P作竖线交AB于H。将三角形沿PH分割，两部分以PH为底的高之和为{2*d}。两函数相减取绝对值，在{l}<x<{r}时，PH={abs(a)}×[{d*d}−({fmt(0,1,-h)})²]。故面积为{d}×PH，在x={h}时最大，为{s}，代回求纵坐标。'
        return finish(stem,sol,f'最大面积为{s}，P({h},{fun(h)})。','弧面积'+('水平' if m==0 else '斜弦')+('补纵坐标' if implicit else '已知坐标'),abc=[a,u,v],ends=[l,y,r,z],peak=[s,h,fun(h)])
    if f==1:
        if b or c:
            kind=k if b else SIM.index(p['题型'])
            origin='DE和BC' if kind==2 else 'AD和DB'
            extra=['BC','DE','AB','无','大三角形面积'][kind]
            x,y,n=(2+i%5,3+i%4,2+i%3) if b else (p['小段'],p['余段'],p['比例倍数'])
        else:
            kind=SIM.index(p['第二问']);origin=p['相似比来源'];extra=p['补充量']
            x,y,n=rng.randint(2,6),rng.randint(2,7),rng.randint(2,5)
        req(kind==k,'第二问与所求对象不一致')
        req(extra==['BC','DE','AB','无','大三角形面积'][kind],'相似比外的补充量与目标不匹配或给出了多余数据')
        req((kind==2 and origin in ['DE和BC','AE和EC']) or (kind in [0,1] and origin!='DE和BC') or kind>=3,'相似比来源直接给出待求量或缺少求解条件')
        u=x+y;de=x*n;bc=u*n;area=u*u
        giv={'AD和DB':f'AD={x}，DB={y}','AD和AB':f'AD={x}，AB={u}','DE和BC':f'DE={de}，BC={bc}','AE和EC':f'AE={x}，EC={y}'}[origin]
        giv += [f'，BC={bc}',f'，DE={de}',f'，AB={u*n if origin=="AE和EC" else u}','','，△ABC的面积为'+str(area)][kind]
        what=['DE的长','BC的长','AD的长','△ADE与△ABC的面积比','△ADE的面积'][kind]
        stem=f'在△ABC中，D、E分别为边AB、AC的内点，DE∥BC，{giv}。（1）证明△ADE∽△ABC。（2）求{what}。'
        den=u*n if origin=='AE和EC' else u
        val=[de,bc,den*x//u,F(x*x,u*u),x*x][kind]
        expr=[f'DE={bc}×{x}/{u}',f'BC={de}×{u}/{x}',f'AD={den}×{x}/{u}',f'面积比为({x}/{u})²',f'△ADE面积为{area}×({x}/{u})²'][kind]
        sol=f'因为DE∥BC，所以∠ADE=∠ABC，∠AED=∠ACB，故△ADE∽△ABC。由已知得AD/AB=AE/AC=DE/BC={x}/{u}。相似三角形的面积比为相似比的平方。故{expr}={val}。'
        assert de*u==bc*x and (kind!=2 or val*u==den*x) and (kind!=4 or val*u*u==area*x*x)
        # In the area case with known base BC, choose the required altitude. With AB or AC alone any positive altitude is possible.
        return finish(stem,sol,f'△ADE∽△ABC，{what}为{val}。',SIM[kind]+'用'+origin,ratio=[x,u],result=str(val),extra=extra)
    if f==2:
        if b or c:
            kind=k if b else RECT.index(p['题型'])
            w,delta,place=(3+i%6,i%4+1,['操场','花园'][j]) if b else (p['宽'],p['增量'],p['场地'])
            strong=kind==2
        else:
            op=p['已知量']
            kind={'周长':0,'三边和且长边靠墙':2,'长减去宽的倍数为正整数':{1:1,2:3,3:4}[int(p['长减去宽的几倍'])]}[op]
            strong=p['额外限制']=='长大于宽的两倍'
            w,delta,place=rng.randint(3,10),rng.randint(1,5),p['情境']
        req(kind==k or k==4,'长宽的一次关系不符合指定情境')
        mult=[1,1,2,2,3][kind]
        length=mult*w+delta
        if strong and length<=2*w:length+=w
        area=w*length
        num=length+mult*w if kind in [0,2] else length-mult*w
        condition=[f'周长为{2*num}米',f'长比宽多{num}米',f'一条长边靠墙，另外三边共用{num}米围栏，围栏恰好用完',f'长比宽的2倍多{num}米',f'长比宽的3倍多{num}米'][kind]
        bound=2 if strong else 1
        filt='长大于宽的2倍' if strong else '长大于宽'
        def valid(l,u):
            return l>bound*u and (l+mult*u if kind in [0,2] else l-mult*u)==num
        req([(area//a,a) for a in range(1,area+1) if area%a==0 and valid(area//a,a)]==[(length,w)],'现有长宽限制不足以唯一确定正整数解')
        stem=f'一块矩形{place}的面积为{area}平方米，{condition}。长和宽的米数均为正整数，且{filt}。请列一元二次方程求长和宽。'
        coef=-mult if kind in [0,2] else mult
        expr=fmt(0,coef,num);other=F(-length,coef)
        sol=f'设宽为x米，则长为({expr})米。由面积得x({expr})={area}，整理得{fmt(coef,num,-area)}=0，解得x={w}或x={other}。'
        if other<0:sol+='负根舍去。'
        elif other!=w:sol+=f'后一根对应的长为{coef*other+num}米，不符合正整数及大小限制，舍去。'
        sol+=f'代回得长为{length}米，{length}×{w}={area}。'
        return finish(stem,sol,f'长{length}米，宽{w}米。',RECT[kind],dimensions=[length,w],equation=[coef,num,-area],bound=bound)
    if f==3:
        special=False
        if b or c:
            kind=k if b else BALL.index(p['题型'])
            a,h=(2+i%7,3+i%4) if b else (p['第一参数'],p['第二参数'])
        else:
            ball=p['数据模型']=='两色球'
            mode=p['抽样关系'];what=p['目标']
            req(ball==(mode!='不抽球') and ball==(what in ('同色','异色')),'抽样机制、给定数据及目标量不兼容')
            kind=({('独立放回','同色'):0,('不放回','异色'):1,('不放回','同色'):2}.get((mode,what),-1) if ball else 3+int(what=='唯一众数'))
            a,h=rng.randint(2,8),rng.randint(3,9)
            special=p['给数方式']!='直接给数'
        req(kind==k,'抽取方式、事件或所求统计量不符')
        if kind<=2:
            r=a+h;u=h;n=r+u;without=int(kind!=0)
            giv=f'共{n}个，红球比蓝球多{a}个' if special else f'中红球{r}个、蓝球{u}个'
            event='不同' if kind==1 else '相同'
            rule='不放回' if without else '放回并摇匀'
            stem=f'袋中仅有红、蓝两种球，除颜色外完全相同。两色球{giv}。随机摸出一球，记下颜色后{rule}，再随机摸出一球。求两次摸到的球颜色{event}的概率。'
            up=2*r*u if kind==1 else r*(r-without)+u*(u-without)
            den=n*(n-without);ans=F(up,den)
            poss=[(x,y) for x in range(n) for y in range(n) if x!=y or not without]
            assert F(sum(((x<r)==(y<r))==(kind!=1) for x,y in poss),len(poss))==ans
            expr=f'2×{r}×{u}' if kind==1 else f'{r}×{r-without}+{u}×{u-without}'
            sol=(f'由和差得红球{r}个、蓝球{u}个。' if special else '')+f'将球编号，两次抽取共有{n}×{n-without}={den}种等可能的有序结果。颜色{event}的有{expr}={up}种，故概率为{up}/{den}={ans}。'
            return finish(stem,sol,str(ans),BALL[kind]+('和差' if special else '直接'),counts=[r,u],value=str(ans))
        mid=a+h
        arr=[mid-2,mid-1,mid,mid+1,mid+2] if kind==3 else [mid-2,mid-2,mid,mid+1,mid+3]
        ind=1 if special else 4
        hidden=arr.pop(ind)
        if special:rng.shuffle(arr)
        allv=sorted(arr+[hidden])
        stat='中位数' if kind==3 else '唯一众数'
        answer=mid if kind==3 else mid-2
        assert statistics.mean(allv)==mid and min(allv)>0
        assert (statistics.median(allv)==answer if kind==3 else statistics.multimode(allv)==[answer])
        stem=f'五个正整数的平均数是{mid}，其中四个是'+ '、'.join(map(str,arr))+f'。求第五个数和这组数据的{stat}。'
        sol=f'由总和可得第五个数为5×{mid}−('+'+'.join(map(str,arr))+f')={hidden}。从小到大排列为'+ '、'.join(map(str,allv))+('，第三项为中位数。' if kind==3 else '，仅有一个数出现两次，其余各一次。')
        return finish(stem,sol,f'第五个数为{hidden}，{stat}为{answer}。',BALL[kind],values=allv,missing=hidden)
    vertex=False
    if b or c:
        if b:
            a=1 if k==0 else -1 if k==1 else 1-2*j
            m=(1 if k==2 else -1 if k==3 else 1-2*j)*(1+i%3)
            l,r,v=-2-i%4,1+i%5,i%7+1
        else:
            a=1 if '上开' in p['题型'] else -1
            m=(1 if '递增' in p['题型'] else -1)*p['斜率绝对值']
            l,r,v=p['左交点横坐标'],p['右交点横坐标'],p['截距']
    else:
        a=1 if '向上' in p['差函数二次项'] else -1
        m=(1 if '正' in p['一次函数变化'] else -1)*rng.randint(1,3)
        z=rng.randint(2,5)
        l,r={'均正':(1,z),'均负':(-z,-1),'异号':(-z,rng.randint(1,5))}[p['交点横坐标关系']]
        v=rng.randint(1,7);vertex=p['二次函数给法']=='顶点式'
    req(l<r,'左右交点必须依次严格递增')
    req([a>0,a<0,m>0,m<0,l*r<0][k],'开口、斜率或两交点横坐标符号不符')
    u=m-a*(l+r);w=v+a*l*r
    h=F(-u,2*a);vy=a*h*h+u*h+w
    poly=fmt(a,u,w)
    if vertex:poly=('−' if a<0 else '')+f'({fmt(0,1,-h)})²'+(f'+{vy}' if vy>0 else str(vy).replace('-','−') if vy else '')
    stem=f'已知一次函数f(x)={fmt(0,m,v)}，二次函数g(x)={poly}。求两函数图象的交点坐标，并求使f(x)>g(x)的x的取值范围。'
    ran=f'{l}<x<{r}' if a>0 else f'x<{l}或x>{r}'
    sol=f'令g(x)=f(x)，整理得{fmt(a,u-m,w-v)}=0，即'+('−' if a<0 else '')+f'({fmt(0,1,-l)})({fmt(0,1,-r)})=0，解得x={l}或x={r}。代入直线求纵坐标。g(x)−f(x)的图象开口向'+('上，在两根之间为负。' if a>0 else '下，在两根外侧为负。')
    delta=lambda x:a*x*x+u*x+w-(m*x+v)
    assert delta(l)==delta(r)==0 and m!=0
    assert [delta(x)<0 for x in (l-1,F(l+r,2),r+1)]==[a<0,a>0,a<0]
    return finish(stem,sol,f'交点为({l},{m*l+v})、({r},{m*r+v})，{ran}。',('内区间' if a>0 else '外区间')+('顶点式' if vertex else '一般式'),coeff=[a,u,w,m,v],roots=[l,r])
