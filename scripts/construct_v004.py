"""Create and algebraically verify separate synthetic training families."""
import sympy as sp
from data_v004 import example,complete

t=sp.Symbol('t',real=True)
def fmt(expr):
    return str(sp.expand(expr)).replace('**2','²').replace('*','').replace(' ','').replace('-','−')
def pt(x,y):
    return f'({x},{y})'

def make(i,fam,topic,d,brief,stem,ans,sol,design,reason,bad,fix,change,variant):
    b=dict(id=f'NEW04-{i:02}',year=None,source=None,source_number=None,origin='新编并代数验算',
           label_origin='程序构造和公式验算',edit='未认证原创性',family_id='SYN-'+fam,subject='数学',stage='初中',
           region=None,provenance='synthetic',split='train',type='解答题',topic=topic,difficulty=d,
           brief=brief,stem=stem,answer=ans,solution=sol)
    desc=f'中考数学｜解答题｜难度 {d}/5｜考点：{topic}。'+brief
    tasks=[example(b,'full',desc+'给出题目、答案和初中范围的解析。',complete(b)),
           example(b,'stem',desc+'只写完整题干和两个小问，不附答案或分析。',stem),
           example(b,'solve','用初中数学方法解答，说明最值为何能取到。\n'+stem,ans+'\n'+sol),
           example(b,'reverse',design,reason),
           example(b,'repair','这道题的条件是否足够，结论能否成立？若有误，请改正并给出依据。\n'+bad,fix),
           example(b,'audit','检查此题能否求出所要求的量，说明理由。\n'+stem,'条件充分，结论成立。'+sol),
           example(b,'variant',change+'\n'+stem,variant)]
    return b,tasks

def generate():
    out=[]
    # An affine chord plus a signed quadratic deviation. Vertical subdivision works for either orientation.
    for i,(u,h,k,b,c) in enumerate([(-3,2,1,5,1),(1,3,-1,10,1),(-4,3,2,1,-1),(2,2,1,-1,-2),
            (-2,4,-1,8,1),(0,3,2,-1,-1),(-1,2,-2,4,2),(3,2,-1,2,-1),
            (-5,4,1,7,-1),(0,4,-2,3,1),(2,3,1,2,2),(-3,3,-1,1,-2),
            (-2,3,0,1,1),(1,2,0,3,-2),(-4,2,0,-3,2),(2,4,0,5,-1),
            (-5,3,0,2,-1),(0,2,0,3,2),(-3,4,0,-4,1),(1,4,0,2,-2)],1):
        v=u+2*h
        m=u+h
        L=k*t+b
        f=sp.expand(L+c*(t-u)*(v-t))
        A,B,C,P=[pt(x,f.subs(t,x)) for x in [u,v,u+1,m]]
        area=sp.expand(abs(c)*h*(t-u)*(v-t))
        M=abs(c)*h**3
        det=sp.Matrix([[u,f.subs(t,u),1],[v,f.subs(t,v),1],[t,f,1]]).det()/2
        assert sp.expand(det-sp.sign(c)*area)==0
        assert sp.expand(M-area-abs(c)*h*(t-m)**2)==0
        assert sp.expand(f-L).subs(t,m)==c*h*h and sp.limit(abs(det),t,sp.oo)==sp.oo
        F=fmt(f).replace('t','x')
        K=fmt(L).replace('t','x')
        dev=fmt(sp.sign(c)*(f-L))
        S=fmt(area)
        square='t²' if m==0 else f'({fmt(t-m)})²'
        name='斜弦' if k else '水平弦'
        side='上' if c>0 else '下'
        intro=f'抛物线经过A{A}、B{B}、C{C}。P为抛物线上的动点，横坐标为t，'
        stem=intro+f'{u}<t<{v}。（1）求抛物线的解析式。（2）求△PAB的面积最大值及此时P的坐标。'
        brief=f'用三个整点确定抛物线。弦AB为{name}，两端横坐标分别为{u}和{v}，弧在弦的{side}方。先求解析式，再求开区间内动点与弦所成三角形的最大面积及动点坐标。'
        ans=f'（1）y={F}。（2）最大面积为{M}，此时P{P}。'
        sol=f'（1）直线AB为y={K}。抛物线与直线的纵坐标差在x={u}和x={v}为零，可设差为a({fmt(t-u).replace("t","x")})({fmt(v-t).replace("t","x")})。代入C得a={c}，展开得y={F}。（2）过P作竖线交AB于D，PD={dev}。以PD为底分成两个三角形，高之和为{2*h}，故S={h}·PD={S}={M}−{abs(c)*h}·{square}。因{u}<{m}<{v}，当t={m}时取到最大值{M}，代入得P{P}。'
        design=f'已知A{A}、B{B}。构造过两点的抛物线，使{u}<t<{v}内弧在AB{side}方，动点与AB组成三角形的最大面积为{M}。给出函数和另一个整点并验证。'
        reason=f'可取y={F}及C{C}。'+sol
        if i%2:
            bad=intro+f't>{v}。求△PAB面积的最大值。'
            fix=f'最大值不存在。t>{v}时，面积为{fmt(-area)}，二次项系数为正，t可无限增大。改为{u}<t<{v}后，面积为{M}−{abs(c)*h}·{square}，最大值为{M}。'
        else:
            bad=intro+f'{u}<t<{m}。求△PAB面积的最大值。'
            fix=f'最大值不存在。面积为{M}−{abs(c)*h}·{square}，随t增大而增大，却不能取到端点{m}。改为{u}<t≤{m}即可在t={m}处取到最大值{M}。'
        target=M-abs(c)*h
        assert area.subs(t,m-1)==area.subs(t,m+1)==target and h>1
        ch=f'保留原条件，将第二问改成已知面积为{target}求所有动点横坐标。只写新问法与解答。'
        var=f'（2）若△PAB的面积为{target}，求P的所有可能横坐标。\n由竖直分割得S={M}−{abs(c)*h}·{square}。令S={target}得{square}=1，故t={m-1}或{m+1}，均在所给区间内。'
        out.append(make(i,'oblique' if k else 'horizontal',f'二次函数与{name}面积最值',4 if k else 3,brief,stem,ans,sol,design,reason,bad,fix,ch,var))
    for i in range(8):
        h=4+i
        w=4*h
        length=w-2
        mx=2*h*h
        assert sp.expand(t*(w-2*t)-mx+2*(t-h)**2)==0
        intro=f'用{w}米长的围栏靠一面长{length}米的墙围一块矩形菜地，墙边不用围栏，其余三边恰好用完围栏，垂直于墙的边长为x米。'
        st=intro+'（1）写出面积S与x的关系和自变量范围。（2）求最大面积及对应的两边长。'
        sol=f'平行墙边长{w}−2x，不超过{length}且为正，所以1≤x<{2*h}。S=x({w}−2x)={mx}−2(x−{h})²，在x={h}时取最大值{mx}，另一边为{2*h}米。'
        a=f'（1）S=x({w}−2x)，1≤x<{2*h}。（2）{mx}平方米，边长为{h}米和{2*h}米。'
        des=f'设计一道三面围栏靠墙的最值题，矩形的最大面积为{mx}平方米，墙长比围栏总长少2米。附验算。'
        bad=intro+f'有人认为x的范围是0<x<{2*h}，请判断。'
        fix='给定范围过宽，遗漏了墙长限制。'+sol
        change=f'只把墙长改为{2*h-2}米，重写最值问题并解答。'
        var=f'墙长改为{2*h-2}米，其他条件不变，最大面积是多少？\n由{w}−2x≤{2*h-2}得x≥{h+1}，结合边长为正得{h+1}≤x<{2*h}。面积为{mx}−2(x−{h})²，离对称轴最近的可取值为{h+1}，最大面积为{mx-2}平方米。'
        out.append(make(i+21,'wall','二次函数与实际取值范围',3,f'以{w}米围栏靠墙为背景，求面积函数、可行范围和最大值。',st,a,sol,des,st+'\n'+sol,bad,fix,change,var))
    for i in range(8):
        a=2+i
        b=a+2
        c=a*b
        m=a+1
        M=m*m
        assert sp.expand((t+a)*(b-t)-M+(t-1)**2)==0
        intro=f'某文具单件进价为{a}元，零售价为{2*a}元时每天售出{b}件。每涨价1元，每天少售1件，销量按此规律变化。令涨价额为非负整数x，且每天至少售出1件。'
        st=intro+'（1）写出日利润与x的关系及x的取值范围。（2）怎样定价使日利润最大？求最大利润。'
        sol=f'单件利润为{a}+x，日销量为{b}−x，故x为0至{b-1}的整数。日利润为({a}+x)({b}−x)={M}−(x−1)²。x=1时最大，售价为{2*a+1}元，日利润为{M}元。'
        ans=f'（1）日利润为({a}+x)({b}−x)元，x为0至{b-1}的整数。（2）定价{2*a+1}元，最大日利润为{M}元。'
        des=f'设计涨价与销量反向变化的两问应用题，使原单件利润为{a}元，涨价1元时日利润最大且为{M}元。附验证。'
        bad=intro+f'小明说日利润为({2*a}+x)({b}−x)元。'
        ch='将第二问改成已知日利润等于涨价前的日利润，求所有可能的售价。给出解答。'
        var=f'（2）若日利润为{c}元，求所有可能的售价。\n由{M}−(x−1)²={c}，得x=0或2，均可行，故售价为{2*a}或{2*a+2}元。'
        out.append(make(29+i,'profit','利润最值与整数约束',3,f'以进价{a}元的文具涨价为背景，建立日利润模型并求最优整数定价。',st,ans,sol,des,st+'\n'+sol,bad,'小明计算的是销售额，未扣除进价。'+sol,ch,var))
    return out
