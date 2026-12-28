"""Exact solvers for the supported design contracts. No probes or stored solutions imported."""
from v005_data import X,poly,pt,q,parabola_abc,BUILDERS
import sympy as sp

def pack(stem,answer,solution,**v):
    return dict(stem=stem,answer=answer,solution=solution,verify=v)

def chord(u,b,c,lo=None,hi=None,closed=False):
    # Supports first quadrant and intervals on either side of the y axis.
    u,b,c=map(sp.Integer,(u,b,c))
    assert u>0 and b>0 and c>0
    a,f=parabola_abc((-u,0),(b,0),(0,c))
    line=c-c*X/b
    k=-a
    D=sp.expand(f-line)
    det=sp.Matrix([[0,c,1],[b,0,1],[X,f,1]]).det()/2
    assert sp.expand(det-b*D/2)==0 and sp.expand(D-k*X*(b-X))==0
    m=b/2
    left,right=(0,b) if lo is None else (lo,hi)
    assert left<right and (right<=0 or 0<=left<right<=b)
    inside=left>=0
    val=lambda t:abs(det.subs(X,t))
    cand={left,right}
    if left<=m<=right:cand.add(m)
    t=max(cand,key=val)
    best=val(t)
    assert sum(val(i)==best for i in cand)==1
    y=f.subs(X,t)
    at=closed or left<t<right
    interval=f'{left}≤x≤{right}' if closed else f'{left}<x<{right}'
    condition='第一象限内的动点' if lo is None else f'动点，横坐标满足 {interval}'
    stem=f'抛物线经过 A(-{u},0)、B({b},0)、C(0,{c})，P 是抛物线上{condition}。\n（1）求抛物线解析式。\n（2）求△PBC面积的最大值及此时P的坐标。若取不到最大值，请说明理由。'
    pre=f'设 y=a(x+{u})(x-{b})。代入 C 得 {c}=-{u*b}a，解得 a={a}，故 y={poly(f)}。'
    geometry=('过 P 作竖线交 BC 于 D。把△PBC沿 PD 分为两块，以 PD 为公共底，两高之和为' if inside else
              '过 P 作竖线交直线 BC 于 D。C 在 DB 上。△PBD 与△PCD 同底 PD，面积相减，两高之差为')
    hformula=f'|({poly(f)})-({poly(line)})|'
    scale=k*b/2
    h=f'直线 BC 为 y={poly(line)}。'+geometry+f'{b}。PD={hformula}={k}·|x({b}-x)|。'
    ar=f'S={b}/2·PD={scale}·|x({b}-x)|'
    sq=f'x({b}-x)={m*m}-(x-{m})²'
    if inside:
        reason=f'{sq}。在 {interval} 上，'
        reason+=f'x={m} 在区间内，平方项为零。' if left<m<right else f'距对称轴最近的边界为 x={t}。'
    else:
        reason=f'在 {interval} 上 x≤0，|x({b}-x)|=(x-{m})²-{m*m}，在左端最大。'
    if at:
        tail=f'x={t} 时最大面积为 {best}，代入得 P{pt(t,y)}。'
    else:
        tail=f'x={t} 不属于给定区间，面积可以无限接近 {best} 但不能取到，故不存在最大值。'
    ans=f'（1）y={poly(f)}。（2）'+tail
    d=pack(stem,ans,'（1）'+pre+'\n（2）'+h+ar+'。'+reason+tail,a=q(a),smax=q(best),px=q(t),py=q(y),attained=bool(at))
    d.update(height=h,area=ar,peak=reason+tail,line=poly(line),raw=hformula,domain=interval,
             requirement=f'用零点 -{u}、{b} 和纵截距 {c} 确定抛物线，动点范围 {interval}。先求解析式，再求动点和两个正半轴截点所成三角形的最大面积及对应点。')
    return d

def parallel(ad,db,bc):
    assert min(ad,db,bc)>0
    ab=ad+db
    de=sp.Rational(ad*bc,ab)
    assert de*ab==bc*ad
    proof='因 DE∥BC，∠ADE=∠ABC，∠AED=∠ACB，故△ADE∽△ABC。'
    return pack(f'在△ABC中，D、E分别在边AB、AC上，DE∥BC，AD={ad}，DB={db}，BC={bc}。（1）证明△ADE∽△ABC。（2）求DE的长并写出比例式。',
        f'（1）△ADE∽△ABC。（2）DE={de}。',proof+f'AB={ad}+{db}={ab}，DE/BC=AD/AB，DE={bc}×{ad}/{ab}={de}。',DE=q(de),AB=str(ab))

def fence(r,s,w,place='菜地'):
    d=BUILDERS['fence_wall'](dict(r1=r,r2=s,W=w))
    assert r<s and w>0
    d['stem']=d['stem'].replace('菜地',place).replace('，墙长','，靠墙一边不用栅栏，其余三边用完栅栏，墙长')
    return d

def prob(r,b,replace):
    assert min(r,b)>0
    d=BUILDERS['prob_replace'](dict(red=r,blue=b,mode='with' if replace else 'without'))
    assert sp.Rational(d['verify']['answer'])==sp.Rational(r*(r-int(not replace))+b*(b-int(not replace)),(r+b)*(r+b-int(not replace)))
    return d

def make(kind,p):
    if kind=='弦面积':return chord(**p)
    if kind=='围栏':return fence(p['r'],p['s'],p['r']+p['s'],p['place'])
    if kind=='相似':return parallel(*p.values())
    if kind=='摸球':return prob(p['red'],p['blue'],p['mode']=='放回')
    raise ValueError(kind)

def fixed(kind,params):
    v=list(params.values())
    if kind in ('弦面积','弧段'):
        l,b,c,*limits=v
        return chord(-l,b,c,*limits,closed=bool(limits))
    if kind=='轴底反推':
        l,b,S=v
        gap=b-l
        a=sp.Rational(-8*S,gap**3)
        m=sp.Rational(l+b,2)
        y=-a*gap**2/4
        eq=poly(a*(X-l)*(X-b))
        assert gap*y/2==S
        return pack(f'开口向下的抛物线与x轴交于A({l},0)、B({b},0)，与y轴交于C(0,{-a*(-l)*b})。P在A、B之间的抛物线弧上。求二次项系数、函数解析式及△PAB的最大面积和相应的P。',
            f'a={a}，y={eq}，最大面积{S}，P{pt(m,y)}。',
            f'必须限定在两零点之间的弧上，否则整条抛物线上面积无上界。设 y=a(x+{-l})(x-{b})，对称轴 x={m}，最大纵坐标为 -{gap**2}/4·a。由目标 {S}=({gap}/2)×(-{gap**2}/4)×a 反推 a={a}，故取纵截距 {-a*(-l)*b}。代入顶点得 P{pt(m,y)}，面积为 {gap}/2×{y}={S}。',a=q(a),smax=str(S),px=q(m),py=q(y))
    if kind=='围栏':
        L,W,S=v
        r,s=sorted(sp.solve(X*(L-2*X)-S,X))
        return fence(r,s,W)
    if kind=='围栏反推':
        r,s,S=v
        assert 2*r*s==S
        d=fence(r,s,r+s)
        d['solution']=f'设x为垂直墙的边长，栅栏总长L。由 x(L-2x)={S} 得两根之和 L/2={r+s}，故 L={2*(r+s)} 米。要只保留大根，墙长 W 满足 {2*r}≤W<{2*s}，取 W={r+s} 米。'+d['solution']
        return d
    if kind=='售价':
        cost,price,n,k,t=v
        d=BUILDERS['price_profit'](dict(cost=cost,price=price,demand=n,step=k,target=t))
        d['stem']=d['stem'].split('（1）')[0]+f'当每周利润为{t}元时，求所有可能的降价额及对应售价。'
        return d
    if kind=='相似':return parallel(*v)
    if kind=='直角':return BUILDERS['right_altitude'](dict(zip(('AC','BC'),v)))
    if kind=='截线':return BUILDERS['similar_parallel'](dict(zip(('AB','AD','AC'),v)))
    if kind=='相似反推':
        bc,de=v
        frac=sp.Rational(de,bc)
        ad,db=frac.p,frac.q-frac.p
        assert ad>db>0
        d=parallel(ad,db,bc)
        d['answer']+=f' 所选 AD={ad}，DB={db}。'
        d['solution']=f'目标要求 AD/AB={de}/{bc}={frac}，故 AD:DB={ad}:{db}，可取 {ad} 和 {db}。'+d['solution']
        return d
    if kind=='统计':return BUILDERS['stats_mean_var'](dict(data=v[:-1],mean=v[-1]))
    if kind in ('放回','不放回'):return prob(*v,kind=='放回')
    if kind=='球数':
        total,n,d=v
        red=sp.Rational(n*total,d)
        assert red.is_Integer and 0<red<total
        return pack(f'袋内共{total}个红球和蓝球，除颜色外完全相同。摇匀后随机摸出一球，红球概率为{n}/{d}。两种球各多少个？',f'红球{red}个，蓝球{total-red}个。',f'每个球等可能，红球数为 {total}×{n}/{d}={red}，蓝球数为 {total}−{red}={total-red}。',red=str(red),blue=str(total-red))
    if kind=='单取':
        red,blue=v
        p=sp.Rational(red,red+blue)
        return pack(f'袋中有{red}个红球和{blue}个蓝球，除颜色外完全相同。摇匀后随机摸出一球，摸到红球的概率为____。',str(p),f'共 {red+blue} 个等可能的结果，其中 {red} 个是红球，故所求概率为 {red}/{red+blue}={p}。',p_red=str(p))
    raise ValueError(kind)
