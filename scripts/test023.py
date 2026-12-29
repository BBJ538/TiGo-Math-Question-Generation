"""Run only after the choice of interface has been frozen."""
from dev023 import *
from data_v004 import SYS as system
FREE=[
'给一条开口向下的抛物线，两个零点一负一正，顶点横坐标为正整数，问顶点坐标及对称轴。',
'给出二次函数及一个长度为4的闭区间，顶点严格在区间内部，问最大值和最小值以及各自取到的位置。',
'给出开口向上的抛物线和同一水平弦两端的坐标，弦长为6。求弧内动点和这两个端点所成三角形的最大面积及动点坐标。',
'抛物线与横轴有两个不同负整数交点横坐标。求两个交点及顶点，并计算三点所成三角形面积。',
'用三角形内平行于底边的截线命题，给一条边上两段长度，先证明相似，再求小三角形与大三角形的面积比，结果为1/4。',
'平行于三角形底边的内截线长为4，底边长为10，另给一条完整侧边长度，求该边靠近顶点的一段长，答案为正整数。',
'用平行线截出相似三角形。已知大三角形面积和一条边被分成的两段长度，求小三角形面积，结果为12。',
'三角形内截线平行于底边，给出两段分边长度和截线长度，求底边。要求截线是底边的三分之一。',
'给出矩形菜地面积和长宽差，求长和宽。两边都是正整数，周长必须大于30米。',
'矩形运动场给出周长和面积，求两边。要求两边为不同的正整数，宽是长的三分之二，题干不得直接给比例。',
'长方形花圃的长比宽的三倍多一个正整数米，给这个差值与面积，求唯一正整数长宽，宽为4米。',
'矩形一条长边靠墙，给剩下三边总长及面积，求所有长严格大于宽的正整数尺寸，要求唯一且宽为5米。',
'两色球数之和为10，个数不相等，给出各自个数。不放回随机摸两球，求异色概率。',
'两种颜色的球都有，给出各自个数，每次随机摸一个放回，共两次，求同色概率，要求结果严格大于一半。',
'五个不同正整数，给出均值和四项，求缺失项和中位数，缺失的一项应最大。',
'给出五个正整数的平均数与其中四个数，求遗漏项与唯一的众数。要求缺项正好等于众数。',
'给出解析式，一次函数递增，二次函数开口向上，交点中有原点。求两个交点及直线严格在上方的横坐标范围。',
'一次函数递减，二次函数开口向下，两交点横坐标为正整数。求交点及直线不低于抛物线的横坐标范围。',
'给出直线和抛物线的解析式，不直接给交点。要求两交点横坐标差为5，求两交点及两交点的纵坐标差的绝对值。',
'直线与抛物线两个交点的横坐标互为相反数且非零。给解析式求交点和直线严格低于抛物线的区间。']
def specs23(f,d):
    if d:
        if f==1:return [([0,3],'AD和DB'),([1,4],''),([0,1,3],''),([1,2],'AE和EC'),([2,4],'DE和BC'),([0,1,3,4],'AD和DB')]
        if f==2:return [([0,4],''),([2,3],'菜园'),([0,1,3],''),([1,2,3],'运动场'),([0,2,4],'花圃'),([0,1,2,4],'')]
        if f==3:return [([0,1],'和差'),([1,2],''),([0,2],'直接'),([3,4],''),([0,1,2],'和差'),([3,4],'')]
        return tt.clauses(f,True)
    if f==0:return [(x,'') for x in [[0],[1],[2],[3],[4],[1,2],[0,3],[0,4],[1,4],[0,2,4],[1,3,4],[2,4]]]
    if f==4:return [(x,'') for x in [[0],[1],[2],[3],[4],[1,2],[0,3],[2,4],[3,4],[0,2,4],[1,3,4],[0,4]]]
    if f==1:return [([k],e) for e in ['', 'AE和EC'] for k in range(5)]+[([1,3],'AD和DB'),([2,4],'DE和BC')]
    if f==2:return [([k],e) for e in ['','运动场'] for k in range(5)]+[([1,4],'菜园'),([0,3],'花圃')]
    return [([k],'') for k in range(5)]+[([k],'和差') for k in range(3)]+[([0,1],''),([1,2],'直接'),([0,2],'和差'),([0,1,2],'直接')]
def prepare(m):
    rng=random.Random(230601)
    ids=iter(rng.sample(range(130000,150000),110))
    orders=iter(rng.sample(range(60000,95000),110))
    ts=[];mix=[]
    heads=['命一道九年级单元测试题，确保给定条件足以解答。','为初三课堂检测编一道条件充分的数学题。']
    dual=['为初三模拟卷设计新题，按以下要求确定数学关系。','初三模拟考试需要一道新题，请选择符合要求的关系。']
    for d in [False,True]:
        for f in range(5):
            g=m if f==2 else 'D'
            for i,(ks,e) in enumerate(specs23(f,d)):
                seed,order=next(ids),next(orders)
                for j in range(2):
                    ix=(f*(6 if d else 12)+i)*2+j
                    prefix=(dual if d else heads)[j]+('用于附加练习。' if f==3 and d and i==5 else '')
                    ts.append(task(('U' if d else 'Q')+('%03d'%(ix+1)),'dual' if d else 'single',f,ks,e,j,seed,order,prefix,g))
                    if d and j==0:mix.append(task('K%02d'%(ix//2+1),'fixed',f,ks,e,j,seed,order,prefix,g))
    neg=[
    [([2],''),([3],''),([2,4],''),([0,3],'')],
    [([0,2],'AE和EC'),([1],''),([3],'AD和DB'),([4],'')],
    [([0,2],'菜园'),([1,3],''),([3,4],'花圃'),([1,3,4],'运动场')],
    [([0],'和差'),([2],''),([3],''),([4],'')],
    [([0],''),([1],''),([0,4],''),([1,3],'')]]
    for f,xs in enumerate(neg):
        for i,(ks,e) in enumerate(xs):
            mix.append(task('R%02d'%(f*4+i+1),'reject',f,ks,e,0,next(ids),next(orders),dual[0],m if f==2 else 'D'))
    rng.shuffle(mix)
    assert len(ts)==len({t['text'] for t in ts})==180 and len(mix)==50
    ts.extend(mix)
    assert not {t['text'] for t in ts}&{t['text'] for t in load(D/'dev.json')+tt.prompts()}
    free=['为九年级设计一道独立可解的新题，按【题目】【答案】【解析】给出完整题目、答案和简洁的初中解法。自行选取未指定的数据，必须满足以下要求。'+x for x in FREE]
    assert len(set(free)-set(load(old.D/'free.json')))==20
    put(D/'free.json',dump(free))
    lock('test',ts,[D/'decision.json',D/'free.json',ROOT/'reports/v0.23测评标准.md',*sourcehash('test023 tasks022 data_v004 menu023'),old.D/'direct.json'])
    return ts
if __name__=='__main__':
    confirm(D/'dev_lock.json');confirm(D/'decision.json')
    from menu023 import matrix
    matrix(load(D/'dev.json'),MODELS,RUN/'dev')
    ts=prepare(load(D/'decision.json')['selected'])
    normal=ll.serve
    for a in MODELS:
        if not (D/('test_'+a+'.json')).exists():run23('test',a,ts)
        confirm(D/('test_'+a+'.json'))
    ll.serve=normal
    for a in MODELS:
        ll.ADAPTER=weight(a)
        ll.benchmark(True,RUN/'free',label='v023'+a,system=system,modes=(False,),custom=load(D/'free.json'))
    put(D/'free_lock.json',dump(dict(files=hashes(sorted((RUN/'free').glob('*.json'))))))
