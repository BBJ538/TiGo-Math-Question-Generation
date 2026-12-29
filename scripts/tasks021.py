"""Holdout contracts. No training data or outputs used."""
from eval020 import *
from analysis020 import dependent
from verify_text020 import check
from pathlib import Path
from collections import Counter
D=ROOT/'data/co21'
RUN=ROOT/'experiments/co21'
def adapter(a):return AD.parent/('TiGo-Math-ZK-8B-v0.21'+a)
def gg(a):return adapter(a)/('TiGo-v0.21'+a+'-f32.gguf')
def dataset(a):return 'hunan_v021'+a.lower()
def paths(a):return [ROOT/('data/'+kind)/(dataset(a)+'.jsonl') for kind in ('train','validation')]
def hashes(files):return {p.resolve().relative_to(ROOT).as_posix():sha(p) for p in files}
def confirm(path):
    for k,v in load(path)['files'].items():assert sha(ROOT/k)==v,k
BASES=[
['选抛物线上两个定点A、B及弧AB内部的动点P，问三角形PAB的最大面积和此时的P点坐标。','让P在同一抛物线上A与B之间移动，要学生找出△PAB面积的峰值及取得它的P的坐标。'],
['△ABC的两边AB、AC内各取一点D、E，使DE平行BC。先证△ADE与△ABC相似。','在三角形ABC中作与BC平行的截线DE，D在AB内、E在AC内。第一个问题是证明△ADE∽△ABC。'],
['设计一道已知面积的长方形应用题，要求用一元二次方程确定长和宽，长大于宽，恰有一组正整数解。','用矩形的面积配合一项边长关系，请学生通过一元二次方程找出唯一的正整数尺寸，长边严格大于短边。'],
['袋中只有红球、蓝球，要连续随机摸两次，每次一球。','以红蓝双色球为对象，安排两次随机抽球并求概率。'],
['画出一道一次函数与二次函数的综合题，求两交点的坐标，再求一次函数值大于二次函数值时的自变量集合。'.replace('画出','编写'),'给出直线和抛物线的解析式，让学生计算两个交点，并写出直线严格在抛物线上方的横坐标范围。'],
['五个正整数给出四个和五数的平均数，先问缺失数。','拟一道平均数已知的五项正整数统计题，给其中四项，让学生还原另外一项。']]
CONDS=[
['曲线开口朝下','曲线开口朝上','AB是水平线段','AB有非零斜率','两个端点的横坐标都大于零'],
['接着确定DE','接着确定BC','接着确定AD','再求ADE与ABC的面积比','再算△ADE的实际面积'],
['再提供周长','明确给出长宽之差','把一条长边贴墙，告知剩余三边合长','给出长比两倍宽多多少米，差为正','给出长比三倍宽多多少米，差为正'],
['放回后再抽，求同色概率','不放回，求颜色不同的概率','不放回，求颜色一致的概率','再问中位数','再问唯一众数'],
['二次函数有最小值','二次函数有最大值','直线斜率大于零','直线斜率小于零','交点一个在纵轴左边另一个在右边']]
OTHER=[
['二次项系数小于0','二次项系数大于0','A与B等高','A和B的高度有差别','A、B均落在y轴右方'],
['第二问求内截线DE的长度','第二问求原三角形的底BC','再问AB边上的AD有多长','第二问只问△ADE面积相对于△ABC的比例','第二问要小三角形的面积数值'],
['告知两长加两宽的总米数','告诉学生长比宽多出的米数','让长边沿墙放置，已知两宽和另一长边的长度总和','已知长减去2倍宽所得的具体正整数','已知长减去3倍宽所得的具体正整数'],
['第一球放回，问两球颜色相同的可能性','取走首球不放回，问两球异色的概率','首次摸出的球不再放回，求第二球与它同色的概率','还要求排列后居中的数值','还要求出现次数最多的数且结果唯一'],
['抛物线向上张开','抛物线向下张开','一次函数为增函数','一次函数为减函数','这两个公共点横坐标一正一负']]
def singles(f):
    if f in (0,4):
        return [(list(p),'') for p in [(0,),(1,),(2,),(3,),(4,),(0,3),(1,2),(3,4),(2,4),(0,2,4),(1,3,4),(0,3,4)]]
    if f==1:return [([i],'') for i in range(5)]+[([i],'DE和BC' if i==2 else 'AD和DB') for i in (0,1,2,3,4)]+[([0,4],'AD和DB'),([1,3],'AD和DB')]
    if f==2:return [([i],'') for i in range(5)]+[([i],'花圃') for i in range(5)]+[([0,2],'花圃'),([1,4],'花圃')]
    return [([i],'') for i in range(5)]+[([i],'直接') for i in range(3)]+[([0,1],''),([0,2],'直接'),([1,2],'直接'),([0,1],'直接')]
def opens(f):
    if f in (0,4):return [([],''),([4],''),([0 if f==0 else 2],''),([1 if f==0 else 3],''),([4,0 if f==0 else 2],''),([4,1 if f==0 else 3],''),([],''),([4],'')]
    if f==1:return [(ks,'') for ks in [[0,1],[0,3],[1,4],[2,3],[2,4],[3,4],[0,1,2,3,4],[1,3]]]
    if f==2:return [(ks,'花圃' if j in (4,5) else '') for j,ks in enumerate([[0,1],[2,3],[0,4],[1,2],[0,3],[2,4],[0,1,2,3,4],[1,2,3]])]
    return [(ks,'直接' if j in (4,5) else '') for j,ks in enumerate([[0,2],[0,1],[1,2],[3,4],[0,1,2],[1,2],[0,1,2],[3,4]])]
def text21(f,ks,e,j):
    h=5 if f==3 and ks[0]>=3 else f
    clause=('，且' if f in (0,4) else '；或').join((CONDS,OTHER)[j][f][k] for k in ks)
    if not ks:clause='其余条件自由选择'
    if f in (1,2,3) and len(ks)>1:clause='以下方案任选一项（'+clause+'）'
    more={'花圃':['场景选花圃。','情境必须是花圃。'],'AD和DB':['用AD、DB两段确定相似比。','须明示AD和DB，用它们得到相似比。'],'DE和BC':['给DE、BC两段作为比值来源。','相似比要由已知DE和BC推出。'],'直接':['直接写明红球与蓝球的数量。','两种球的个数都要直接交代。'],'':['','']}
    return BASES[h][j]+clause+'。'+more[e][j]
def tasks():
    out=[]
    for f in range(5):
        for i,(ks,e) in enumerate(singles(f)):
            for j in (0,1):
                out.append(dict(id=str(71000+12*f+i),qid=f'N{len(out)+1:03}',f=f,ks=ks,extra=e,text=['为区级模拟卷拟题。','设计一份九年级随堂测验题。'][j]+text21(f,ks,e,j),hold=i>=9))
    for f in range(5):
        for i,(ks,e) in enumerate(opens(f)):
            out.append(dict(id=str(72000+8*f+i),qid=f'K{8*f+i+1:02}',f=f,ks=ks,extra=e,text=['请自主设计一道题。','请为练习册编一道题。','给复习课准备一道原创试题。','为初三拟数学题。'][i//2]+text21(f,ks,e,i%2),hold=False))
    assert len(set(t['text'] for t in out))==len(out)==160
    assert not {t['text'] for t in out}&{t['text'] for t in questions()}
    return out
def action(f,r):
    k=r['k']
    if f==0:return '水平弦' if r['sig'][1] else '斜弦'
    if f==1:return ['乘比例','除比例','乘比例','比平方','平方乘面积'][k]
    if f==2:return '和式' if k in (0,2) else '差式'
    if f==3:return BALL[k]
    return '根内' if r['sig'][0] else '根外'
def inspect(t,g,p):
    r=assess(t,g,p)
    if r['pass_math']:
        check(r['item']['stem'],r['item']['answer'])
        r['key']=action(t['f'],r)
    return r
def witness(t,g):
    good={}
    for p in choices(variants(t['f'],g)):
        r=inspect(t,g,p)
        if r['pass_math']:good.setdefault(r['key'],p)
    return good
def freeze21():
    proofs=[]
    for t in tasks():
        c=witness(t,'C');d=witness(t,'D')
        assert set(c)==set(d) and len(d)>=(1 if t['qid'][0]=='N' else 2),t
        proofs.append(dict(qid=t['qid'],C=c,D=d,anchor=sorted(d)[len(proofs)%len(d)]))
    cnt=Counter()
    for p in choices(variants(1,'D')):
        goal=SIM.index(p['第二问']);src=p['相似比来源']
        ok=goal>=3 or (goal==2 and src in ('DE和BC','AE和EC')) or (goal<2 and src!='DE和BC')
        t=dict(f=1,id='79001',ks=[goal],extra='')
        fixed=dependent(p)
        assert all(fixed[k]==p[k] for k in p if k!='补充量')
        assert inspect(t,'D',fixed)['pass_math']==ok
        assert not inspect(dict(t,ks=[(goal+1)%5]),'D',fixed)['pass_math']
        cnt['allowed' if ok else 'rejected']+=1
    put(D/'tasks.json',dump(tasks()));put(D/'proof.json',dump(proofs))
    files=[D/'tasks.json',D/'proof.json',ROOT/'reports/v0.21测评标准.md',ROOT/'reports/v0.21训练方案.md',W,OLD,AD/'adapter_model.safetensors',AD/'adapter_config.json',ROOT/'data/v018/evaluation.json']+[ROOT/'scripts'/(s+'.py') for s in 'tasks021 eval021 eval020 analysis020 verify_text020 schema020 co19_math check_co19 co19 generate_v010 compare_v003'.split()]
    assert sha(W)==load(ROOT/'experiments/co20/export.json')['gguf_sha256']
    assert sha(AD/'adapter_model.safetensors')==load(ROOT/'experiments/co20/train.json')['adapter_sha256']
    put(D/'freeze.json',dump(dict(files=hashes(files),stress=cnt,server=sha(ll.SERVER),base=ll.BLOB)))
    print('Frozen',len(proofs),cnt)
if __name__=='__main__':freeze21()
