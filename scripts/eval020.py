"""Frozen structural evaluation and conditional schema. No API calls."""
from co19 import ROOT,engine,ll,ADAPTERS,put,dump,load,sha,mkprompt
from schema020 import variants,expand,render,prompt,grammar,choices,SYS
from co19_math import build,RECT,SIM,BALL
from check_co19 import verify
from itertools import product
import time,json,sys,hashlib,random
D=ROOT/'data/co20'
RUN=ROOT/'experiments/co20'
engine.DEST=RUN
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.20'
W=AD/'TiGo-v0.20-f32.gguf'
OLD=ADAPTERS['v009']
TRAIN=ROOT/'data/train/hunan_v020.jsonl'
VALID=ROOT/'data/validation/hunan_v020.jsonl'
FAM=['弧上面积','相似三角形','矩形方程','概率统计','函数交点']
NAMES=[
['抛物线向下开口','抛物线向上开口','弦AB水平','弦AB不水平','A和B横坐标均为正'],
['求线段DE的长','求边BC的长','求线段AD的长','求△ADE面积与△ABC面积的比','求△ADE面积的具体值'],
['给出周长','给出长与宽的差','长边靠墙并给出另三边总长','长超过宽的两倍一个已知正数','长超过宽的三倍一个已知正数'],
['放回抽取求同色概率','不放回求异色概率','不放回求同色概率','求缺项和中位数','求缺项和唯一众数'],
['抛物线开口向上','抛物线开口向下','直线斜率为正','直线斜率为负','两个交点的横坐标异号']]
ALT=[
['二次项系数为负','二次项系数为正','两个定点纵坐标相等','两个定点纵坐标不相同','两端点都在纵轴右侧'],
['算出平行于底边的内截线DE的长度','要求学生确定底边BC有多长','计算从A到D的距离','确定小三角形ADE面积占整个ABC面积的几分之几','算出小三角形ADE的面积，不能只求比值'],
['告诉学生四条边长度之和','已知长边比短边长多少','一条长边贴墙，给其余三条边合计的长度','已知长减二倍宽等于某个正整数','已知长减三倍宽等于某个正整数'],
['取后放回再抽，问颜色相同的机会','第一次取出后不放回，第二次颜色与第一次不同的概率是多少','第一球不放回，两球同色的可能性多大','补全这组数，再求排序后的中间值','补齐数据并找出唯一出现最多的数'],
['二次项系数取正','二次项系数取负','直线从左到右上升','一次函数随自变量增大而减小','交点分处纵轴两侧']]
HEAD=[
['在一条抛物线上指定A、B，让P运动于它们之间的弧，设问△PAB面积的最大值及相应P坐标。','为抛物线弧AB上的动点P编一道题，求三角形PAB面积最大时的点坐标和最大面积。'],
['在△ABC中取AB、AC内点D、E，DE∥BC。请先让学生证明△ADE∽△ABC，再','用平行截线DE切△ABC，D、E分别在AB、AC内部且DE平行BC。安排相似证明作第一问，第二问'],
['用矩形面积已知的情境，指定长大于宽，列一元二次方程求唯一正整数长宽。','做一题长方形实际应用。告知面积，长和宽为不同的正整数，长边更长，要求列一元二次方程确定唯一解。'],
['从一袋只有红蓝两色的球中随机取两次。','设计一个红蓝球随机二次摸取试验。'],
['给直线与抛物线，求两交点坐标和直线函数值严格较大时的x范围。','让学生求一次与二次函数图像的两个交点，并指出一次函数值超过二次函数值的区间。'],
['给五个正整数的平均数及其中四项。','一道统计题须提供五个正整数的均值，隐去一个数，另外四个写明。']]
def specs(f):
    if f in (0,4):return [([x],'') for x in range(5)]+[([x,y],'') for x,y in [(0,2),(1,3),(0,4),(1,4),(2,4)]]
    if f==1:return [([x],'') for x in range(5)]+[([x],('DE和BC' if x==2 else 'AD和DB')) for x in range(5)]
    if f==2:return [([x],'') for x in range(5)]+[([x],'花圃') for x in range(5)]
    return [([x],'') for x in range(5)]+[([x],'直接') for x in range(3)]+[([3,4],''),([0,2],'')]
def title(f,ks,extra,j):
    prefix=['请构思一份中考题。','给九年级学生设计一道题。'][j]
    head=HEAD[5 if f==3 and ks[0]>=3 else f][j]
    cond=('，并且' if f in (0,4) else '或').join((ALT if j else NAMES)[f][x] for x in ks)
    opts={'花圃':['以花圃为场景','情境限定为花圃'],'直接':['直接给出红蓝球各自个数','分别明示两色球有几个，不用和差推算'],'AD和DB':['已知AD和DB，补足必要条件','给出两段AD、DB的长度作为相似比来源'],'DE和BC':['已知DE和BC，补足必要条件','由DE和BC的长度确定相似比']}
    return prefix+head+cond+('，'+opts[extra][j] if extra else '')+'。'
OPEN=[
['自定开口和弦方向','弦水平，开口自定','开口向下，弦方向自定','开口向上，弦方向自定'],
['任选一个长度或面积问题','求DE或BC之一','求AD或小三角形面积','求面积比或小三角形的面积'],
['另给一个长宽关系','补充周长或长宽差','给出长宽差或靠墙三边总长','长比宽的两倍或三倍多某个已知正整数'],
['放回规则自选，求同色概率','不放回，任选同色或异色事件','从放回同色和不放回异色中选一项','求缺项，再任选中位数或唯一众数作第二个目标'],
['开口和直线斜率符号自选','直线为正斜率，开口自选','开口向上，斜率正负自选','开口向下，斜率正负自选']]
OPENKEY=[[[],[2],[0],[1]],[list(range(5)),[0,1],[2,4],[3,4]],[list(range(5)),[0,1],[1,2],[3,4]],[[0,2],[1,2],[0,1],[3,4]],[[],[2],[0],[1]]]
def questions():
    out=[]
    for f in range(5):
        for m,(ks,extra) in enumerate(specs(f)):
            for j in range(2):
                out.append(dict(id=str(2100+10*f+m),qid=f'Q{len(out)+1:03}',f=f,ks=ks,extra=extra,text=title(f,ks,extra,j),hold=m in ([5,6,7] if f==3 else [7,8,9])))
    for f in range(5):
        for m,desc in enumerate(OPEN[f]):
            out.append(dict(id=str(2300+4*f+m),qid=f'O{4*f+m+1:02}',f=f,ks=OPENKEY[f][m],extra='',text='自主命题。'+HEAD[5 if f==3 and m==3 else f][0]+desc+'。',hold=False))
    assert len(set(t['text'] for t in out))==120
    return out
def evaluate(t,mode,p):
    f=t['f'];ks=t['ks'];e=t['extra']
    g='C' if mode=='C' else 'D'
    p=expand(p)
    if f in [0,4]:
        if ks:k=ks[0]
        elif f==0:k=int(('上开' in p['题型']) if g=='C' else p['抛物线方向']=='开口向上')
        else:k=int(('下开' in p['题型']) if g=='C' else '向下' in p['差函数二次项'])
    else:
        if g=='C':k=[None,SIM,RECT,BALL][f].index(p['题型'])
        elif f==1:k=SIM.index(p['第二问'])
        elif f==2:
            k={'周长':0,'三边和且长边靠墙':2}.get(p['已知量'])
            if k is None:k={'1':1,'2':3,'3':4}[p['长减去宽的几倍']]
        elif p['数据模型']=='五数缺一给均值':k=3+int(p['目标']=='唯一众数')
        else:k=0 if p['抽样关系']=='独立放回' else 1 if p['目标']=='异色' else 2
        if k not in ks:raise ValueError('目标或关系不符')
    sub=dict(t,k=k)
    item=build(sub,g,p)
    verify(sub,item)
    c=item['certificate'];s=item['structure']
    if f==0:
        a=c['abc'][0];l,y,r,z=c['ends']
        ok=[a<0,a>0,y==z,y!=z,l>0]
        sig=[a>0,y==z]
    elif f==4:
        a,b,v,m,z=c['coeff'];l,r=c['roots']
        ok=[a>0,a<0,m>0,m<0,l*r<0]
        sig=[a>0,m>0]
    else:sig=[k,s.split('用')[-1]] if f==1 else [k]
    if f in [0,4] and not all(ok[x] for x in ks):raise ValueError('附加数学条件未满足')
    if e and not (e in s if f in (1,3) else e in item['stem']):raise ValueError('附加条件不符')
    return dict(pass_math=True,item=item,sig=sig,k=k)
def assess(t,mode,p):
    try:return evaluate(t,mode,p)
    except ValueError as err:return dict(pass_math=False,reason=str(err))
def proof(t,g):
    good={}
    for p in choices(variants(t['f'],g)):
        r=assess(t,g,p)
        if r['pass_math']:
            good.setdefault(str(r['sig']),p)
            if len(good)>=(2 if t['qid'].startswith('O') else 1):return list(good.values())
    raise AssertionError((t,g))
def freeze():
    tasks=questions()
    put(D/'requests.json',dump(tasks))
    oracle=[]
    for t in tasks:
        cp=proof(t,'C');dp=proof(t,'D')
        oracle.append(dict(qid=t['qid'],C=cp,D=dp,B=evaluate(t,'C',cp[0])['item']))
    put(D/'feasible.json',dump(oracle))
    files=[D/'requests.json',D/'feasible.json',ROOT/'reports/v0.20测评标准.md',*[ROOT/'scripts'/x for x in ['schema020.py','eval020.py','co19_math.py','check_co19.py','generate_v010.py','co19.py','compare_v003.py']]]
    put(D/'freeze.json',dump(dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in files},base=ll.BLOB,v009=sha(OLD),server=sha(ll.SERVER))))
def requests_for(t,mode,prev):
    vs=variants(t['f'],mode)
    text=t['text']
    if prev:text+='\n前一方案为'+prev+'。再设计一次，改变核心数学关系或目标，仅改数字、场景或表达形式不算。'
    return mkprompt(prompt(text,mode,vs)),vs
def infer(cl,url,t,mode,prev):
    q,vs=requests_for(t,mode,prev)
    start=time.perf_counter()
    res=cl.post(url+'/completion',json=dict(prompt=q,grammar=grammar(vs),temperature=0,top_k=1,n_predict=256,seed=2023,repeat_penalty=1,cache_prompt=False,stop=['<|im_end|>']),timeout=130)
    res.raise_for_status();o=res.json()
    a=o['content'];sec=time.perf_counter()-start
    try:
        plan=json.loads(a)
        if o['stop_type'] not in ['eos','word'] or not any(list(v)==list(plan) and all(x in v[k] for k,x in plan.items()) for v in vs):
            raise ValueError('字段非法')
        score=assess(t,mode,plan)
    except ValueError:score=dict(pass_math=False,reason='格式错误')
    return dict(input_sha=hashlib.sha256(q.encode()).hexdigest(),response=a,tokens=o['tokens_predicted'],seconds=round(sec,4),stop=o['stop_type'],result=score)
routes={'C09':('C',OLD),'old09':('old',OLD),'D09':('D',OLD),'D20':('D',W),'C20':('C',W),'old20':('old',W)}
def rawfile(r,t,j):return RUN/r/(t['qid']+f'_{j}.json')
def run(names):
    engine.DEST=RUN
    RUN.mkdir(exist_ok=True,parents=True)
    freeze()
    w=routes[names[0]][1]
    assert all(routes[k][1]==w for k in names)
    if w==W:assert sha(w)==load(RUN/'export.json')['gguf_sha256']
    with engine.local(w) as (cl,url):
        for n in names:
            mode=routes[n][0]
            for i,t in enumerate(questions()):
                prev=''
                for j in range(1,3 if t['qid'].startswith('O') else 2):
                    file=rawfile(n,t,j)
                    if not file.exists():put(file,dump(infer(cl,url,t,mode,prev)))
                    prev=load(file)['response']
                if (i+1)%10==0:print(n,i+1,flush=True)
            put(RUN/n/'adapter.txt',sha(w))
if __name__=='__main__':run(sys.argv[1:])
