"""Diversity experiment. No score labels enter the decoder or exclusion function."""
import core022 as old
from core022 import *
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
D=ROOT/'data/co23'
RUN=ROOT/'experiments/co23'
MODELS='GPT'
ARMS='ABCD'
REFUSE={'决定':'无法换法'}
EXPLAIN=['水平弦与斜弦算两种动作，只改开口不算。','求DE或AD都用乘比例，求BC用除比例，求面积比用平方，求实际面积用平方后乘面积。','周长与靠墙同属和式，长减宽的倍数同属差式，改倍数不算换法。','抽球按放回规则及同异色事件区分，统计按中位数与众数区分。','按直线在上方时解集是两根之间或两根之外区分，改直线斜率不算。']
LABEL={'根内':'根内（两根之间）','根外':'根外（两根外侧）','比平方':'相似比平方','平方乘面积':'相似比平方再乘面积','和式':'和式（从总量中减去宽的倍数）','差式':'差式（在差值上加宽的倍数）'}
def options(f,m,order):
    if f!=2 or m!='H':return menu(f,m,order)
    orig=menu(2,'F',order)[0]
    blocks=[]
    for label,ids in [('和式',[0,2]),('差式',[1,3,4])]:
        sub=[x for x in orig['长宽关系'] if FLAT.index(x) in ids]
        blocks.append(dict(关系类别=[label],**{**orig,'长宽关系':sub}))
    return blocks[::-1] if order%2 else blocks
def plan23(p):
    return decode(p)
def key23(p):
    if not p or p==REFUSE:return None
    p=plan23(p)
    if '弦端点纵坐标关系' in p:return '水平弦' if p['弦端点纵坐标关系']=='相等' else '斜弦'
    if '第二问' in p:return ['乘比例','除比例','乘比例','比平方','平方乘面积'][SIM.index(p['第二问'])]
    if '已知量' in p:return '差式' if p['已知量']=='长减去宽的倍数为正整数' else '和式'
    if '差函数二次项' in p:return '根内' if '向上' in p['差函数二次项'] else '根外'
    if p.get('数据模型')=='五数缺一给均值':
        return {'中位数':BALL[3],'唯一众数':BALL[4]}.get(p['目标'])
    return {('独立放回','同色'):BALL[0],('不放回','异色'):BALL[1],('不放回','同色'):BALL[2]}.get((p.get('抽样关系'),p.get('目标')))
def exclude(vs,key):
    # Preserve every non-matching choice including malformed mathematical combinations.
    if not key:return vs
    out=[]
    for v in vs:
        if '数据模型' in v and '抽样关系' in v:
            for rule in v['抽样关系']:
                w={**v,'抽样关系':[rule]}
                w['目标']=[y for y in v['目标'] if key23(dict(数据模型='两色球',抽样关系=rule,目标=y))!=key]
                if w['目标']:out.append(w)
        else:
            col=next(x for x in ['弦端点纵坐标关系','第二问','已知量','长宽关系','目标','差函数二次项'] if x in v)
            anyplan=next(choices([v]))
            ok=[y for y in v[col] if key23({**anyplan,col:y})!=key]
            if ok:out.append({**v,col:ok})
    return out
def checked(vs,key):
    reduced=exclude(vs,key)
    before=list(choices(vs));after=list(choices(reduced))
    assert [render(p) for p in after]==[render(p) for p in before if key23(p)!=key or not key]
    return reduced
def problem(text,f,m,order,arm,prev):
    vs=options(f,m,order)
    allowed=vs
    key=key23(prev)
    if arm:
        text+='\n已有方案为'+render(prev)+'。须遵守题目原先的全部要求，再设计一道，关键解题运算要不同。只换数字、场景或写法均不算。'+EXPLAIN[f]
        if arm in 'BD' and key:text+='前案的关键动作是“'+LABEL.get(key,key)+'”，第二题须避开这个动作。'
        text+='若没有满足原要求的其他动作，只返回'+render(REFUSE)+'。'
        if arm in 'CD':allowed=checked(vs,key)
    # Only the grammar changes with filtering. Textual menu and order stay identical.
    q=mkprompt(prompt(text,'D',vs))
    gram=grammar(allowed+([{'决定':['无法换法']}] if arm else []))
    left={key23(p) for p in choices(allowed)}-{None}
    meta=dict(key=key,actions=len(left),choices=sum(1 for _ in choices(allowed)),initial=sum(1 for _ in choices(vs)),
              prompt_sha=hashlib.sha256(q.encode()).hexdigest(),grammar_sha=hashlib.sha256(gram.encode()).hexdigest())
    return q,gram,allowed,meta
def output23(t,obj,allowed,arm):
    try:p=json.loads(obj['response'])
    except ValueError:p=None
    if obj['stop'] not in ('word','eos') or not isinstance(p,dict):
        return {},dict(pass_math=False,reason='格式异常')
    if arm and p==REFUSE:return p,dict(pass_math=False,reason='拒绝')
    assert any(list(v)==list(p) and all(x in v[k] for k,x in p.items()) for v in allowed)
    r=evaluate22(t,'D',p)
    if r['pass_math']:assert r['key']==key23(p)
    return p,r
def fname(folder,t,slot):return folder/(t['qid']+'_'+slot+'.json')
def once(t,folder,slot,arm='',prev=None,c=None,url=None):
    q,gram,allowed,meta=problem(t['text'],t['f'],t['m'],t['order'],arm,prev)
    path=fname(folder,t,slot)
    if not path.exists():
        assert c
        start=time.perf_counter()
        res=c.post(url+'/completion',json=dict(prompt=q,grammar=gram,temperature=0,top_k=1,n_predict=200,seed=2023,repeat_penalty=1,cache_prompt=False,stop=['<|im_end|>']),timeout=180)
        res.raise_for_status();o=res.json()
        row=dict(meta=meta,response=o['content'],tokens=o['tokens_predicted'],stop=o['stop_type'],seconds=round(time.perf_counter()-start,5))
        row['p'],row['res']=output23(t,row,allowed,arm)
        put(path,dump(row))
    row=load(path)
    assert row['meta']==meta and (row['p'],row['res'])==output23(t,row,allowed,arm)
    return row
def trial(folder,t,client=None,url=None):
    rows={}
    with requests.Session() as c:
        c.trust_env=False
        if client:c.headers.update(client.headers)
        else:c=None
        if t['kind'] in ('single','dual'):
            rows['first']=once(t,folder,'first',c=c,url=url)
        if t['kind']=='single':return rows
        prev=rows['first']['p'] if t['kind']=='dual' else t['anchor']
        j=t['order']%4
        for arm in ARMS[j:]+ARMS[:j]:
            rows[arm]=once(t,folder,arm,arm,prev,c,url)
        assert all(rows[a]['meta']['prompt_sha']==rows[b]['meta']['prompt_sha'] for a,b in ('AC','BD'))
        assert all(rows[a]['meta']['grammar_sha']==rows[b]['meta']['grammar_sha'] for a,b in ('AB','CD'))
        return rows
def run23(phase,a,ts):
    confirm(D/(phase+'_lock.json'))
    engine.DEST=RUN
    RUN.mkdir(exist_ok=True,parents=True)
    ll.serve=serve
    w=weight(a)
    folder=RUN/phase/a
    with engine.local(w) as (cl,url):
        begin=time.perf_counter()
        with ThreadPoolExecutor(max_workers=SLOTS) as pool:
            futures=[pool.submit(trial,folder,t,cl,url) for t in ts]
            for i,fut in enumerate(futures,1):
                fut.result()
                if i%15==0:print(phase,a,i,round(time.perf_counter()-begin,1),flush=True)
    files=sorted(folder.glob('*.json'))
    assert len(files)==sum({'single':1,'dual':5,'fixed':4,'reject':4}[t['kind']] for t in ts)
    put(D/(phase+'_'+a+'.json'),dump(dict(sha=sha(w),files=hashes(files))))
def lock(phase,ts,others):
    assert len(set(x['qid'] for x in ts))==len(ts)
    put(D/(phase+'.json'),dump(ts))
    files=[D/(phase+'.json'),*COMMON,*sourcehash('core023 dev023'),*[weight(a) for a in MODELS],ROOT/'reports/v0.23训练方案.md',*others]
    put(D/(phase+'_lock.json'),dump(dict(base=ll.BLOB,server=sha(ll.SERVER),files=hashes(files))))
def proof23(t):
    vs=options(t['f'],t['m'],t['order'])
    raw=list(choices(vs));good={}
    for k in set(map(key23,raw))-{None}:checked(vs,k)
    random.Random(t['order']).shuffle(raw)
    for p in raw:
        r=evaluate22(t,'D',p)
        if r['pass_math']:
            assert r['key']==key23(p)
            good.setdefault(r['key'],p)
    n=len(good)
    assert n>=1 and (t['kind']=='single' or (n==1 if t['kind']=='reject' else n>=2)),t
    t['keys']=sorted(good)
    if t['kind'] in ('fixed','reject'):t['anchor']=good[t['keys'][t['order']%n]]
    return t
def changed(rows,t,arm):
    one=rows.get('first')
    original=t['anchor'] if one is None else one['p']
    k=key23(original)
    ok1=bool(k and (one is None or one['res']['pass_math']))
    p=rows[arm]['p'];res=rows[arm]['res'];ok2=res['pass_math']
    rej=p==REFUSE
    ok=ok1 and ok2 and k!=key23(p)
    strict=ok and t['f'] in (1,2,3) and {k,key23(p)}!={BALL[1],BALL[2]}
    return dict(first=int(ok1),second=int(ok2),both=int(ok1 and ok2),changed=int(ok),strict=int(strict),reject=int(rej),
        invalid=int(not ok2 and not rej),copy=int(p==original),same=int(ok1 and ok2 and not ok),
        forced=int(rows[arm]['meta']['actions']==1),unknown=int(k is None),seconds=rows[arm]['seconds'])
