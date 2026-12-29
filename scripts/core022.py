"""Fixed options and local inference for v0.22. All score checks are downstream of decoding."""
from eval021 import *
import tasks021 as prior
D=ROOT/'data/co22'
RUN=ROOT/'experiments/co22'
W=prior.gg('S')
def adapter(a):return AD.parent/('TiGo-Math-ZK-8B-v0.22'+a)
def gg(a):return adapter(a)/('TiGo-v0.22'+a+'-f32.gguf')
def dataset(a):return 'hunan_v022'+a.lower()
def paths(a):return [ROOT/('data/'+kind)/(dataset(a)+'.jsonl') for kind in ('train','validation')]
def weight(a):
    if a in ('S','P'):
        w=prior.gg(a);r=prior.RUN/a
    else:
        w=gg(a);r=RUN/a
    assert sha(w)==load(r/'export.json')['gguf_sha256']
    assert sha(w.parent/'adapter_model.safetensors')==load(r/'train.json')['adapter_sha256']
    return w
FLAT=['给周长','给长减宽的正差','长边靠墙给另三边之和','给长减两倍宽的正差','给长减三倍宽的正差']
def menu(f,g,seed):
    v=variants(f,'C' if g=='C' else 'D',seed)
    if g!='F' or f!=2:return v
    names=FLAT.copy()
    j=seed%5
    names=names[j:]+names[:j]
    return [dict(长宽关系=names,额外限制=v[0]['额外限制'],情境=v[0]['情境'])]
def decode(p):
    if '长宽关系' not in p:return p
    k=FLAT.index(p['长宽关系'])
    q={'已知量':{0:'周长',2:'三边和且长边靠墙'}.get(k,'长减去宽的倍数为正整数')}
    if k not in (0,2):q['长减去宽的几倍']=str([0,1,0,2,3][k])
    return dict(q,额外限制=p['额外限制'],情境=p['情境'])
def evaluate22(t,g,p):
    q=decode(p)
    if g=='C':return inspect(t,g,q)
    return inspect(t,'D',dependent(q))
def grade22(t,g,o):
    vs=menu(t['f'],g,t['order'])
    try:p=json.loads(o['response'])
    except ValueError:p=None
    if not isinstance(p,dict) or o['stop'] not in ('eos','word') or not any(list(p)==list(v) and all(val in v[k] for k,val in p.items()) for v in vs):
        return dict(pass_math=False,reason='格式错误')
    return evaluate22(t,g,p)
def input22(t,g,split,prev):
    vs=menu(t['f'],g,t['order'])
    text=t['grouped' if split else 'text']
    if prev:
        text+='\n已有方案为'+prev+'。须遵守题目原先的全部要求，再设计一道，关键解题运算要不同。只换数字、情境或写法均不算。'
    return mkprompt(prompt(text,'C' if g=='C' else 'D',vs)),vs
def file22(n,t,j):return RUN/n/(t['qid']+f'_{j}.json')
def test22(n,g,split,t,cl=None,url=None):
    prev=''
    rows=[]
    for j in range(1,t['count']+1):
        if j==3:prev=render(t['anchor'][g])
        q,vs=input22(t,g,split,prev)
        h=hashlib.sha256(q.encode()).hexdigest()
        path=file22(n,t,j)
        if not path.exists():
            assert cl
            with requests.Session() as s:
                s.trust_env=False;s.headers.update(cl.headers)
                res=s.post(url+'/completion',json=dict(prompt=q,grammar=grammar(vs),temperature=0,top_k=1,n_predict=220,seed=2023,repeat_penalty=1,cache_prompt=False,stop=['<|im_end|>']),timeout=180)
                res.raise_for_status();o=res.json()
            row=dict(input_sha=h,response=o['content'],tokens=o['tokens_predicted'],stop=o['stop_type'])
            row['result']=grade22(t,g,row)
            put(path,dump(row))
        row=load(path)
        assert row['input_sha']==h and row['result']==grade22(t,g,row)
        prev=row['response'];rows.append(row)
    return rows
def verify22(n,g,split,ts):
    return [test22(n,g,split,t) for t in ts]
def run22(a,configs,ts):
    engine.DEST=RUN
    RUN.mkdir(exist_ok=True,parents=True)
    ll.serve=serve
    w=weight(a)
    with engine.local(w) as (cl,url):
        for n,g,split in configs:
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=SLOTS) as pool:
                jobs=[pool.submit(test22,n,g,split,t,cl,url) for t in ts]
                for i,x in enumerate(jobs,1):
                    x.result()
                    if i%60==0:print(n,i,round(time.perf_counter()-start,1),flush=True)
            files=sorted((RUN/n).glob('*.json'))
            assert len(files)==sum(t['count'] for t in ts)
            put(D/(n+'.json'),dump(dict(files=hashes(files),sha=sha(w),group=a,mode=g,split=split)))
def dual(rs,anchor=None):
    a,b=[x['result'] for x in rs[:2]]
    first=a['pass_math'];second=b['pass_math'];both=first and second
    out=[first,second,both,both and a['key']!=b['key']]
    if len(rs)==3:
        r=rs[2]['result'];out.append(r['pass_math'] and r['key']!=anchor)
    return list(map(int,out))
def sourcehash(names):
    return [ROOT/'scripts'/(s+'.py') for s in names.split()]
COMMON=sourcehash('core022 eval021 tasks021 analysis020 eval020 verify_text020 schema020 co19_math check_co19 co19 generate_v010 compare_v003')
