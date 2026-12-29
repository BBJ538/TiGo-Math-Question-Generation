"""Immutable first answers. Parallel local slots, paired scoring on identical choices."""
from tasks021 import *
import os,subprocess,requests,threading
from concurrent.futures import ThreadPoolExecutor
SLOTS=6
def serve(port,tuned,log,api_key):
    cuda=ll.SERVER.parent/'cuda_v13'
    env=dict(os.environ,GGML_BACKEND_PATH=str(cuda/'ggml-cuda.dll'),LLAMA_API_KEY=api_key,PATH=str(cuda)+os.pathsep+os.environ['PATH'])
    cmd=[str(ll.SERVER),'--model',str(ll.BASE),'--port',str(port),'--host','127.0.0.1','--no-webui','--offline','-c',str(1024*SLOTS),'-np',str(SLOTS),'--no-jinja','--chat-template','chatml','--load-mode','none','--flash-attn','auto','-b','512','-ub','512','--no-context-shift','--fit','off','-ngl','99','--lora',str(ll.ADAPTER)]
    return subprocess.Popen(cmd,env=env,creationflags=ll.HIDDEN,stdout=log,stderr=log)
def req(t,g,prev):
    vs=variants(t['f'],g)
    extra='\n已采用的设计为'+prev+'。保留命题要求，另构思一题，必须换关键解题步骤。单改数值、场景、符号写法或字母不算。' if prev else ''
    return mkprompt(prompt(t['text']+extra,g,vs)),vs
def grade(t,g,obj):
    try:
        plan=json.loads(obj['response'])
        if obj['stop'] not in ('eos','word') or not isinstance(plan,dict) or not any(list(v)==list(plan) and all(x in v[k] for k,x in plan.items()) for v in variants(t['f'],g)):raise ValueError()
        return [inspect(t,g,plan),inspect(t,g,dependent(plan)) if g=='D' else None]
    except (ValueError,TypeError):
        bad=dict(pass_math=False,reason='格式错误')
        return [bad,bad if g=='D' else None]
def file(n,t,j):return RUN/n/(t['qid']+'_'+str(j)+'.json')
def anchor(t):return t['qid'][0]=='K' and (int(t['qid'][1:])-1)%8<4
def attempts(t):return [1] if t['qid'][0]=='N' else [1,2,3] if anchor(t) else [1,2]
def test(n,t,proof,cl=None,url=None):
    g=n[0];prev=''
    for j in attempts(t):
        if j==3:prev=render(proof[g][proof['anchor']])
        q,vs=req(t,g,prev)
        h=hashlib.sha256(q.encode()).hexdigest()
        path=file(n,t,j)
        if not path.exists():
            assert cl
            start=time.perf_counter()
            with requests.Session() as s:
                s.trust_env=False;s.headers.update(cl.headers)
                res=s.post(url+'/completion',json=dict(prompt=q,grammar=grammar(vs),temperature=0,top_k=1,n_predict=256,seed=2023,repeat_penalty=1,cache_prompt=False,stop=['<|im_end|>']),timeout=180)
                res.raise_for_status();o=res.json()
            row=dict(input_sha=h,response=o['content'],tokens=o['tokens_predicted'],seconds=round(time.perf_counter()-start,4),stop=o['stop_type'])
            row['results']=grade(t,g,row)
            put(path,dump(row))
        row=load(path)
        assert row['input_sha']==h and grade(t,g,row)==row['results']
        prev=row['response']
def stats(n):
    groups={}
    for idx in range(1+(n[0]=='D')):
        main=[];op=[];fixed=[];different=set();errors=Counter();by=[0]*5;held=0
        for t,b in zip(tasks(),load(D/'proof.json')):
            rs=[load(file(n,t,j))['results'][idx] for j in attempts(t)]
            r=rs[0];v=int(r['pass_math'])
            if t['qid'][0]=='N':
                main.append(v);by[t['f']]+=v;held+=int(v and t['hold'])
                if v:different.add(r['item']['stem'])
                else:errors[r['reason']]+=1
            else:
                r2=rs[1];ok=r2['pass_math'];both=ok and v
                op.append([v,int(ok),int(both),int(both and r['sig']!=r2['sig']),int(both and r['key']!=r2['key'])])
                if anchor(t):fixed.append(int(rs[2]['pass_math'] and rs[2]['key']!=b['anchor']))
        groups['plus' if idx else 'raw']=dict(score=sum(main),by=by,held=held,both=sum(x*y for x,y in zip(main[::2],main[1::2])),open=list(map(sum,zip(*op))),open_by=[sum(r[-1] for r in op[i:i+8]) for i in range(0,40,8)],fixed=sum(fixed),unique=len(different),errors=errors,main=main,dual=[r[-1] for r in op],fixed_rows=fixed)
    return groups
def weight(v):
    if v=='09':return OLD
    if v=='20':return W
    assert v in ('S','P') and sha(gg(v))==load(RUN/v/'export.json')['gguf_sha256']
    return gg(v)
def run(names):
    confirm(D/'freeze.json')
    assert sha(ll.SERVER)==load(D/'freeze.json')['server']
    engine.DEST=RUN
    RUN.mkdir(exist_ok=True,parents=True)
    w=weight(names[0][1:])
    assert all(weight(n[1:])==w and n[0] in 'CD' for n in names)
    ll.serve=serve
    with engine.local(w) as (cl,url):
        for n in names:
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=SLOTS) as pool:
                queue=[pool.submit(test,n,t,b,cl,url) for t,b in zip(tasks(),load(D/'proof.json'))]
                for i,fut in enumerate(queue,1):
                    fut.result()
                    if i%40==0:print(n,i,round(time.perf_counter()-start,2),flush=True)
            assert len(list((RUN/n).glob('*.json')))==220
            put(RUN/n/'adapter.txt',sha(w))
            z=stats(n)
            put(D/(n+'.json'),dump(dict(stats=z,files=hashes(sorted((RUN/n).glob('*'))))))
            for label,x in z.items():print(n,label,{k:v for k,v in x.items() if k not in ('main','dual','fixed_rows')},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='before':
        freeze21();run(['D20','C20']);run(['D09','C09'])
    else:run(sys.argv[1:])
