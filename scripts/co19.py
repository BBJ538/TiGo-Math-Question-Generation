"""Paired local inference, immutable attempts. No training, external requests or execution of outputs."""
import json,sys,time,hashlib
from pathlib import Path
import generate_v010 as engine
from generate_v010 import ll,ROOT,ADAPTERS
from import_v013 import put

OUT=ROOT/'experiments/co19'
DATA=ROOT/'data/co19'
engine.DEST=OUT
RULE=ROOT/'reports/v0.19协同判据.md'
def dump(v):return json.dumps(v,ensure_ascii=False,indent=2)+'\n'
def load(p):return json.loads(p.read_text('utf8'))
def sha(p):return ll.digest(p)
def freeze():
    rows=[]
    for i in range(5):
        lines=json.loads(load(OUT/'gateway'/f'family{i}.json')['answer'])
        assert len(lines)==10
        for j,s in enumerate(lines):
            s=s.replace('给出其平均数','给出全部五个数的平均数').replace('靠墙三边总长','不靠墙的三边总长').replace('不靠墙的三边总长已知','一边靠墙且其余三边总长已知')
            rows.append(dict(id=f'{i*10+j+1:02}',f=i,k=j//2,task='命制一道可独立作答的中考数学题。'+s))
    assert len({x['task'] for x in rows})==50
    put(DATA/'tasks.json',dump(rows))
    files=[RULE,DATA/'tasks.json',Path(__file__),ROOT/'scripts/compare_v003.py',ROOT/'scripts/generate_v010.py',ROOT/'scripts/teacher_co19.py',*sorted((OUT/'gateway').glob('*.json'))]
    put(DATA/'manifest.json',dump(dict(base=ll.BLOB,adapter=sha(ADAPTERS['v009']),server=sha(ll.SERVER),files={p.resolve().relative_to(ROOT).as_posix():sha(p) for p in files})))
def mkprompt(q):
    return '<|im_start|>system\n你是初中数学命题教师。严格按要求完成命题，检查数学条件与结论。<|im_end|>\n<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
def query(t,g):
    if g=='A':return t['task']+'\n自选具体数据，按【题目】【解析】【答案】写出完整题干、必要推导和最终答案，简洁准确。',None,None
    from co19_math import fields,build
    if g=='B':
        st=time.perf_counter()
        item=build(t,'B',{})
        return t['task']+'\n请将下列数学草稿改写成自然的中考题。所有数据、符号、数学条件和设问必须完全保留，不能添加条件。只输出学生题干，不要答案、解析、来源或说明。\n'+item['stem'],None,dict(item=item,seconds=time.perf_counter()-st)
    opt=fields(t,g)
    instruction='选一个题型及参数' if g=='C' else '设计题目，逐项组合数学关系和所给条件，使各项互相兼容并符合要求，由程序另行求出具体数据'
    return t['task']+'\n'+instruction+'。仅返回JSON，每个字段从下列候选中选一个，字段顺序不变。\n'+json.dumps(opt,ensure_ascii=False),opt,None
def structured(cl,url,prompt,opt):
    def q(x):return json.dumps(x,ensure_ascii=False)
    parts=[q('{')]
    for j,(key,choices) in enumerate(opt.items()):
        parts.append(q((',' if j else '')+q(key)+':'))
        parts.append('('+' | '.join(q(q(x)) for x in choices)+')')
    parts.append(q('}'))
    grammar='root ::= '+' '.join(parts)+'\n'
    start=time.perf_counter()
    res=cl.post(url+'/completion',json=dict(prompt=prompt,grammar=grammar,temperature=0,top_k=1,n_predict=256,seed=2023,repeat_penalty=1,cache_prompt=False,stop=['<|im_end|>']),timeout=120)
    res.raise_for_status()
    d=res.json()
    return dict(response=d['content'],seconds=round(time.perf_counter()-start,4),tokens=d['tokens_predicted'],stop_type=d.get('stop_type'),stopped=d['stop_type'] in ('eos','word'))
def path(g,i,n):return OUT/'runs'/f'{g}{i}_{n}.json'
def tasks():return load(DATA/'tasks.json')
def run(groups,n):
    assert set(groups)<=set('ABCD') and n in (1,2)
    freeze()
    if set(groups)-{'A'}:
        from co19_math import build
        put(DATA/'math_sha.txt',sha(ROOT/'scripts/co19_math.py'))
    fail=load(DATA/'retry.json') if n==2 else {}
    todo=[(t,g) for t in tasks() for g in groups if (n==1 or g+t['id'] in fail) and not path(g,t['id'],n).exists()]
    if not todo:return
    with engine.local(ADAPTERS['v009']) as (cl,url):
        for t,g in todo:
            i=t['id']
            q,opt,b=query(t,g)
            if n==2:q+='\n上次未通过，原因是'+fail[g+i]+'。请重新设计并核查，遵守原要求。'
            p=mkprompt(q)
            if opt:
                r=structured(cl,url,p,opt)
                st=time.perf_counter()
                try:
                    plan=json.loads(r['response'])
                    assert list(plan)==list(opt) and all(v in opt[k] for k,v in plan.items())
                    item=build(t,g,plan)
                    b=dict(item=item)
                except (ValueError,AssertionError) as exc:
                    b=dict(error=str(exc) or '参数不兼容')
                b['seconds']=time.perf_counter()-st
            else:
                r=ll.generate(cl,url,p,dict(num_predict=1024 if g=='A' else 512,temperature=0,top_k=1,seed=2023,repeat_penalty=1),False)
            row=dict(group=g,id=i,attempt=n,prompt=q,hash=hashlib.sha256(p.encode()).hexdigest(),output=r,math=b)
            put(path(g,i,n),dump(row))
            print(g,i,n,r['stop_type'],r['tokens'],(b or {}).get('error',''),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
