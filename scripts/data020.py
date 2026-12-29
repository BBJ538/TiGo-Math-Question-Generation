"""Deterministic structural supervision, independent of model results."""
from eval020 import *
from teacher020 import jobs
from collections import Counter
from overlap_v013 import normalize
from import_v013 import read
import re
PRIOR=ROOT/'data/train/hunan_v005.jsonl'
REF=ROOT/'experiments/hunan_v005/chain_steps_328x1/export.json'
REG=ROOT/'data/v018/evaluation.json'
def teaching():
    usage=Counter();bases=[]
    for tag,q,b in jobs():
        r=load(RUN/'gateway'/(tag+'.json'))
        assert r['prompt']==q and r['returned']==r['model']=='deepseek-v4.1-flash-1214'
        usage.update(r['usage'])
        if tag.startswith('base'):
            phrases=json.loads(re.sub(r'^\x60{3}json\s*|\s*\x60{3}$','',r['answer'].strip()))
            assert len(phrases)==6
            bases.append([re.split('，第二问|，放回规则和事件另定',s)[0].rstrip('。').replace('；','，') for s in phrases])
    return bases,usage
# No test statement or output is used to construct training instructions or labels.
CLAUSES=[
['二次项取负数','选开口朝上的曲线','AB平行于横轴','请取一条倾斜的弦','两端横坐标都取正值'],
['算出DE','求出BC','算出AD','求小三角形与原三角形的面积之比','算出小三角形ADE的面积'],
['另一条件用周长','提供长比宽多的具体米数','长边贴墙，给围住另外三边的材料总长','长比宽的2倍多一个具体的正整数','长比宽的3倍多一个给定正整数'],
['放回，求颜色相同的概率','不放回，求两球异色的概率','不放回，求两球同色的概率','另一个统计量为中位数','另一个统计量为唯一的众数'],
['让二次函数有最低点','二次函数开口朝下','直线随x增加而上升','一次函数斜率取负数','两个交点的横坐标一正一负']]
PAIRS=[[(0,1),(2,3),(1,0),(3,2)],[(0,1),(3,4),(1,2),(4,3)],[(0,2),(1,3),(3,4),(2,0)],[(0,2),(1,2),(3,4),(4,3)],[(0,1),(2,3),(1,0),(3,2)]]
def row(f,i,bases,valid=False):
    seed=(5000 if valid else 3000)+100*f+i
    pair=16<=i<24
    fix=i>=24
    k=PAIRS[f][(i-16)//2][i%2] if pair else (i+2*f+int(valid))%5
    j=(i//2 if pair else i)
    # Preserve different stems in validation; use matched descriptions inside each contrast pair.
    rng=random.Random(seed-int(pair and i%2))
    ts=dict(id=str(seed),f=f,ks=[k],extra='')
    ix=5 if f==3 and k>=3 else f
    text=bases[ix][(4+i%2) if valid else j%4]
    lead=('设计一份练习。' if i%2 else '请为校内测验选定数学结构。') if valid else (['做一道中考模拟题。','给初三学生构思新题。','请拟定数学题的构成。','为单元练习设计一题。','设计可解的初中试题。'][j//4%5])
    if f==1:text+='，接着'+CLAUSES[f][k]
    else:text+='。'+CLAUSES[f][k]
    if i<16 and not valid:
        if f==0 and k in (0,1) and i>=5:
            ts['ks'].append(2 if i%2 else 3)
            text+='，'+CLAUSES[0][ts['ks'][-1]]
        if f==4 and k in (0,1) and i>=5:
            ts['ks'].append(3 if i%2 else 2)
            text+='，'+CLAUSES[4][ts['ks'][-1]]
        if f==1 and k in (0,1) and i>=5:
            ts['extra']='AD和DB';text+='，给出AD和DB并配上合适数据'
        if f==2 and k in (0,1) and i>=5:
            ts['extra']='花圃';text+='，用花圃为背景'
    vs=variants(f,'D',rng.randrange(1000000))
    allplans=list(choices(vs))
    rng.shuffle(allplans)
    good=[p for p in allplans if assess(ts,'D',p)['pass_math']]
    assert good
    ref=good[0]
    if fix:
        bad=[p for p in allplans if not assess(ts,'D',p)['pass_math']]
        # Pick a near miss without giving the corrected values.
        def distance(p):return sum(p.get(a)!=ref.get(a) for a in set(p)|set(ref))
        wrong=min(bad,key=distance)
        assert distance(wrong)>=1
        lead='以下提案与要求不相容，请返回更正后的全部字段。'
        text+='。待修提案为'+render(wrong)
    user=prompt(lead+text+'。','D',vs)
    group='valid' if valid else 'repair' if fix else 'pair' if pair else 'select'
    return dict(id=f'co20-{group}-{seed}',task=group,contract=ts,legal=len(good),messages=[dict(role='system',content=SYS),dict(role='user',content=user),dict(role='assistant',content=render(ref))])
def build_data():
    old=load(REF)
    assert old['complete'] and sha(PRIOR)==old['train_sha'] and sha(OLD)==old['gguf_sha256']
    assert sha(OLD.parent/'adapter_model.safetensors')==old['adapter_sha256']
    freeze()
    base,usage=teaching()
    tr=[row(f,i,base) for f in range(5) for i in range(32)]
    val=[row(f,i,base,True) for f in range(5) for i in range(8)]
    blocked=questions()
    historic=load(REG)
    prompts=[t['text'] for t in blocked]+[t['task'] for t in load(ROOT/'data/co19/tasks.json')]+sum(historic.values(),[])
    prior=read(PRIOR)
    assert len(prior)==328
    assert {normalize(x['messages'][1]['content']) for x in prior}.isdisjoint(normalize(t['text']) for t in blocked)
    forbidden={normalize(q) for q in prompts}
    for task in ['stem','solve']:
        options=[r for r in prior if r['task']==task and normalize(r['messages'][1]['content']) not in forbidden]
        random.Random(2023).shuffle(options)
        for v in options[:16]:tr.append(dict(id=v['id'],task='retain',messages=v['messages']))
    for t in blocked:
        if t['hold']:
            assert not any((r['contract']['f'],r['contract']['ks'],r['contract']['extra'])==(t['f'],t['ks'],t['extra']) for r in tr if 'contract' in r)
    assert Counter(r['task'] for r in tr)==dict(retain=32,select=80,repair=40,pair=40)
    assert len(tr)==192 and len(val)==40 and len({r['id'] for r in tr+val})==232
    s=[normalize(r['messages'][1]['content']) for r in tr+val]
    assert len(set(s))==232 and set(s).isdisjoint(forbidden)
    for r in tr[:160]+val:
        plan=json.loads(r['messages'][2]['content'])
        assert evaluate(r['contract'],'D',plan)['pass_math']
        assert normalize(r['messages'][1]['content'].split('\n')[0]) not in forbidden
    for path,rows in [(TRAIN,tr),(VALID,val)]:put(path,''.join(render(r)+'\n' for r in rows))
    files=[REF,REG,PRIOR,D/'freeze.json',OLD.parent/'adapter_model.safetensors',OLD.parent/'adapter_config.json',*sorted((RUN/'gateway').glob('*.json'))]+[ROOT/'scripts'/s for s in ('data020.py','teacher020.py','train020.py','pilot.py','verify_v005_qlora.py','verify_8b_qlora.py','export_v003.py')]
    put(D/'manifest.json',dump(dict(train=len(tr),validation=len(val),train_sha=sha(TRAIN),validation_sha=sha(VALID),usage=usage,seed=2023,files={p.relative_to(ROOT).as_posix():sha(p) for p in files})))
    print('Prepared',len(tr),len(val),usage)
if __name__=='__main__':build_data()
