"""Exploratory A/B outputs on a prespecified balanced subset. Reuse C/D first answers."""
from eval020 import *
from pathlib import Path
def selected():
    reqs=questions()[:100]
    # Four per family, two joint holdouts, two other tasks, first and second paraphrases alternate.
    ids=[1,8,15,20,21,28,35,40,41,48,55,60,61,68,71,76,81,88,95,100]
    ts=[reqs[i-1] for i in ids]
    assert len(ts)==20 and sum(t['hold'] for t in ts)==10
    return ts
def q(t,mode,base):
    if mode=='A':return t['text']+'\n自选具体数据，按【题目】【解析】【答案】写出完整题干、必要推导和最终答案，简洁准确。'
    return t['text']+'\n请将下列数学草稿改写成自然的中考题。所有数据、符号、数学条件和设问必须完全保留，不能添加条件。只输出学生题干，不要答案、解析、来源或说明。\n'+base['stem']
def subset():
    records={r['qid']:r['B'] for r in load(D/'feasible.json')}
    todo=[]
    for t in selected():
        for m in 'AB':
            base=records[t['qid']] if m=='B' else None
            todo.append(dict(qid=t['qid'],mode=m,task=t['text'],request=q(t,m,base),base=base))
    put(D/'supplement.json',dump(dict(script=sha(Path(__file__).resolve()),rule='v0.20 四组各20条，五类各4条，每类两个组合留出，直接复用C20和D20首答。A、B用v0.19的整题规则，指定证明或设问不可漏。B照录计入正确率并单列。单次，不重试，不并入主测。',tasks=todo)))
    return todo
if __name__=='__main__':
    todo=subset()
    if sys.argv[1]=='run':
        assert sha(W)==load(RUN/'export.json')['gguf_sha256']
        engine.DEST=RUN
        with engine.local(W) as (cl,url):
            for a in todo:
                label=a['mode']+a['qid'];file=RUN/'supplement'/(label+'.json')
                if file.exists():continue
                s=mkprompt(a['request'])
                r=ll.generate(cl,url,s,dict(num_predict=1024 if a['mode']=='A' else 512,temperature=0,top_k=1,seed=2023,repeat_penalty=1),False)
                put(file,dump(dict(hash=hashlib.sha256(s.encode()).hexdigest(),output=r)))
                print(label,r['stop_type'],r['tokens'],flush=True)
        put(RUN/'supplement/adapter.txt',sha(W))
