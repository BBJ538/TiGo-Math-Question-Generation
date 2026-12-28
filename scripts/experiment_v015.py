"""v0.15: move the answer block only, retaining all original requests."""
import re,sys,subprocess,json,copy
from collections import Counter
from experiment_v014 import ROOT,MODELS as PREVIOUS,GROUPS,ll,SYS
from import_v013 import read,sha,dump,put
D=ROOT/'data'
OUT=D/'v015'
RUN=ROOT/'experiments/hunan_v015'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.15'
W=AD/'TiGo-v0.15-f32.gguf'
MODELS={**PREVIOUS,'v015':W}
TRAIN=D/'train/hunan_v015.jsonl'
VALID=D/'validation/hunan_v015.jsonl'
ORIG=D/'train/hunan_v014.jsonl'
VAL0=D/'validation/hunan_v014.jsonl'
BASELINE=ROOT/'experiments/hunan_v014'
def load(p):return json.loads(p.read_text('utf8'))
def moved(text):
    parts=re.split(r'\n(?=【(?:答案|解析|验算)】)',text)
    ix=next(i for i,p in enumerate(parts) if p.startswith('【答案】'))
    ans=parts.pop(ix)
    return '\n'.join(parts+[ans])
def build():
    prev=load(BASELINE/'train.json')
    assert prev['complete'] and prev['train_sha']==sha(ORIG) and prev['validation_sha']==sha(VAL0)
    src=read(ORIG)
    train=copy.deepcopy(src)
    changes=[]
    for row in train:
        source=row['messages'][1]['content']
        answer=row['messages'][-1]['content']
        if '【解析】' not in answer or '【答案】' not in answer: continue
        if '依次用【题目】【答案】【解析】输出' in source:continue
        assert row['task'] in ('compose','solve','reverse')
        dest=moved(answer)
        assert dest!=answer and dest.rindex('【答案】')>dest.index('【解析】')
        assert Counter(answer)==Counter(dest)
        row['messages'][-1]['content']=dest
        changes.append(dict(id=row['id'],task=row['task'],check='【验算】' in answer))
    counts=Counter(r['task'] for r in changes)
    assert len(src)==368 and len(changes)==160 and counts==dict(compose=80,solve=48,reverse=32)
    assert len({r['parent'] for r in train})==96
    put(TRAIN,dump(train))
    put(VALID,VAL0.read_text('utf8'))
    assert sha(VALID)==sha(VAL0)
    put(OUT/'changed.jsonl',dump(changes))
    put(OUT/'evaluation.json',json.dumps(GROUPS,ensure_ascii=False,indent=2))
    m=dict(train=368,validation=40,train_sha=sha(TRAIN),validation_sha=sha(VALID),original_sha=sha(ORIG),
           changes=counts,with_check=sum(r['check'] for r in changes),unchanged=208,parents=96,
           evaluation_sha=sha(OUT/'evaluation.json'),seed=prev['seed'],trainer_sha=sha(ROOT/'scripts/verify_v005_qlora.py'))
    put(OUT/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2))
    print(m)
def main(action):
    if action=='build':build()
    elif action=='ask':
        ll.ADAPTER=W
        ll.benchmark(True,RUN/'ask',single=sys.argv[2],label='v015',system=SYS)
    elif action in ('train','reload','export'):
        from verify_v005_qlora import run
        run(action,1,dataset='hunan_v015',folder=RUN,adapter=AD,manifest_path=OUT/'manifest.json')
    elif action=='test':
        assert load(OUT/'evaluation.json')==GROUPS
        ll.ADAPTER=W
        for g,prompts in GROUPS.items():
            ll.benchmark(True,RUN/g,label='v015',system=SYS,modes=(False,),custom=prompts)
    elif action=='all':
        for stage in ('build','train','reload','export','test'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,stage],cwd=ROOT,check=True)
    else:raise ValueError(action)
if __name__=='__main__':main(sys.argv[1])
