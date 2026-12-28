"""Build separate cross-region training and trace every selected item to a source."""
import re,hashlib,json,collections
from import_v013 import BASE,sha,read,dump,put
from experiment_v013 import OUT,ROOT,FRESH
from generate_v010 import TRANSFER,probes
from data_v004 import SYS
from check_v005 import check_tokens
DATA=ROOT/'data'
CFG=ROOT/'configs/v013'
def data():
    raw=read(OUT/'raw.jsonl')
    assert len(raw)==438 and len({r['id'] for r in raw})==438
    src={r['id']:r for r in raw}
    assert len({r['sha'] for r in raw})==18
    for f,h in set((r['source'],r['sha']) for r in raw):assert sha(BASE/f)==h
    items=[]
    for group in ['applied','combined','fill']:
        for ln in (CFG/(group+'.psv')).read_text('utf8').splitlines():
            key,*fields=ln.replace('|x|','∣x∣').split('|')
            r=src[key]
            assert not r['hold'] and r['stem'] and r['answer'] and r['solution']
            if group=='fill':
                topic,brief,ans,sol=fields
                stem=r['stem']
                assert r['type']=='填空' and '图形' not in r['flags']
                stem=re.sub(r'[_＿]{2,}|▲','____',stem.replace('\\_','_'))
                if key=='HG2023-11':stem+='____。'
                if key=='XY2022-13':stem=stem.replace('两辆汽车经过','两辆汽车各自独立选择行驶方向，经过')
                if key=='HG2022-13':stem='小聪和小明各自独立、等可能地出石头、剪刀或布，平局的概率为____。'
                if key=='XY2022-15':ans='45°或135°'
                if key=='CS2017-17':
                    assert all(v in stem and v in sol for v in ('0.5','1.2'))
                assert '____' in stem,key
                difficulty=2
            else:
                difficulty,topic,brief,stem,ans,sol=fields
                assert '（1）' in stem and '（2）' in stem
            items.append(dict(id=key,paper=r['paper'],source=r['source'],line=r['line'],source_sha=r['sha'],
                original_label=r['origin'],provenance='试卷整理及改编，解答经重写',type='填空题' if group=='fill' else '解答题',
                topic=topic,brief=brief,stem=stem,answer=ans,solution=sol,difficulty=int(difficulty),split='train'))
    assert len({r['id'] for r in items})==len(items)==len({r['stem'] for r in items})==88
    assert set(r['paper'] for r in items)==set(r['paper'] for r in raw if not r['hold'])
    return raw,items
def examples(items):
    rows=[]
    for i,b in enumerate(items):
        def add(t,u,content):
            rows.append(dict(id='V13-'+b['id']+'-'+t,parent=b['id'],family_id=b['id'],task=t,split='train',
                source=b['source'],topic=b['topic'],provenance='adapted_paper',difficulty=b['difficulty'],
                messages=[dict(role=k,content=s) for k,s in zip(('system','user','assistant'),(SYS,u,content))]))
        head=f'中考数学｜{b["type"]}｜难度 {b["difficulty"]}/5｜考点：{b["topic"]}。'
        st,ans,sol=b['stem'],b['answer'],b['solution']
        full='【题目】\n'+st+'\n【答案】\n'+ans+'\n【解析】\n'+sol
        if b['type']=='填空题':
            add('compose',head+b['brief']+'请编一道填空题，留出横线，写出答案和简明解析。',full)
        else:
            add('compose',head+b['brief']+'自行设置具体数据，写出完整题目、答案及初中解法。',full)
            add('solve','用初中方法解答，给出答案和依据，核对各小问。\n'+st,'【答案】\n'+ans+'\n【解析】\n'+sol)
            if i%2==0:add('stem',head+b['brief']+'只写题干和两个小问，不附答案或解题提示。',st)
            else:add('reverse',head+b['brief']+'请根据目标反推具体试题并给出答案与解析。目标为\n'+ans,full)
    return rows

def build():
    raw,items=data()
    ids={b['id'] for b in items}
    pp=DATA/'train/hunan_v012.jsonl'
    vp=DATA/'validation/hunan_v012.jsonl'
    prior=json.loads((DATA/'v012/manifest.json').read_text('utf8'))
    assert sha(pp)==prior['train_sha'] and sha(vp)==prior['validation_sha']
    original=read(pp)
    valid=read(vp)
    keep=[r for r in original if (r['parent'].startswith('new12-') and r['task']=='compose') or
          (not r['parent'].startswith('new12-') and r['task'] in ('audit','repair','solve','compose','reverse'))]
    for group in ['parabola_chord_area','parabola_axis_area','parabola_interval']:
        keep.extend([r for r in original if r['kind']==group and r['task']=='chain'][:3])
    new=examples(items)
    assert len(keep)==len(new)==184
    train=sorted(new+keep,key=lambda r:r['id'])
    forbidden=set(TRANSFER+FRESH+[r['prompt'] for r in probes()])
    assert {r['parent'] for r in train}.isdisjoint(r['parent'] for r in valid)
    assert len({r['id'] for r in train+valid})==408
    texts=[r['messages'][1]['content'] for r in train+valid]
    assert len(set(texts))==408 and not set(texts)&forbidden
    for r in train:
        out=r['messages'][-1]['content']
        assert not re.search(r'见原卷|如图|自解|缺页|HN2026|原图不清|答案不详',out),r['id']
        if r['task']=='stem':assert '【答案】' not in out
    check_tokens(train,valid)
    idx=[]
    for r in raw:
        use='hold' if r['hold'] else 'train' if r['id'] in ids else 'reserve'
        idx.append({**{k:r[k] for k in ['id','city','paper','year','line','type','source','origin','flags']},'use':use})
    put(OUT/'index.jsonl',dump(idx))
    put(OUT/'bank.jsonl',dump(items))
    put(OUT/'new_tasks.jsonl',dump(new))
    put(DATA/'train/hunan_v013.jsonl',dump(train))
    put(DATA/'validation/hunan_v013.jsonl',vp.read_text('utf8'))
    meta=dict(train=368,validation=40,raw=len(raw),papers=18,split=collections.Counter(r['use'] for r in idx),
        selected=collections.Counter(r['paper'] for r in items),new_tasks=len(new),replay=len(keep),
        tasks=collections.Counter(r['task'] for r in train),parents=len(set(r['parent'] for r in train)),
        train_sha=sha(DATA/'train/hunan_v013.jsonl'),validation_sha=sha(vp),raw_sha=sha(OUT/'raw.jsonl'),
        bank_sha=sha(OUT/'bank.jsonl'),fresh_sha=sha(OUT/'fresh.json'),previous_sha=sha(pp))
    put(OUT/'manifest.json',json.dumps(meta,ensure_ascii=False,indent=2))
    print(meta)
if __name__=='__main__':build()
