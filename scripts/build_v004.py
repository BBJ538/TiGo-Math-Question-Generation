"""Generate the multi-task bank and a reproducible training schedule without modifying v0.03."""
from data_v004 import *
from construct_v004 import generate

def build():
    bank=material()
    examples=[]
    valid=[]
    idx={b['id']:b for b in bank}
    for b in bank:
        if b['split']=='validation':
            orig=next(r for r in read(DATA/'validation/hunan_v002.jsonl') if r['id']==b['id'])
            valid.append(orig)
        else:
            examples.extend(tasks(b))
    for ln in (CFG/'variants.psv').read_text('utf8').splitlines():
        k,ch,st,sol=ln.split('|')
        b=idx[k]
        examples.append(example(b,'rewrite',ch+'请输出新题和解答。\n原题：'+b['stem'],'【题目】\n'+st+'\n【解答】\n'+sol))
    choice=[]
    for i,(b,group) in enumerate(generate()):
        idx[b['id']]=b
        bank.append(b)
        examples.extend(group)
        if i<20:
            first=['full','stem','full','reverse','full'][i%5]
            second='repair' if i%5 in [0,1,3] else 'variant'
        else:
            first=(['reverse','solve','stem']*4+['reverse','solve']*2)[i-20]
            second='full' if i%4==2 else 'variant'
        choice.extend(q for q in group if q['task'] in [first,second])
    assert len(choice)==72
    pool=defaultdict(list)
    for e in examples:
        if e['provenance']=='paper':pool[e['task']].append(e)
    rand=random.Random(2023)
    usage=Counter()
    def take(task,n):
        group=pool[task].copy()
        rand.shuffle(group)
        group.sort(key=lambda q:(usage[q['parent']],-(q['difficulty']>=4)))
        assert len(group)>=n
        for q in group[:n]:
            choice.append(q)
            usage[q['parent']]+=1
    # Include every paper parent at least once, limit repeated source exposure.
    for task,n in [('rewrite',25),('repair',18),('full',75),('stem',24),('solve',24),('reverse',50),('audit',15)]:
        take(task,n)
    assert len(usage)==167 and max(usage.values())==2 and len(choice)==303
    # Avoid a prompt serving two distinct supervised answers.
    for e in examples:
        if e['task']=='variant':
            e['task']='rewrite' if e['provenance']=='synthetic' else 'reorder'
        if e['task']=='repair' and e['provenance']=='paper':
            e['messages'][1]['content']=e['messages'][1]['content'].replace('核查下题所附答案，若错误请改正并说明理由。','核对下面的答案是否符合题意，简述判断依据。')
    # Place different tasks from the same parent in different 101-item blocks.
    grouped=defaultdict(list)
    for x in choice:grouped[x['parent']].append(x)
    packs=[[] for _ in range(3)]
    rnd=list(grouped.values())
    rand.shuffle(rnd)
    for g in sorted(rnd,key=len,reverse=True):
        rand.shuffle(g)
        for pack,e in zip(sorted(packs,key=len),g):pack.append(e)
    for pack in packs:
        rand.shuffle(pack)
        assert len(pack)==101 and len(set(x['parent'] for x in pack))==101
    chosen=[r for pack in packs for r in pack]
    assert len({r['id'] for r in examples})==len(examples)
    assert all(q['split']=='train' for q in examples)
    assert len(set(b['stem'] for b in bank))==len(bank)
    jsonl(OUT/'bank.jsonl',bank)
    jsonl(OUT/'tasks.jsonl',examples)
    jsonl(DATA/'train/hunan_v004.jsonl',chosen)
    # Preserve the v0.03 evaluation prompts verbatim for a matched validation loss.
    jsonl(DATA/'validation/hunan_v004.jsonl',sorted(valid,key=lambda x:x['id']))
    def counts(rows,field):return dict(Counter(r[field] for r in rows))
    meta=dict(raw=200,train_papers=167,validation=4,review=5,test=24,synthetic=36,
        tasks=len(examples),pool=counts(examples,'task'),selected=counts(chosen,'task'),
        train=len(chosen),parents=len(grouped),seed=2023,
        origin=counts(chosen,'provenance'),difficulty=counts(chosen,'difficulty'),
        system=SYS,train_sha=sha(DATA/'train/hunan_v004.jsonl'),validation_sha=sha(DATA/'validation/hunan_v004.jsonl'),
        task_sha=sha(OUT/'tasks.jsonl'),bank_sha=sha(OUT/'bank.jsonl'))
    write(OUT/'manifest.json',json.dumps(meta,ensure_ascii=False,indent=2))
    print(meta)
    dup=Counter(e['messages'][1]['content'] for e in examples)
    print('Duplicate requests',[(k[:90],v) for k,v in dup.items() if v>1][:12])
    assert max(dup.values())==1

if __name__=='__main__':build()
