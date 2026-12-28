"""Correct the old task generator in a separate dataset. Reuse its formats and original splits."""
import json,hashlib,re
from collections import Counter
from v005_data import DATA,ROOT,SYS,bank,task_rows,VALIDATION_TASKS,STEP_KINDS
from math_v010 import chord,parallel,prob,fence
from evaluate_v010 import read,write
from generate_v010 import DEST,TRANSFER
from check_v005 import check_tokens,check_isolation

OUT=DATA/'v012'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def revise(b):
    k=b['kind']
    b['source']='scripts/build_v012.py + scripts/v005_data.py'
    if k=='similar_parallel':
        b['error']=b['error'].replace('A 的对应边是','对应边分别是')
    if k not in STEP_KINDS:return
    p=b['params']
    n=p['b']
    b['error']=b['error'].replace('{b}',str(n)).replace('x=b/2',f'x={n}/2').replace('(b−1)',f'({n}−1)').replace('取成 b/2',f'取成 {n}/2')
    if k=='parabola_axis_area':
        b['solution']=b['solution'].replace('同抛物线过三点的设法',f'设y=a(x+1)(x-{n})，代入C得{n}=-{n}a，故a=-1')
        return
    d=chord(1,n,n,p.get('lo'),p.get('hi'),p.get('closed',False))
    for key in ('px','py','smax'):assert b['verify'][key]==d['verify'][key],b['id']
    assert b['verify'].get('attained',True)==d['verify']['attained']
    b.update(stem=d['stem'],solution=d['solution'],answer=d['answer'],requirement=d['requirement'],
             basis=d['height']+d['area']+'。'+d['peak'],height_text=d['height'],area_expr=d['area'],
             height_prompt='过 P 作竖线交直线 BC 于 D，求线段 PD 的长度，说明三角形如何分割',
             explanation=d['peak'],line_expr='y='+d['line'])
    if p.get('wrong')=='high':
        b['error']='P 的纵坐标是到 x 轴的距离。用竖线分割时应取 PD 为公共底，乘两高之和再除以 2。'
    if p.get('hi',1)<0:
        b['error']+='此外，在给定区间内纵坐标差为负，面积计算应取绝对值。'
    b['wrong_height_text']='将 P 的纵坐标直接乘以 B、C 横坐标差的一半'
    b['wrong_height']=f'S={n}/2·y_P'

def corrected(b):
    revise(b)
    for r in task_rows(b):
        if r['split']=='validation' and r['task'] not in VALIDATION_TASKS:continue
        t=r['task']
        u,a=r['messages'][1:]
        if b['kind']=='parabola_axis_area':
            u['content']=u['content'].replace('△PBC','△PAB')
        if b['kind'] in ('parabola_chord_area','parabola_interval'):
            stem='\n题干：\n'+b['stem']
            v=b['verify']
            ar=b['area_expr']+'，'+b['area_domain']
            if t=='area':
                u['content']='过P作竖线交直线BC于D。用竖直分割法写出△PBC面积和定义域，不必求最值。'+stem
                a['content']=b['height_text']+ar+'。'
            if t=='verify':
                u['content']=u['content'].replace('底与高是否用对','分割与取值范围是否正确')
                a['content']=b['basis']+('所给结论成立。' if v.get('attained',True) else '所给结论不成立。')
            if t=='fix':
                u['content']=f'有人计算△PBC面积时写成 {b["wrong_height"]}。请指出原因并改正面积式，不求最值。'+stem
                a['content']='该式忽略了直线BC的纵坐标。'+b['height_text']+ar+'。'
            if t=='chain':
                u['content']=u['content'].replace('P 到该直线的竖直距离','竖线截得的线段PD')
                a['content']='【1】'+b['line_text']+'\n【2】'+b['height_text']+'\n【3】'+ar+'\n【4】'+b['explanation']
            if t=='peak':a['content']=b['explanation']
            if t=='height':
                u['content']=u['content'].replace('，不要接着求面积或最值','，不求面积或最值')
        yield r

def extra():
    # Vary intercepts, wall acceptance, ratio and replacement. Do not recycle the 20 design trials.
    for i,(u,b,c) in enumerate([(2,6,12),(3,4,24),(4,8,32),(3,8,48),(2,10,20),(6,4,24),(4,6,48),(5,6,30)]):
        d=chord(u,b,c)
        yield 'T1','弦面积',[u,b,c],d,d['requirement']
    for r,s,w in [(4,11,13),(6,12,24),(5,8,10),(7,13,12)]:
        d=fence(r,s,w)
        yield 'T2','围栏',[r,s,w],d,d['requirement']
    for ad,db,bc in [(3,7,20),(6,3,12),(8,4,21),(5,3,16)]:
        d=parallel(ad,db,bc)
        yield 'T3','相似',[ad,db,bc],d,f'在三角形中用平行线DE截出小三角形，AD={ad}，DB={db}，BC={bc}。先证明相似，再求DE。'
    for red,blue,yes in [(1,4,False),(5,3,False),(4,5,True),(6,7,True)]:
        d=prob(red,blue,yes)
        yield 'T4','摸球',[red,blue,yes],d,d['requirement']

def generate():
    base=bank()
    data=[r for b in base for r in corrected(b)]
    extra_bank=[]
    for i,(topic,kind,params,d,desc) in enumerate(extra()):
        key=f'new12-{i+1:02}'
        level=4 if topic=='T1' else 3
        meta=dict(parent=key,family_id=key,kind=kind,topic=topic,split='train',difficulty=level,provenance='verified_synthetic')
        extra_bank.append(dict(**meta,id=key,params=params,stem=d['stem'],answer=d['answer'],solution=d['solution'],verify=d['verify'],requirement=desc))
        for t in ('compose','solve'):
            u=f'中考数学｜解答题｜难度 {level}/5。'
            if t=='compose':u+='按条件编写一道完整试题，给出【题目】【答案】【解析】。'+desc
            else:u+='独立解答下列试题，写出【答案】和初中解法依据，不复述题干。\n'+d['stem']
            a=('【题目】\n'+d['stem']+'\n' if t=='compose' else '')+'【答案】\n'+d['answer']+'\n【解析】\n'+d['solution']
            data.append(dict(**meta,id=key+'-'+t,task=t,messages=[dict(role=k,content=s) for k,s in zip(('system','user','assistant'),(SYS,u,a))]))
    return base+extra_bank,sorted(data,key=lambda r:r['id'])

def check(bank,data):
    train,valid=[[r for r in data if r['split']==split] for split in ['train','validation']]
    assert (len(train),len(valid),len(bank))==(368,40,60)
    assert not {r['parent'] for r in train}&{r['parent'] for r in valid}
    assert len({r['id'] for r in data})==len(data)
    assert len({r['stem'] for r in bank})==len(bank)
    assert not {r['stem'] for r in bank}&{r['stem'] for r in read(DEST/'designs.jsonl')}
    for r in data:
        u,a=[m['content'] for m in r['messages'][1:]]
        assert all(z not in u+a for z in ('{b}','{q(','9/2 是开区间','底为 BC，高取','高应是 P 到直线 BC 的竖直距离','BC 为斜弦，高为','HN2026'))
        if r['kind']=='parabola_axis_area':assert '△PBC' not in u+a
        if r['kind'] in ('parabola_chord_area','parabola_interval','弦面积'):
            assert '△PAB' not in u+a
            if r['task'] in ('solve','compose','chain','repair','verify','fix','area','audit'):
                assert 'PD' in a and '公共底' in a or '同底 PD' in a,r['id']
        if r['task']=='stem':assert '【答案】' not in a
        assert u not in TRANSFER
    check_tokens(train,valid)
    check_isolation(data)
    return train,valid

if __name__=='__main__':
    bank_rows,rows=generate()
    train,valid=check(bank_rows,rows)
    previous=DATA/'train/hunan_v005.jsonl'
    assert sha(previous)==json.loads((ROOT/'experiments/hunan_v005/chain_steps_328x1/train.json').read_text('utf8'))['train_sha']
    old={r['id']:r for r in read(previous)}
    assert set(old)<={r['id'] for r in train}
    meta=dict(train=len(train),validation=len(valid),parents=len(bank_rows),tasks=Counter(r['task'] for r in train),
              changed=sum(r['id'] in old and r['messages']!=old[r['id']]['messages'] for r in train),
              old_sha=sha(previous),transfer_sha=sha(DEST/'transfer.json'))
    for name,p,group in [('train',DATA/'train/hunan_v012.jsonl',train),('validation',DATA/'validation/hunan_v012.jsonl',valid),
                         ('bank',OUT/'bank.jsonl',bank_rows),('tasks',OUT/'tasks.jsonl',rows)]:
        write(p,group)
        meta[name+'_sha']=sha(p)
    target=OUT/'manifest.json'
    if target.exists():assert meta==json.loads(target.read_text('utf8'))
    else:target.write_text(json.dumps(meta,ensure_ascii=False,indent=2),'utf8')
    print(meta)
