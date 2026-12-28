"""Build TiGo v0.04. Source records, teaching examples and training schedule stay separate."""
import re, json, hashlib, random
from pathlib import Path
from collections import Counter,defaultdict
from prepare import ROOT,DATA,jsonl,write

CFG=ROOT/'configs/v004'
OUT=DATA/'v004'
SYS='你是初中数学命题教师。按用户指定的任务和输出格式作答，使用初中数学方法。审题时检查条件、取值范围和结论；只要求题干时不得附答案或解析。'
HASH={2019:'34132242cf7c2493b6f2d0999254aa357682a860c04502409b74fbcfd06d776e',2021:'b29331b29d0809ffbd58250c7f02f913c4b0c6a0bd3232c3273806bc8686ae39'}
NOTES={
'CS2019-05':'按解析补同旁内角关系。','CS2019-06':'按解析改为文字三视图，选项用名称。','CS2019-18':'明确A在第一象限及截距顺序。','CS2019-21':'将画条形图改为写出条高。','CS2019-24':'据上下文将EFDE修正为EFCD，明确对应顺序。','CS2019-26':'按解析补E的位置，拆分设问。',
'CS2021-03':'改为文字选项。','CS2021-05':'按外错角补点序和方向。','CS2021-07':'原图文字描述中A和C近似重复，重建为四组坐标，属于改编。','CS2021-12':'据解析补C为垂足。','CS2021-16':'据解析补频数和占比。','CS2021-19':'作图步骤文字化。','CS2021-20':'明确放回和摇匀。','CS2021-21':'按解析明确原符号表示平行四边形。','CS2021-25':'按图意明确AB朝向和M、N点序。',
'CS2020-03':'题面数值对应6.324×10¹¹，选项A误作6.234×10¹¹。只在改编题中修正。','CS2020-10':'补射线位置与交点。','CS2020-16':'补点序及垂足。','CS2020-23':'原解约分行误写根号，重新由相似推出z=2√(z−1)。','CS2020-24':'原答案0<c<0错误，由c=−a得0<c<1。','CS2020-25':'说明弧内运动，改用坐标与中位线法验算。','CS2022-24':'按凸四边形顺序补清相邻弧。','CS2022-25':'补充滑动区间须完全在定义域内。','CS2023-24':'用AF与BF之积推导，避免假定F总在圆心左边。','CS2023-25':'等价改写新定义，明确两函数均为二次函数。','CS2024-10':'按AF与原图把垂足统一为F。','CS2024-24':'定义与图形文字化。','CS2024-25':'正文m·EF和注释EP冲突，改编版明定为EF的m倍，不冒充原注释。','CS2025-24':'用两点坐标等价改写。','CS2025-25':'指定坐标朝向，重写解析。'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return [json.loads(l) for l in path.read_text('utf8').splitlines()]
def papers():
    items=[]
    for y,h in HASH.items():
        p,=[f for f in ROOT.glob(f'{y}-*.md') if sha(f)==h]
        s=p.read_text('utf-8-sig')
        found=list(re.finditer(r'^### 第 (\d+) 题([^\n]*)$',s,re.M))
        assert [int(m[1]) for m in found]==list(range(1,27 if y==2019 else 26))
        qs=[]
        for m in found:
            i=int(m[1])
            stop=re.search('^##+ ',s[m.end():],re.M)
            body=s[m.end():m.end()+stop.start()].strip()
            q,rest=body.split('**答案**：')
            a,sol=rest.split('**解析**：')
            typ='单选题' if i<=(12 if y==2019 else 10) else '填空题' if i<=(18 if y==2019 else 16) else '解答题'
            assert all(x.strip() for x in [q,a,sol])
            origin='文件注明按题意推导' if y==2021 and i>=17 else '用户文件所附答案'
            qs.append(dict(id=f'CS{y}-{i:02}',year=y,number=i,source=p.name,source_sha256=h,
                    line=s.count('\n',0,m.start())+1,type=typ,question=q.strip(),answer=a.strip(),
                    solution=sol.strip(),label_origin=origin,split='candidate'))
        jsonl(OUT/f'raw/cs{y}.jsonl',qs)
        items+=qs
    return items

def material():
    old=read(DATA/'annotated/hunan_v002.jsonl')
    raw={q['id']:q for q in old+papers()}
    assert len(raw)==200
    briefs={}
    for l in (CFG/'briefs.txt').read_text('utf8').splitlines():
        if l.isdigit():y=l
        else:
            n,s=l.split(' ',1)
            briefs[f'CS{y}-{int(n):02}']=s+'。'
    bank=[]
    for split in ('train','validation'):
        for row in read(DATA/f'{split}/hunan_v002.jsonl'):
            k=row['id']
            d=raw[k]
            _,u,t=[m['content'] for m in row['messages']]
            st,ans,sol=re.split('【答案】|【解析】',t[4:])
            desc=briefs.get(k,u.split('。',1)[-1])
            bank.append(dict(id=k,type=d['type'],topic=d['topic'],difficulty=int(re.search(r'难度 (\d)',u)[1]),
                brief=desc,stem=st.strip(),answer=ans.strip(),solution=sol.strip(),split=split,origin='v0.03沿用'))
    for tag in ('2019','2021','recovered'):
        for l in (CFG/(tag+'.psv')).read_text('utf8').splitlines():
            n,d,topic,desc,st,choices,a,s=l.split('|')
            k=n if tag=='recovered' else f'CS{tag}-{int(n):02}'
            typ=raw[k]['type']
            assert bool(choices)==(typ=='单选题'),k
            if choices:
                opts=choices.split('、')
                assert len(set(opts))==len(opts)==4 and a==(raw[k]['answer'] or raw[k]['edited_answer']).strip(),k
                st+='\n'+'\n'.join(f'{ch}. {opt}' for ch,opt in zip('ABCD',opts))
            x=dict(id=k,type=typ,topic=topic,difficulty=int(d),brief=desc,stem=st,answer=a,solution=s,
                   split='train',origin='旧卷复核改写' if tag=='recovered' else '新增卷整理改写')
            bank.append(x)
    assert len(set(b['id'] for b in bank))==len(bank)==171
    for b in bank:
        k=b['id']
        q=raw[k]
        assert q['year']!=2026 and q['split'] in (b['split'],'candidate','review')
        b.update(source=q['source'],year=q['year'],source_number=q['number'],label_origin=q['label_origin'],
                 edit=NOTES.get(k,'沿用前版文字稿' if b['origin']=='v0.03沿用' else '按题意精简措辞并整理推导'),
                 family_id=k,subject='数学',stage='初中',region='长沙',provenance='paper')
        b['source_label_origin']=q['label_origin']
        if b['origin']=='旧卷复核改写':
            b['label_origin']='旧卷复核后重新整理推导，非官方核验'
        q['v004_split']=b['split']
        assert not re.search(r'〈图|〈式|如图|见解析|见右图|�',b['stem']+b['answer']+b['solution']),k
    for q in raw.values():
        q.setdefault('v004_split',q['split'])
        assert q['v004_split'] in ['train','validation','review','test']
    assert Counter(q['v004_split'] for q in raw.values())==dict(train=167,validation=4,review=5,test=24)
    assert all(q['year']==2026 for q in raw.values() if q['v004_split']=='test')
    jsonl(OUT/'source_index.jsonl',[{k:q.get(k) for k in ['id','year','number','type','source','line','label_origin','split','v004_split','issues']} for q in sorted(raw.values(),key=lambda q:q['id'])])
    jsonl(OUT/'review.jsonl',[q for q in raw.values() if q['v004_split']=='review'])
    return bank

def example(b,task,u,t):
    assert t and u and '【解析】\n【' not in t
    return dict(id=b['id']+'-'+task,family_id=b['family_id'],parent=b['id'],task=task,split=b['split'],
                source=b.get('source'),provenance=b['provenance'],topic=b['topic'],difficulty=b['difficulty'],
                messages=[dict(role=role,content=value) for role,value in zip(('system','user','assistant'),(SYS,u,t))])

def complete(b):
    return f"【题目】\n{b['stem']}\n【答案】\n{b['answer']}\n【解析】\n{b['solution']}"

def tasks(b):
    typ=b['type']
    title=f"中考数学｜{typ}｜难度 {b['difficulty']}/5｜考点：{b['topic']}。"
    stem,ans,sol=b['stem'],b['answer'],b['solution']
    desc=title+b['brief']
    if typ=='单选题':desc+='给出四个互异选项，恰有一项正确。'
    yield example(b,'full',desc+'依次给出【题目】【答案】【解析】。',complete(b))
    yield example(b,'stem',desc+'只输出完整题干'+('和选项' if typ=='单选题' else '')+'，不写答案、解析或提示。',stem)
    yield example(b,'solve','独立解答下列试题，写出答案和必要依据。\n'+stem,'【答案】\n'+ans+'\n【解析】\n'+sol)
    yield example(b,'design','阅读下面的题目，概括题型、核心考点与命题要求，不要解题。\n'+stem,desc)
    if typ=='单选题':
        parts=re.split(r'\n\s*[A-D][.．、]\s*',stem)
        if len(parts)!=5 or ans not in list('ABCD'):raise ValueError((b['id'],parts,ans))
        correct=parts[1+'ABCD'.index(ans)]
        yield example(b,'reverse',desc+f'指定正确选项的内容为“{correct}”，放在{ans}项。构造题目并附答案和解析。',complete(b))
        i='ABCD'.index(ans)
        other='ABCD'[(i+1)%4]
        yield example(b,'repair',f'核查下题所附答案，若错误请改正并说明理由。\n{stem}\n所附答案：{other}。',f'所附答案错误，应选{ans}。'+sol)
        # Reorder without changing option meanings. Do not reuse explanations that mention old letters.
        opts=parts[2:]+parts[1:2]
        new=parts[0]+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip('ABCD',opts))
        yield example(b,'variant','将A项移到末尾，原B、C、D依次前移，其他内容保持不变。重排后给出题目和正确选项字母。\n'+stem,new+'\n【答案】\n'+'ABCD'[(i-1)%4])
    else:
        yield example(b,'reverse',desc+'使参考答案满足以下结果。不要在题干中直接写出待求结果。\n'+ans+'\n给出完整试题和解答。',complete(b))
    yield example(b,'audit','核对下面的答案是否符合题意，简述判断依据。\n'+stem+'\n所附答案：'+ans,'所附答案正确。'+sol)

if __name__=='__main__':
    bs=material()
    for b in bs:list(tasks(b))
    print(len(bs))
