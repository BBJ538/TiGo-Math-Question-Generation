"""Paired instructions, no inference outputs used for supervision."""
from tasks022 import *
from import_v013 import read
from teacher022 import jobs
from refine022 import refine
from data020 import CLAUSES
from overlap_v013 import normalize
PRIOR=ROOT/'data/train/hunan_v005.jsonl'
def teacher():
    cached={};usage=Counter()
    for key,p,_ in [*jobs(),*refine()]:
        r=load(RUN/'gateway'/(key+'.json'))
        assert r['prompt']==p and r['returned']==r['model']=='deepseek-v4.1-flash-1214'
        usage.update(r['usage'])
        if key not in ('wall','contrast','audit'):cached[key]=json.loads(r['answer'])
    c=cached
    stats=['给出五个正整数中四个数和全部五数的平均值，求余下一数及指定统计量。','一组五项正整数中给出四项及全组均值，先补齐余下一项，再求一个统计量。']
    heads=[c['full1'],c['full2'],c['base0'],c['base3'],c['full5'],stats]
    rect=[[c['rect0'][2],'已知矩形周长'],['给出'+s for s in c['rect1']], [c['rect2'][1],c['rect2'][3]],c['rect3'],['明确给出长比宽的三倍多多少米','告知长减三倍宽所得的正整数值']]
    assert '不得仅改动数据' in c['pair'][2]
    return heads,rect,c['pair'][2],usage
def replay():
    prior=read(PRIOR)
    out=[]
    for k in ['similar_parallel','fence_wall','parabola_chord_area','prob_replace']:
        choices=[r for r in prior if r['kind']==k and r['task'] in ['solve','audit','repair','compose','height','area']]
        choices.sort(key=lambda r:('solve','height','area','repair','audit','compose').index(r['task']))
        assert len(choices)>=8
        for r in choices[:8]:out.append(dict(id=r['id'],task='retain',messages=r['messages']))
    return out
def example(seed,f,ks,extra=''):
    return dict(id=str(seed),f=f,ks=ks,extra=extra,order=seed)
def available(t):
    vs=menu(t['f'],'D',t['order'])
    ps=list(choices(vs));random.Random(int(t['id'])).shuffle(ps)
    good={}
    for p in ps:
        r=inspect(t,'D',p)
        if r['pass_math']:good.setdefault(r['key'],[]).append(p)
    assert good,t
    return vs,good
def pack(t,task,head,rule,answer,arm,previous=None,wrong=None,wall=None):
    vs=menu(t['f'],'D',t['order'])
    if wall:content=head+rule
    else:content=views(head,rule)['grouped' if arm=='G' else 'text']
    if previous:content+='\n前一方案为'+render(previous)+'。'
    if wrong:content+='\n需要改正的草案为'+render(wrong)+'。'
    return dict(id='pair22-'+t['id'],task=task,contract=t,previous=previous,wrong=wrong,wall=wall,messages=[dict(role='system',content=SYS),dict(role='user',content=prompt(content,'D',vs)),dict(role='assistant',content=render(answer))])
def clause(f,ks,i,rect):
    words=[rect[k][i%len(rect[k])] if f==2 else CLAUSES[f][k] for k in ks]
    if not words:return '其它条件自定。'
    return ('只采用下面的一种关系。' if len(words)>1 else '')+'或'.join(words)+'。'
def stem(f,ks,i,heads):
    j=5 if f==3 and ks[0]>=3 else f
    return heads[j][i%len(heads[j])]
def single(a,f,i,heads,rect,kind):
    extra=''
    uid={'ordinary':95000,'rectangle':96000,'validation':97000}[kind]+100*f+i
    k=(i+f+int(kind=='validation'))%5
    if f==2 and kind!='validation':extra=['运动场','菜园'][i%2]
    if f==1 and k in (0,1,2):extra='AE和EC'
    t=example(uid,f,[k],extra)
    vs,valid=available(t)
    target=next(iter(valid.values()))[0]
    text=stem(f,[k],i,heads)
    if extra:text+=('给AE和EC作为相似比来源。' if f==1 else '场地为'+extra+'。')
    fix=kind=='ordinary' and i>=4
    lead=('修正提案中的一个错误，返回所有字段。' if fix else ['请编一份随堂训练。','为初中阶段命题。','拟一道模拟试题。','拟定测验内容。'][i//2%4])
    if kind=='validation':lead='独立设计次日练习。'
    if kind=='rectangle':lead=['为数学社团选题。','出一题应用题。','给周末作业命题。','请准备方程专题。'][i//5]
    wrong=None
    if fix:
        wrong=next(p for p in choices(vs) if set(p)==set(target) and sum(p[x]!=target[x] for x in p)==1 and not assess(t,'D',p)['pass_math'])
    return pack(t,'repair' if fix else kind,lead+text,clause(f,[k],i,rect),target,a,wrong=wrong)
def pair(a,f,i,heads,rect,inst,special=False):
    h=i//2
    ks=[
      [[0],[1],[4],[]],
      [[0,3,4],[1,2],[0,1,3,4],[0,2,4]],
      [[0,1],[2,3],[0,4],[1,2,3]],
      [[0,1,2],[3,4],[0,2],[3,4]],
      [[2],[3],[4],[]]][f][h%4]
    if special:ks=[[1,2],[0,3],[0,1,4],[2,3,4],[0,2,3]][h]
    extra=['运动场','菜园'][h%2] if f==2 else ''
    seed=(99000 if special else 98000)+100*f+i
    t=example(seed,f,ks,extra)
    both=[]
    for z in (seed-i%2,seed-i%2+1):
        _,groups=available(example(z,f,ks,extra))
        both.append({key:{render(p) for p in plans} for key,plans in groups.items()})
    keys=sorted(both[0].keys() & both[1].keys())
    assert len(keys)>=2
    u=h%len(keys);v=(u+1+h%(len(keys)-1))%len(keys)
    def pick(j):
        key=keys[j];options=sorted(both[0][key]&both[1][key])
        assert options
        return json.loads(options[(h+f)%len(options)])
    old,gold=pick(u),pick(v)
    if i%2:gold,old=old,gold
    head=['编一道模拟考的后续题。','为校本作业再拟一题。','补一题作巩固练习。','请再设计一例。'][h%4]+stem(f,ks,h,heads)
    if extra:head+='使用'+extra+'场景。'
    head+='以上要求和下列选项范围都要保留。'
    rule=clause(f,ks,h,rect)+(inst if h%2 else '换一个关键运算，不能只把前案的数值、字母或背景换掉。')
    return pack(t,'rect_pair' if special else 'pair',head,rule,gold,a,previous=old)
def wallcase(a,i):
    # Input widths suggested by the teacher are only candidates. Derive every number locally.
    w,v=[(2,3),(3,5),(4,7),(5,8),(6,11)][i//2]
    strong=i%2==0
    length,wd=(2*v,w) if strong else (2*v-1,v)
    area=length*wd;fence=length+2*wd
    def sols(b):
        return [(area//x,x) for x in range(1,area+1) if area%x==0 and area//x>b*x and area//x+2*x==fence]
    old,new=sols(1 if strong else 2),sols(2 if strong else 1)
    assert len(old)==(2 if strong else 0) and new==[(length,wd)]
    t=example(100500+i,2,[2],'菜园')
    plan=dict(已知量='三边和且长边靠墙',额外限制='长大于宽的两倍' if strong else '长大于宽',情境='菜园')
    bad=dict(plan,额外限制='长大于宽' if strong else '长大于宽的两倍')
    s=f'长方形菜园的一条长边沿墙。面积为{area}平方米，其余三边合计{fence}米。保持数值不动。'
    return pack(t,'wall',s,'改正草案中的大小限制，使长、宽的正整数解恰有一组。只输出修订字段。',plan,a,wrong=bad,wall=dict(area=area,fence=fence,old=old,new=new))
def build():
    confirm(D/'freeze.json')
    assert load(D/'decision.json')['chosen']=='D'
    heads,rect,inst,usage=teacher()
    qs=load(D/'tasks.json')
    forbidden={normalize(s) for s in load(D/'free.json')+sum(load(ROOT/'data/v018/evaluation.json').values(),[])+[t['text'] for t in qs+load(D/'dev.json')+prior.tasks()+questions()]}
    held=[(t['f'],t['ks'],t['extra']) for t in qs if t['hold']]
    val=[single('T',f,i,heads,rect,'validation') for f in range(5) for i in range(8)]
    sources=[D/'freeze.json',PRIOR,*sorted((RUN/'gateway').glob('*.json')),*sourcehash('data022 teacher022 refine022 train022 session022 pilot verify_v005_qlora verify_8b_qlora export_v003')]
    sets={}
    for a in 'TG':
        rows=replay()+[single(a,f,i,heads,rect,'ordinary') for f in range(5) for i in range(8)]
        rows+=[pair(a,f,i,heads,rect,inst) for f in range(5) for i in range(16)]
        rows+=[single(a,2,i,heads,rect,'rectangle') for i in range(20)]
        rows+=[pair(a,2,i,heads,rect,inst,True) for i in range(10)]
        rows+=[wallcase(a,i) for i in range(10)]
        assert len(rows)==192 and len(val)==40 and len(set(r['id'] for r in rows+val))==232
        assert len(set(normalize(r['messages'][1]['content']) for r in rows+val))==232
        for r in rows+val:
            assert normalize(r['messages'][1]['content']) not in forbidden,r['id']
            if r['task']=='retain':continue
            t=r['contract']
            assert (t['f'],t['ks'],t['extra']) not in held
            answer=json.loads(r['messages'][-1]['content'])
            assert answer in list(choices(menu(t['f'],'D',t['order'])))
            if r['wall']:continue
            rr=inspect(t,'D',answer)
            assert rr['pass_math']
            if r['previous']:assert inspect(t,'D',r['previous'])['key']!=rr['key']
        sets[a]=rows
    for t,g in zip(sets['T'],sets['G']):
        assert t['id']==g['id'] and t['messages'][-1]==g['messages'][-1] and t.get('previous')==g.get('previous')
        x,y=[v['messages'][1]['content'] for v in [t,g]]
        assert y.replace('【必须保留的限制】','').replace('\n【关系选择】','在上述限制下，')==x
    for a,rows in sets.items():
        tr,va=paths(a)
        for path,data in [(tr,rows),(va,val)]:put(path,''.join(render(r)+'\n' for r in data))
        m=dict(train=192,validation=40,train_sha=sha(tr),validation_sha=sha(va),files=hashes(sources),seed=2023,usage=usage)
        put(D/a/'manifest.json',dump(m))
    print('Validated',Counter(r['task'] for r in rows),usage)
if __name__=='__main__':build()
