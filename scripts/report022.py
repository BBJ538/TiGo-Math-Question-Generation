"""Offline replay. Recompute from archived first attempts. Never generate model answers."""
from run022 import *
from import_v013 import read
from report021 import table
import math
def weights(a):
    from export_v003 import convert
    from safetensors.numpy import load_file
    import numpy as np
    confirm(D/a/'manifest.json')
    tr,va=paths(a)
    t,r,e=[load(RUN/a/(k+'.json')) for k in ('train','reload','export')]
    for data in (t,r,e):
        assert data['complete'] and data['train_sha']==sha(tr) and data['validation_sha']==sha(va)
        assert data['adapter_sha256']==sha(adapter(a)/'adapter_model.safetensors')
    assert t['lr']==.00005 and t['trainable_parameters']==7667712
    assert t['load_source']==sha(W.parent/'adapter_model.safetensors')
    assert r['max_loss_difference']<1e-4 and weight(a)==gg(a)
    ids=[row['id'] for row in read(tr)]
    random.Random(t['seed']).shuffle(ids)
    assert len(t['steps'])==24
    for i,v in enumerate(t['steps'],1):
        assert v==load(RUN/a/'updates'/f'{i:02}.json') and v['update']==i
        assert v['ids']==ids[i*8-8:i*8] and v['delta']>0 and v['grad_norm']>0 and math.isfinite(v['loss'])
    x,y=[load_file(p/'adapter_model.safetensors') for p in [W.parent,adapter(a)]]
    assert len(x)==144 and x.keys()==y.keys() and all(np.any(x[k]!=y[k]) for k in x)
    convert(adapter(a),gg(a))
    return t
def diff(x,y,group):
    assert len(x)==len(y) and len(x)%group==0
    add=[i+1 for i,(u,v) in enumerate(zip(x,y)) if u<v]
    lost=[i+1 for i,(u,v) in enumerate(zip(x,y)) if u>v]
    d=[sum(y[i:i+group])-sum(x[i:i+group]) for i in range(0,len(x),group)]
    u=sum(t>0 for t in d);v=sum(t<0 for t in d);n=u+v
    p=min(1,2*sum(math.comb(n,i) for i in range(min(u,v)+1))/2**n)
    return dict(gain=add,lost=lost,up=u,down=v,sign_p=round(p,6))
def doc(name,parts):put(ROOT/('reports/v0.22'+name+'.md'),'\n\n'.join(parts)+'\n')
def results():
    from dev022 import outcome
    from data022 import build
    outcome();build()
    confirm(D/'baseline.json');confirm(D/'freeze.json')
    left,right=[weights(a) for a in 'TG']
    assert left['before']==right['before'] and [s['ids'] for s in left['steps']]==[s['ids'] for s in right['steps']]
    assert load(D/'T/tokens.json')['supervised']==load(D/'G/tokens.json')['supervised']
    scores={};totals=Counter();comps={};files={}
    head=['方案','单题 /120','双措辞均过 /60','留出 /30','首题 /60','次题 /60','均合格 /60','换步骤 /60','严格 /36','固定前案 /30','不同题干']
    main=[head];by=[['方案',*FAM]];op=[['方案',*FAM]]
    rect=[['权重','菜单','单题 /24','双设计 /12','首题 /12','第二题 /12','均合格 /12','固定前案 /6','差式选择 /24 次双设计输出']]
    for a in 'SPTG':
        for n,g,sp in configs(a):
            data=counts(n,g,sp,a)
            assert load(D/(n+'_scores.json'))==data
            scores[n]=data
            s=data['summary']
            totals['inferences']+=len(load(D/(n+'.json'))['files'])
            totals['verified']+=s['math'];totals['format_errors']+=s['format_errors']
            if not n.endswith('alt'):
                main.append([n,s['main'],s['paired'],s['held'],*s['double'],s['strict'],s['fixed'],s['unique']])
                by.append([n,*s['by']]);op.append([n,*s['keys']])
            if n.endswith(('plain','alt')):
                sub=0 if n.endswith('alt') else 24
                fixed=0 if n.endswith('alt') else 12
                ds=data['details'][sub:sub+12]
                diffcount=0
                for t in subset(n):
                    if t['f']==2 and t['count']>1:
                        for j in (1,2):
                            obj=load(file22(n,t,j))
                            if obj['result'].get('reason')!='格式错误':
                                diffcount+=decode(json.loads(obj['response']))['已知量']=='长减去宽的倍数为正整数'
                rect.append([a,g,s['by'][2],s['keys'][2],*list(map(sum,zip(*ds)))[:3],sum(data['fixed'][fixed:fixed+6]),diffcount])
    comp=[['对照','项目','新增','丢失','净变','改善组','回退组','双侧 p']]
    for x,y in [('Splain','Tplain'),('Splain','Gplain'),('Pplain','Gplain'),('Tplain','Gplain'),('Tsplit','Gsplit'),('TC','GC')]+[(a+'plain',a+'split') for a in 'SPTG']:
        k=x+' → '+y;comps[k]={}
        for key,desc in [('single','单题'),('dual','双设计'),('fixed','固定前案')]:
            d=diff(scores[x][key],scores[y][key],1 if key=='fixed' else 2)
            comps[k][key]=d
            comp.append([k,desc,len(d['gain']),len(d['lost']),len(d['gain'])-len(d['lost']),d['up'],d['down'],d['sign_p']])
    names=['S、P 为 v0.21 两版，T 为 v0.22 连续文字训练，G 为 v0.22 分段训练。plain 和 split 分别表示推理时普通输入和分段输入，均使用 D+ 及原矩形菜单。C 为选择模板与参数，使用普通输入。alt 为额外测试的矩形展开菜单 F。']
    doc('对照计分',['# v0.22 同题对照','[训练报告](v0.22训练与对照.md) · [评分标准](v0.22测评标准.md) · [逐条查看](v0.22结构记录.md) · [自由回答](v0.22直接作答.md)',*names,table(main),'严格分只计相似、矩形和概率统计，剔除抽样机制相同只改互补事件。不同题干按通过项原文去重。','## 单设计各类 /24',table(by),'## 两题合格且换步骤各类 /12',table(op),'## 矩形接口在验收集的复验','两菜单同题、同数值种子、同模型。D 为原分支，F 为展开的五选一。',table(rect),'## 配对进退','单题和双设计按同义的两项合为一组，计整组净变化方向。固定前案每项一组。忽略持平组做双侧精确符号检验，未校正多重比较，样本同源，结果只作探索。',table(comp)])
    put(D/'results.json',dump(dict(totals=totals,comparisons=comps,scores=scores,rect=rect)))
    print('Totals',totals)
    pages=['# v0.22 结构化首答','[成绩](v0.22对照计分.md) · [冻结输入、前案与可行步骤](../data/co22/tasks.json)',*names,'点击每一格可查看选择、计分及可用的成品。双设计要两次通过且动作不同，固定前案另算。']
    for t in load(D/'tasks.json'):
        pages+=[f"## {t['qid']}　"+t['text'],t['grouped'].replace('\n','  \n')]
        lines=[['权重与输入','第一题','第二题','固定前案'][:1+t['count']]]
        for a in 'SPTG':
            for n,g,sp in configs(a):
                if n.endswith('alt') and t['f']!=2:continue
                line=[n]
                for j in range(1,t['count']+1):
                    p=file22(n,t,j);r=load(p)['result']
                    line.append('['+r.get('key','未过')+'](../'+p.relative_to(ROOT).as_posix()+')')
                lines.append(line)
        pages.append(table(lines))
    doc('结构记录',pages)
def raw(kind,a):
    if kind=='history' and a in 'SP':return prior.RUN/kind/('v021'+a+'_normal.json')
    return RUN/kind/('v022'+a+'_normal.json')
def direct_report():
    sections=[];vectors={};receipt=[]
    for kind,cnt,desc in [('history',48,'纯模型历史回归'),('free',20,'新增自由命题')]:
        vectors[kind]={};oset={};labels={}
        sections+=['## '+desc]
        ref=load(raw(kind,'S'))
        if kind=='free':assert [x['prompt'] for x in ref['outputs']]==load(D/'free.json')
        for a in 'SPTG':
            src=raw(kind,a)
            r=load(src);rows=r['outputs']
            assert len(rows)==cnt and r['adapter_sha256']==sha(weight(a))
            assert all(ref[k]==r[k] for k in ('options','system','thinking','server_sha256','base_sha256'))
            assert [x['input_sha256'] for x in rows]==[x['input_sha256'] for x in ref['outputs']]
            p=(prior.D if kind=='history' and a in 'SP' else D)/a/(kind+'.txt')
            receipt.extend([src,p])
            ls=p.read_text('utf8').strip().splitlines()
            assert len(ls)==cnt and all(l[:2] in ('P ','F ') and l[2:] for l in ls)
            vec=[int(l[0]=='P') for l in ls]
            assert all(x['stopped'] for i,x in enumerate(rows) if vec[i])
            vectors[kind][a]=vec
            print(kind,a,sum(vec),'stop',sum(not x['stopped'] for x in rows))
            oset[a]=rows;labels[a]=ls
        for i in range(cnt):
            sections+=['### '+str(i+1)+'　'+ref['outputs'][i]['prompt']]
            dup={}
            for a in 'SPTG':
                s=oset[a][i]['response'];l=labels[a][i]
                assert dup.setdefault(s.strip(),l[0])==l[0],(kind,i,a)
                sections+=['**'+a+'**　'+l+'\n\n~~~~text\n'+s+'\n~~~~']
    put(D/'direct.json',dump(dict(vectors=vectors,files=hashes(receipt))))
    doc('直接作答',['# 普通模式自由文本核查','[主报告](v0.22训练与对照.md) · [评分标准](v0.22测评标准.md)','S、P 代表旧版，T、G 为本轮。P 开头的判语表示通过，F 开头表示未通过。旧版 48 项沿用既有输出，其余为新测，不附程序草稿。',*sections])
if __name__=='__main__':
    if sys.argv[1] in ('all','structured'):results()
    if sys.argv[1] in ('all','direct'):direct_report()
