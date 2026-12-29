"""Re-score and audit immutable model records without making model calls."""
from eval021 import *
from import_v013 import read
from math import comb,isfinite
NAMES=['D09','C09','D20','C20','DS','CS','DP','CP']
def weights(a):
    from export_v003 import convert
    from safetensors.numpy import load_file
    import numpy as np
    folder=RUN/a
    confirm(D/a/'manifest.json')
    t,r,e=[load(folder/(stage+'.json')) for stage in ('train','reload','export')]
    assert all(v['complete'] for v in (t,r,e))
    for data in (t,r,e):
        assert data['train_sha']==sha(paths(a)[0]) and data['validation_sha']==sha(paths(a)[1])
        assert data['adapter_sha256']==sha(adapter(a)/'adapter_model.safetensors')
    assert t['lr']==.00005 and t['seed']==2023 and t['trainable_parameters']==7667712
    assert t['load_source']==sha(AD/'adapter_model.safetensors')
    assert r['max_loss_difference']<1e-4 and e['gguf_sha256']==sha(gg(a))
    assert len(t['steps'])==24
    ids=[z['id'] for z in read(paths(a)[0])]
    random.Random(2023).shuffle(ids)
    for i,v in enumerate(t['steps'],1):
        assert v==load(folder/'updates'/f'{i:02}.json')
        assert v['ids']==ids[8*i-8:8*i] and v['update']==i and v['delta']>0 and v['grad_norm']>0 and isfinite(v['loss'])
    l,m=[load_file(p/'adapter_model.safetensors') for p in (AD,adapter(a))]
    assert len(l)==144 and l.keys()==m.keys() and all(np.any(l[k]!=m[k]) for k in l)
    convert(adapter(a),gg(a))
    return t
def table(rows):
    return '\n'.join('|'+'|'.join(map(str,row))+'|' for row in [rows[0],['---']*len(rows[0]),*rows[1:]])
def changes(x,y,task):
    base=2 if task=='main' else 1
    add=[i+1 for i,(a,b) in enumerate(zip(x,y)) if a<b]
    lost=[i+1 for i,(a,b) in enumerate(zip(x,y)) if a>b]
    diff=[sum(y[i:i+base])-sum(x[i:i+base]) for i in range(0,len(x),base)]
    plus=sum(d>0 for d in diff);minus=sum(d<0 for d in diff)
    n=plus+minus
    p=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n)
    return dict(gain=add,lost=lost,plus=plus,minus=minus,p=round(p,6))
def verify(n):
    confirm(D/(n+'.json'))
    assert (RUN/n/'adapter.txt').read_text()==sha(weight(n[1:]))
    assert len(list((RUN/n).glob('*.json')))==220
    counts=Counter()
    for t,b in zip(tasks(),load(D/'proof.json'),strict=True):
        test(n,t,b)
        for j in attempts(t):
            row=load(file(n,t,j))
            assert row['tokens']>0
            counts['generated']+=1
            counts['tokens']+=row['tokens']
            u,v=row['results']
            counts['raw']+=int(u['pass_math'])
            if v:
                if u['pass_math']:assert v==u
                if t['f']!=1:assert v==u
                counts['plus']+=int(v['pass_math'])
                counts['new_stems']+=int(v['pass_math'] and not u['pass_math'])
    z=stats(n)
    assert z==load(D/(n+'.json'))['stats']
    return z,counts
def save(name,parts):
    put(ROOT/('reports/v0.21'+name+'.md'),'\n\n'.join(parts)+'\n')
def summary(names=NAMES):
    scores={};details={};allct=Counter()
    confirm(D/'freeze.json')
    for n in names:
        z,counts=verify(n)
        details[n]=counts;allct.update(counts)
        for k,v in z.items():scores[n+('+' if k=='plus' else '')]=v
    print('Verified',allct)
    for n,v in scores.items():print(n,v['score'],v['by'],v['open'],v['fixed'],v['held'],v['unique'])
    if len(names)<8:return
    totals=[['方案','单题 /120','两种措辞 /60','留出 /30','两次合格且换步骤 /40','固定前案 /20','不同题干数']]
    opp=[['方案','第一题','第二题','两题均过','关系变化','步骤变化',*FAM]]
    single=[['方案',*FAM]]
    for n,v in scores.items():
        totals.append([n,v['score'],v['both'],v['held'],v['open'][-1],v['fixed'],v['unique']])
        opp.append([n,*v['open'],*v['open_by']])
        single.append([n,*v['by']])
    intro=['# v0.21 配对计分','[总报告](v0.21训练与对照.md) · [评分约定](v0.21测评标准.md) · [逐题记录](v0.21逐题记录.md) · [纯模型回归](v0.21纯模型回归.md)',
       '09 和 20 为两版未更新的权重。S 代表独立设计训练，P 代表带前案训练。C 为选模板，D 为组合关系，末尾的 + 代表在同一次 D 输出上由程序推导补充量。不同题干按通过项的完整原文去重，换数也可能被算作新题。',table(totals),'## 单题分类，每类 24 条',table(single),'## 双设计 40 条，右侧五类各 8 条','两次均过才统计关系或步骤的变化。固定前案取其中 20 条，仅检查另一次作答能否按要求换步骤。',table(opp)]
    pairs=[('D'+i,'D'+i+'+') for i in ['09','20','S','P']]+[('D20+','DS+'),('D20+','DP+'),('DS+','DP+'),('DS','DP'),('CS','CP')]
    results={}
    comp=[['对照','任务','新增','丢失','净变','改善组','退步组','双侧 p']]
    for x,y in pairs:
        results[x+'-'+y]={}
        for k,label in [('main','单题'),('dual','双设计'),('fixed_rows','固定前案')]:
            v=changes(scores[x][k],scores[y][k],k)
            results[x+'-'+y][k]=v
            comp.append([x+' → '+y,label,len(v['gain']),len(v['lost']),len(v['gain'])-len(v['lost']),v['plus'],v['minus'],v['p']])
    intro+=['## 逐条进退','单题每两种表述算一组，按组内净变化计方向。双设计和固定前案逐条计算。忽略平局，使用双侧精确符号检验。没有作多重比较校正，同类题也可能相关，结果仅用于探索。',table(comp)]
    save('配对计分',intro)
    put(D/'structured.json',dump(dict(scores=scores,counts=details,totals=allct,changes=results)))
    pages=['# v0.21 逐题记录','[配对表](v0.21配对计分.md) · [题目清单](../data/co21/tasks.json) · [可行方案见证](../data/co21/proof.json)','每格依次列原始 D、修正 D+ 的结果，以斜杠分隔。C 只列原始结果。点击查看首次原始选择、计分、可行时的构造和答案。']
    for t,b in zip(tasks(),load(D/'proof.json')):
        pages+=['## '+t['qid']+'　'+t['text']]
        row=[['方案','首答']+(['再设计'] if len(attempts(t))>1 else [])+(['统一前案为'+b['anchor']] if anchor(t) else [])]
        for n in names:
            line=[n]
            for j in attempts(t):
                p=file(n,t,j);rr=load(p)['results']
                label=' / '.join(r['key'] if r['pass_math'] else '未过' for r in rr if r)
                line.append('['+label+'](../'+p.relative_to(ROOT).as_posix()+')')
            row.append(line)
        pages.append(table(row))
    save('逐题记录',pages)
def history():
    ref=load(ROOT/'experiments/co20/history/v020_normal.json')
    def marks(path):
        lines=path.read_text('utf8').strip().splitlines()
        assert len(lines)==48 and all(line[:2] in ('P ','F ') and line[2:] for line in lines)
        return lines
    outputs=[ref];labels=[marks(ROOT/'data/co20/history.txt')]
    for a in 'SP':
        r=load(RUN/'history'/('v021'+a+'_normal.json'))
        assert r['adapter_sha256']==sha(gg(a))
        assert all(ref[k]==r[k] for k in ['base_sha256','server_sha256','system','options','thinking'])
        assert [x['input_sha256'] for x in ref['outputs']]==[x['input_sha256'] for x in r['outputs']]
        outputs.append(r);labels.append(marks(D/a/'history.txt'))
    pages=['# v0.21 纯模型回归','[训练报告](v0.21训练与对照.md) · [结构化计分](v0.21配对计分.md)','普通模式直接回答，无语法约束与程序协作。通过要求包含数学推导、数据可行性及指令完整性。P 表示通过，F 表示未过。历史题多次使用，只看回归。']
    vectors={}
    for name,ls in zip(['v0.20','S','P'],labels):
        values=[int(line[0]=='P') for line in ls]
        vectors[name]=values
        print(name,sum(values),[sum(values[i:j]) for i,j in [(0,8),(8,16),(16,24),(24,48)]])
    for i in range(48):
        pages.append(f"## 第 {i+1} 项\n\n"+ref['outputs'][i]['prompt'])
        checked={}
        for name,ls,res in zip(vectors,labels,outputs):
            content=res['outputs'][i]['response']
            assert checked.setdefault(content.strip(),ls[i][0])==ls[i][0],(i+1,name)
            pages.append('### '+name+'　'+ls[i]+'\n\n~~~~text\n'+content+'\n~~~~')
    save('纯模型回归',pages)
    put(D/'regression.json',dump(vectors))
if __name__=='__main__':
    if sys.argv[1]=='base':summary(NAMES[:4])
    if sys.argv[1] in ('all','structured'):
        confirm(D/'baseline.json')
        x,y=[weights(a) for a in 'SP']
        assert x['before']==y['before']
        summary()
    if sys.argv[1] in ('all','history'):history()
