"""Replay all v0.23 model responses offline. No sampling, repair or retries."""
from menu023 import *
from math import comb
def doc(name,parts):
    put(ROOT/'reports'/('v0.23'+name+'.md'),'\n\n'.join(parts)+'\n')
def table(head,rows):
    return '\n'.join('|'+'|'.join(str(x) for x in r)+'|' for r in [head.split(),['---']*len(head.split()),*rows])
def merge(items):
    return {k:sum(r[k] for r in items) for k in items[0]}
def by(rows,k):
    return [r[k] for r in rows]
def pair(xs,ys):
    assert len(xs)==len(ys)==60
    ds=[y-x for x,y in zip(xs,ys)]
    groups=[sum(ds[i:i+2]) for i in range(0,60,2)]
    up=sum(d>0 for d in groups);down=sum(d<0 for d in groups);n=up+down
    prob=min(1,2*sum(comb(n,i) for i in range(min(up,down)+1))/2**n)
    return [sum(ds),up,down,30-n,'<0.0001' if prob<0.00005 else round(prob,4)]
def row23(t,r,b):
    x=changed(r,t,b)
    x.update(sole=int(r[b]['meta']['choices']==1),tokens=r[b]['tokens'],forced_change=int(x['forced'] and x['changed']),
             many=int(len(t['keys'])>2),many_change=int(len(t['keys'])>2 and x['changed']))
    assert x['both']==x['same']+x['changed'] and x['second']+x['reject']+x['invalid']==1
    assert x['strict']<=x['changed']
    return x
def verify(phase):
    p=D/(phase+'_lock.json')
    confirm(p)
    assert load(p)['server']==sha(ll.SERVER) and load(p)['base']==ll.BLOB
    ts=load(D/(phase+'.json'))
    for t in ts:
        rebuilt=proof23({k:v for k,v in t.items() if k not in ('anchor','keys')})
        assert t==rebuilt
    allrows={}
    for a in MODELS:
        f=D/(phase+'_'+a+'.json')
        confirm(f);assert load(f)['sha']==sha(weight(a))
        allrows[a]=[trial(RUN/phase/a,t) for t in ts]
        assert sum(map(len,allrows[a]))==len(load(f)['files'])==(210 if phase=='dev' else 620)
    return ts,allrows
def devcheck():
    ts,raw=verify('dev')
    confirm(D/'decision.json');decide(ts)
    out=[];rect=[];pos=[]
    for m in 'DFH':
        ix=[i for i,t in enumerate(ts) if t['m']==m and t['f']==2]
        matched=Counter();picked=Counter();keys=Counter();reasons=Counter()
        for i in ix:
            good,num=positions(ts[i]);matched.update(good)
            for a in MODELS:
                r=raw[a][i]
                p=r['first']['p']
                if p:
                    picked[num(p)]+=1;keys[key23(p)]+=1
                reasons.update(r[b]['res'].get('reason','通过') for b in ARMS)
        fmt=lambda c:'/'.join(str(c[j]) for j in range(1,6))
        pos.append([m,fmt(matched),fmt(picked),keys['和式'],keys['差式'],'、'.join(k+str(v) for k,v in reasons.items())])
        for a in MODELS:
            ar=[merge([row23(ts[i],raw[a][i],b) for i in ix]) for b in ARMS]
            rect.append([m,a,ar[0]['first'],*[v['changed'] for v in ar],sum(by(ar,'changed')),sum(by(ar,'both')),sum(by(ar,'second'))])
    for a in MODELS:
        ix=[i for i,t in enumerate(ts) if t['m']=='D']
        assert len(ix)==30
        for b in ARMS:
            z=merge([row23(ts[i],raw[a][i],b) for i in ix])
            out.append([a,b,*[z[k] for k in 'first second both changed strict reject'.split()]])
    return ['## 开发集','30 条原菜单开发题。严格列只看 18 条。',table('版本 方案 首题 第二题 两题 换动作 严格 拒绝',out),
        '矩形菜单附加比较。D 原菜单、F 五项并列、H 先和差后选具体关系。每版每种菜单首题 6 次，A 到 D 每组 6 次，末三列各计 24 次。选中 '+load(D/'decision.json')['selected']+'。',table('菜单 版本 首题 A B C D 合计换动作 两题 第二题',rect),
        '矩形五个关系按分支展开顺序编号，合法位置按每条请求逐个数可行关系，首选位置汇总三版第一次所选的关系。小样本位置不均衡，结果只作接口选择依据。',table('菜单 合法位置1至5 首选位置1至5 和式 差式 第二题原因',pos)]
def describe(o):
    if o['p']==REFUSE:return '拒绝'
    return (key23(o['p']) or '未知')+('✓' if o['res']['pass_math'] else '×'+o['res']['reason'])
def report():
    parts=['# v0.23 协同命题计分','[主报告](v0.23自主命题多样性实验.md) · [评分标准](v0.23测评标准.md) · [逐题记录](v0.23逐题记录.md)',
           'G 为 v0.22G，P 为 v0.21P，T 为 v0.22T。A 基础，B 提示动作，C 排除同动作，D 提示并排除。',*devcheck()]
    ts,raw=verify('test')
    single=[];main=[];acc=[];fam=[];mat=[];cost=[];diff=[];strict=[];ind=[];positions23=[];reject=[];why=[]
    result={}
    for a in MODELS:
        data={};result[a]=data
        groups={k:[(t,r) for t,r in zip(ts,raw[a]) if t['kind']==k] for k in ['single','dual','fixed','reject']}
        assert list(map(len,groups.values()))==[120,60,30,20]
        sg=[int(r['first']['res']['pass_math']) for t,r in groups['single']]
        both=sum(i*j for i,j in zip(sg[::2],sg[1::2]))
        single.append([a,sum(sg),*[sum(sg[j:j+24]) for j in range(0,120,24)],both,sum(sg)-2*both,60-sum(sg)+both])
        data['single']=sg
        for name in ('single','dual'):
            valid=Counter();chosen=Counter()
            for t,r in groups[name]:
                if t['f']!=2:continue
                good,num=positions(t);valid.update(good)
                if r['first']['p']:chosen[num(r['first']['p'])]+=1
            positions23.append([a,name,*['/'.join(str(c[j]) for j in range(1,6)) for c in (valid,chosen)]])
        v={}
        for b in ARMS:
            li={k:[row23(t,r,b) for t,r in groups[k]] for k in ['dual','fixed','reject']}
            data[b]=li
            ds=li['dual'];z=merge(ds);fx=merge(li['fixed']);neg=merge(li['reject'])
            v[b]=by(ds,'changed')
            main.append([a,b,*[z[k] for k in 'first second both changed strict'.split()],fx['changed'],neg['reject']])
            acc.append([a,b,*[z[k] for k in 'invalid reject same copy unknown'.split()],fx['reject'],fx['invalid'],neg['second'],neg['invalid']])
            fam.append([a,b,*[sum(v[b][j:j+12]) for j in range(0,60,12)],*[sum(by(ds,'strict')[j:j+12]) for j in (12,24,36)]])
            cost.append([a,b,z['sole'],z['forced'],z['forced_change'],str(z['many_change'])+'/'+str(z['many']),round(z['seconds']/60,3),round(z['tokens']/60,1)])
            reject.append([a,b,neg['reject'],20-neg['reject'],fx['reject'],30-fx['reject'],round((neg['reject']/20+1-fx['reject']/30)*50,1)])
            why.append([a,b,'、'.join(k+str(n) for k,n in Counter(r[b]['res']['reason'] for t,r in groups['dual'] if not r[b]['res']['pass_math']).items()) or '无'])
            for f in range(5):
                dx=merge(ds[f*12:f*12+12])
                mat.append([a,b,['弧面积','相似','矩形','概率统计','交点'][f],*[dx[k] for k in 'first second both changed same invalid reject'.split()]])
        for x,y in ('AB','AC','BD','CD','AD'):
            diff.append([a,y+'−'+x,*pair(v[x],v[y])])
        ind.append([a,*[sum(sum(data[b]['dual'][i][k] for i in range(60))*(1 if b in 'AD' else -1) for b in ARMS) for k in ('changed','strict','both','second')]])
    parts+=['## 验收集','### 单题与矩形位置','单题共 120 条，每类 24 条。末三列把同义两条合成一组，共 60 组。',table('版本 单题 弧面积 相似 矩形 概率统计 交点 全过 过一 全失',single),table('版本 任务 合法位置1至5 首选位置1至5',positions23),
        '### 四种方案','主评各 60 条。严格 36 条，固定前案 30 条，正确拒绝 20 条。',table('版本 方案 首题 第二题 两题 换动作 严格 固定换法 正确拒绝',main),
        '同法仅数两题均合格者，照抄按输出字段比较，可与其他列重合。不可换时即便第二题符合原题要求，继续同法仍不算拒绝成功。',table('版本 方案 第二题违规 误拒 同法 照抄 未识别首动作 固定误拒 固定违规 不可换仍同法 不可换违规',acc),
        '各类换动作均为 12 条，末三列是严格得分。',table('版本 方案 弧面积 相似 矩形 概率统计 交点 严相似 严矩形 严概率统计',fam),
        '剩余动作按语法内可识别动作数统计，不参考命题约束。多选择列按原要求至少有三种合法动作的任务统计成功比例。耗时只计第二题，不含加载与外部核验。',table('版本 方案 余一组合 余一动作 其中成功 多选择 秒/次 token/次',cost),
        '### 配对差异','差值按 60 条计算。同义两条合成一组后比较组内通过数，进退平合计 30。双侧符号检验忽略平局，未校正多重比较，模板相关且样本有限，仅供探索。',table('版本 换动作差 净增 进 退 平 p',diff),
        '交互差为 D−C−B+A。',table('版本 换动作 严格 两题 第二题',ind),
        '### 拒答与失败','仅比较有固定合法前案的 50 条。平衡准确率为两类判断正确率的均值，只判是否拒绝，未拒绝仍可能出错。',table('版本 方案 正拒 漏拒 误拒 正常未拒 平衡准确率%',reject),table('版本 方案 连续设计第二题失败原因',why),
        '### 分题类明细',table('版本 方案 题类 首题 第二题 两题 换动作 同法 违规 拒绝',mat)]
    doc('计分表',parts)
    doc('逐题记录',['# v0.23 验收逐题记录','[计分表](v0.23计分表.md) · [验收题和固定前案](../data/co23/test.json)','✓ 表示满足原要求。两次都通过且动作不同才算换法，R 题仅拒绝得分。点击前案或方案可查看原始字段、成品、验算信息或失败原因。K、R 前案由程序固定。',*details(ts,raw)])
    put(D/'scores.json',dump(result))
    for tab in (single,main,acc,fam,cost,diff):print(tab)
def details(ts,raw):
    for a in MODELS:
        yield '## '+a
        rows=[]
        for t,r in zip(ts,raw[a]):
            def link(b):
                if b not in r:return key23(t['anchor']) if b=='first' else '—'
                return '['+describe(r[b])+'](../'+fname(RUN/'test'/a,t,b).relative_to(ROOT).as_posix()+')'
            rows.append([t['qid'],link('first'),*map(link,ARMS)])
        yield table('要求 前案 A B C D',rows)
if __name__=='__main__':
    if 'dev' in sys.argv:print(*devcheck(),sep='\n')
    else:report()
