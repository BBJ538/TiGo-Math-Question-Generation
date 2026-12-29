"""Secondary diversity audit. Use scores only after the primary comparison."""
from report023 import *
def audit(a,ts):
    confirm(D/('test_'+a+'.json'))
    duals=[t for t in ts if t['kind']=='dual']
    ds=[trial(RUN/'test'/a,t) for t in duals]
    results=[];cnt=[];errors=[];cost=[];refusal=[]
    for f in range(5):
        counts=Counter()
        for t in ts:
            if t['kind']=='single' or t['f']!=f:continue
            rr=trial(RUN/'test'/a,t)
            for arm in ARMS:
                prev=t.get('anchor') or rr['first']['p']
                q,gram,allowed,meta=problem(t['text'],t['f'],t['m'],t['order'],arm,prev)
                assert render(REFUSE) in q and gram.endswith(grammar([{'决定':['无法换法']}]).split('::= ')[1])
                if rr[arm]['p']==REFUSE:
                    assert rr[arm]['stop'] in ('word','eos')
                    counts[t['kind']]+=1
        refusal.append([a,['弧面积','相似','矩形','概率统计','交点'][f],counts['dual'],counts['fixed'],counts['reject']])
    for b in ARMS:
        counts=Counter();bad=Counter();matrix=Counter()
        for task,r in zip(duals,ds):
            one=r['first'];two=r[b]
            x=one['res'];y=two['res']
            # Only completed designs count. Recover actions from the constructed item.
            same=False
            if x['pass_math'] and y['pass_math']:
                same=x['key']==y['key']
                counts['both']+=1
                counts['repeat']+=int(x['item']['stem']==y['item']['stem'])
                if not same:
                    counts['change']+=1
                    counts['same_answer']+=int(x['item']['answer']==y['item']['answer'])
                    counts['forced']+=int(two['meta']['actions']==1)
                    counts['two']+=int(len(task['keys'])==2)
                    counts['three']+=int(len(task['keys'])>=3)
            if not x['pass_math']:bad['first']+=1
            elif two['p']==REFUSE:bad['refuse']+=1
            elif not y['pass_math']:bad['invalid']+=1
            elif same:bad['same']+=1
            else:bad['ok']+=1
            if x['pass_math'] and y['pass_math'] and not same:
                matrix[(task['f'],x['key'],y['key'])]+=1
        assert sum(bad.values())==60 and bad['ok']==counts['change']
        results.append([a,b,*[counts[k] for k in ['both','repeat','change','same_answer','forced','two','three']],len(matrix)])
        errors.append([a,b,*[bad[k] for k in ['first','refuse','invalid','same','ok']]])
        if (D/'scores.json').exists():
            assert counts['change']==sum(by(load(D/'scores.json')[a][b]['dual'],'changed'))
        # Per-arm raw second fields on the similarity family, without the shared extra-field correction.
        cnt.append([a,b,*[sum(int(inspect(t,'D',plan23(r[slot]['p']))['pass_math']) for t,r in zip(duals,ds) if t['f']==1 and r[slot]['p'] not in ({},REFUSE)) for slot in ['first',b]],
                    *[sum(int(r[slot]['res']['pass_math']) for t,r in zip(duals,ds) if t['f']==1) for slot in ['first',b]]])
    for l,r in ('AB','AC','BD','CD'):
        z=Counter()
        for x in ds:
            if not x['first']['res']['pass_math']:continue
            def cat(k):
                if x[k]['p']==REFUSE:return '拒绝'
                if not x[k]['res']['pass_math']:return '违规'
                return '换法' if x[k]['res']['key']!=x['first']['res']['key'] else '同法'
            z[cat(l),cat(r)]+=1
        cost.append([a,r+'−'+l,*[z[k,'换法'] for k in ('同法','违规','拒绝')],*[z['换法',k] for k in ('同法','违规','拒绝')]])
    return results,errors,cost,cnt,refusal
if __name__=='__main__':
    ts=load(D/'test.json')
    models=sys.argv[1] if len(sys.argv)>1 else MODELS
    rows=[audit(a,ts) for a in models]
    full,errs,cost,cnt,refusal=[[r for tab in rows for r in tab[i]] for i in range(5)]
    print(full,errs,cost,cnt,refusal,sep='\n')
    if models==MODELS:
        doc('多样性复查',['# 自主选择与程序贡献复查','[主报告](v0.23自主命题多样性实验.md) · [计分表](v0.23计分表.md)',
            '以下为事后诊断，不改变预先约定的计分。G、P、T 分别是 v0.22G、v0.21P、v0.22T。每行均基于同一批 60 条请求。',
            '## 换动作后还剩多少选择','同题干按两题都通过且成品题干完全相同计。答案相同、语法仅余一个可识别动作以及最后两种合法动作数分类均只看换法成功的记录。任务合法动作数在第一题前穷举，54 条有两种，6 条至少有三种。最后列按题类和前后动作去重，正反方向分计，数量受成功次数影响。',
            table('版本 方案 两题 同题干 换法 同答案 余一动作 两种中成功 至少三种中成功 不同方向',full),
            '## 首个失败原因','互斥归因，首题失败的记录不再计入后面四列。',table('版本 方案 首错 误拒 次错 同法 成功',errs),
            '## 哪些组因处理而得失','只统计首题合格且换法得分有变的请求，前三项是新增得分，后三项是失分。',table('版本 比较 同法转成功 违规转成功 误拒转成功 成功转同法 成功转违规 成功转误拒',cost),
            '## 拒绝选项','逐次重建请求，核实文字与解码语法都包含拒绝分支。下表合并四种处理的次数，每个版本每类分别有 48 次正常连续设计、24 次可换固定前案和 16 次不可换固定前案。重复尝试不独立。',table('版本 题类 连续误拒 固定误拒 正确拒绝',refusal),
            '## 相似题的程序补充量','每列分母为 12。关闭沿用自前几版的补充量推导，按模型原字段重算可构造性，再对照主评。首题原答固定。其余题类无此补充操作。两种口径的数字、验算与成品文字仍由程序生成。',table('版本 方案 原首题 原第二题 补充后首题 补充后第二题',cnt)])
