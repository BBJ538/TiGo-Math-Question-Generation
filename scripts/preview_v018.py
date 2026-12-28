"""Rebuild v0.18 examples, raw answers, scores, and textual overlap from local records."""
import json,sys
from collections import Counter
from check_v018 import ROOT,D,TRAIN,PRIOR,OUT,TESTS,MODELS,paired,versions,read,load
from preview_v017 import LABELS as PAST,tag
from tally_v014 import OLD
from overlap_v017 import stem,tokens

LABELS={'cycle18':'反推与修正专项',**PAST}
def write(name,body):
    p=ROOT/'reports'/('v0.18'+name+'.md')
    p.write_text('\n\n'.join(body)+'\n','utf8')
    print(p)

def samples():
    base=read(PRIOR)
    groups=dict(count='反求数量',price='反求单价',balls='不放回概率',axis='函数区间',mean='统计量',sim='三角形相似')
    doc=['# v0.18 替换任务逐条对照','[训练清单](../data/v018/manifest.json) · [变更记录](../data/v018/changes.jsonl) · [教师模板](../experiments/hunan_v018/gateway) · [完整训练文件](../data/train/hunan_v018.jsonl)',
         '每条保留母题与训练行位置，展示原来的选择题和改写后的训练指令、参考输出。DeepSeek 提供任务措辞，数值来自 v0.17 已复算的材料，参考解答由本地程序计算。']
    for g,name in groups.items():
        doc+=['## '+name]
        for x in read(OUT/'changes.jsonl'):
            if x['group']!=g:continue
            orig=base[x['position']-1]
            assert orig['id']==x['old']
            mode='反推命题' if x['mode']=='reverse' else '纠错验算'
            doc+=['### 第 '+str(x['position'])+' 行 · '+mode+' · '+x['new'],
                 '**v0.17 原要求**','~~~~text\n'+orig['messages'][1]['content']+'\n~~~~',
                 '**v0.18 新要求与参考输出**','~~~~text\n'+x['query']+'\n\n'+x['answer']+'\n~~~~']
    write('训练样本',doc)

def screen(ds):
    bank={r['id']:stem(r['messages'][2]['content']) for r in read(TRAIN) if r['task']=='compose'}
    assert len(bank)==144 and all(bank.values())
    train={i:tokens(t) for i,t in bank.items()}
    lines=['# v0.18 命题文字重合检查','主测 12 项及 v0.17 专项 6 项自主命题，比较同一批 144 条命题参考题干。沿用历史提取程序，去掉常见标签、空白及部分标点。连续四字符片段集合交并比越高，字面越接近。另检查规范化全文是否匹配。自动提取可能混入解答。不能据此认定数学结构原创或排除其他语料重合。']
    groups={'new':range(1,5),'fresh':range(1,9),'logic17':range(7,13)}
    for v in versions('logic17'):
        tab=['|组别|题号|最高交并比|参考任务|全文匹配|','|---|---:|---:|---|---|']
        exact=[];values=[]
        for g,ids in groups.items():
            for i in ids:
                out=stem(ds[g][v]['outputs'][i-1]['response'])
                seq=tokens(out)
                if not seq:
                    tab.append(f'|{g}|{i}|无可比题面|—|—|')
                    continue
                val,k=max((len(seq&t)/len(seq|t),j) for j,t in train.items())
                values.append((val,g,i,k))
                found=out in bank.values()
                if found:exact.append((g,i))
                tab.append(f'|{g}|{i}|{val:.3f}|{k}|{"是" if found else "否"}|')
        print(v,'compared',len(values),'exact',exact,'closest',max(values,default=None))
        lines+=['## '+tag(v),f'可比 {len(values)}/18 项，规范化全文完全匹配 {len(exact)} 项。','\n'.join(tab)]
    write('题干重合检查',lines)

def report():
    old=load(D/'v017/scores.json')
    marks={**OLD,**{v:load(D/v/'passed.json') for v in ['v014','v015','v016','v017','v018']}}
    other={**old['extra'],'v018':load(OUT/'extra_passed.json')}
    stems={**old['stem'],'v018':load(OUT/'stem_passed.json')}
    logic={**old['logic'],'v018':load(OUT/'logic_passed.json')}
    cycle=load(OUT/'cycle_passed.json')
    raw=['# v0.18 八版同题原答','主测 384 份，三个旧专项共 140 份，新专项 32 份。保留原始回答中的错误和复读，模型自述来源未经核实。[复核](v0.18逐题复核.md) · [分数](v0.18计分表.md)']
    table=['# v0.18 逐项计分','✓ 表示整题通过，× 表示未通过。“仅格式”表示停在设问处，但未满足全部命题条件。[事前判据](v0.18测评标准.md) · [逐题复核](v0.18逐题复核.md) · [分析](v0.18试训与对照.md)']
    stops=Counter();n=0;totals={};datasets={}
    for g,title in LABELS.items():
        ds=datasets[g]=paired(g)
        vs=versions(g)
        ids={v:(cycle[v] if g=='cycle18' else logic[v] if g=='logic17' else other[v] if g=='extra' else stems[v]['full'] if g=='stem16' else marks[v][g]) for v in vs}
        for v in vs:
            rows=ds[v]['outputs']
            n+=len(rows)
            if g in marks[v]:stops[v]+=sum(not r['stopped'] for r in rows)
            assert ids[v]==sorted(set(ids[v])) and all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in ids[v])
            if g=='stem16':
                f=stems[v]['format']
                assert set(ids[v])<=set(f) and sorted(set(f))==f
                assert all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in f)
        raw+=['## '+title]
        cols=['|序号|'+'|'.join(tag(v) for v in vs)+'|','|---:|'+':---:|'*len(vs)]
        for i,q in enumerate(TESTS[g],1):
            raw+=[f'### {g} · {i}','~~~~text\n'+q+'\n~~~~']
            cols.append('|'+str(i)+'|'+'|'.join('✓' if i in ids[v] else ('仅格式' if g=='stem16' and i in stems[v]['format'] else '×') for v in vs)+'|')
            for v in vs:
                r=ds[v]['outputs'][i-1]
                raw+=[f"**{tag(v)}**　{r['stop_type']} · {r['seconds']:.2f} 秒",'~~~~text\n'+r['response']+'\n~~~~']
        if g in ('cycle18','logic17'):
            labels=['反推','修正'] if g=='cycle18' else ['辨错','自主命题']
            half=len(TESTS[g])//2
            for j,label in enumerate(labels):
                cols.append('|'+label+'|'+'|'.join(str(sum(j*half<i<=(j+1)*half for i in ids[v]))+'/'+str(half) for v in vs)+'|')
        if g=='stem16':cols.append('|只计格式|'+'|'.join(str(len(stems[v]['format']))+'/8' for v in vs)+'|')
        cols.append('|通过|'+'|'.join(f'{len(ids[v])}/{len(TESTS[g])}' for v in vs)+'|')
        table+=['## '+title,'\n'.join(cols)]
        a,b=set(ids['v017']),set(ids['v018'])
        print(g,'gains',sorted(b-a),'losses',sorted(a-b))
    for v,m in marks.items():
        assert set(m)=={'new','fresh','transfer','probes'}
        totals[v]=dict(total=sum(map(len,m.values())),stops=stops[v],design=len(m['fresh'])+sum(i<=4 for i in m['new']),fixed=len(m['probes']),transfer=len(m['transfer']),audit=sum(i>4 for i in m['new']))
        if v!='v018':assert totals[v]==old['main'][v]
        print(v,totals[v])
    assert n==556
    screen(datasets)
    write('逐题原答',raw);write('计分表',table)
    (OUT/'scores.json').write_text(json.dumps(dict(main=totals,extra=other,stem=stems,logic=logic,cycle=cycle),indent=2)+'\n','utf8')
if __name__=='__main__':
    samples()
    if '--samples-only' not in sys.argv:report()
